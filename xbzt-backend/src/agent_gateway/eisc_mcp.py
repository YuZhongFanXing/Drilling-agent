"""Access the configured EISC MCP servers from the backend."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from contextlib import suppress
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cache
from typing import Any

import httpx

from agent_gateway.client import AgentClient, AgentUpstreamError
from agent_gateway.eisc_mcp_config import RECORDS_NAME, EiscMcpConfig, EiscMcpConfigView
from agent_gateway.eisc_tools import TOOLS_BODY, dispatch, mcp_request, tool_request
from agent_gateway.source_router import voice_resource, well_registry
from agent_gateway.turn_retrievals import active_retrievals, read_once

REQUEST_TIMEOUT = 30.0
DAILY_DEPTH_TIMEOUT = 12.0
DAILY_REPORT_TOOL = "get_drill_ops_days_rept_data"
AGENT_MCP_STATUS_TIMEOUT = 5.0
AGENT_MCP_RECONNECT_TIMEOUT = 35.0
RECONNECT_INTERVAL = 5.0
RECONNECT_MAX_DELAY = 60.0


# Scalar measurements verified in the customer daily-report capture. Each entry
# binds a reported field to its business label and display unit.
REPORT_FIELDS = {
    "井深": ("mdCurrent", "米"),
    "钻井液密度": ("md", " g/cm³"),
    "漏斗粘度": ("funnelViscosity", " s"),
}
_REPORT_FIELD = "|".join(map(re.escape, REPORT_FIELDS))
_REPORT_DAY = re.compile(r"今天|昨日|昨天|前天|\d{4}-\d{2}-\d{2}")
_REPORT_QUESTION = re.compile(
    rf"(?:请问|请查询|查询|请查)?(?:的)?(?:当日|当天)?(?:钻井)?日报(?:中|里)?(?:的)?"
    rf"(?P<fields>(?:{_REPORT_FIELD})(?:(?:和|与|、)(?:{_REPORT_FIELD}))*)"
    r"(?:分别)?(?:是多少|多少|是什么)?[？?。]?"
)


@dataclass(frozen=True)
class ReportQuery:
    well: str
    day: date
    fields: tuple[str, ...]


def explicit_daily_report(question: str, plan: dict, today: date) -> ReportQuery | None:
    """Resolve a named, dated report only when the entire question asks for its fields."""
    well = plan.get("well")
    if (
        not well
        or not plan.get("explicit_well")
        or plan.get("unknown_well")
        or "日报" not in question
    ):
        return None
    text = "".join(question.split())
    if text.count(well) != 1:
        return None
    text = text.replace(well + "井", "", 1) if well + "井" in text else text.replace(well, "", 1)
    dates = _REPORT_DAY.findall(text)
    if len(dates) != 1:
        return None
    day = dates[0]
    offsets = {"今天": 0, "昨天": 1, "昨日": 1, "前天": 2}
    try:
        report_day = (
            today - timedelta(days=offsets[day]) if day in offsets else date.fromisoformat(day)
        )
    except ValueError:
        return None
    match = _REPORT_QUESTION.fullmatch(text.replace(day, "", 1))
    if not match:
        return None
    fields = tuple(dict.fromkeys(re.findall(_REPORT_FIELD, match["fields"])))
    return ReportQuery(well, report_day, fields)


@cache
def _query_catalog() -> dict[str, str]:
    """Use the captured records and analysis catalogs to identify supported read tools."""
    path = voice_resource("agent-skills/eisc-query/references/field_definitions.json")
    entries = json.loads(path.read_text(encoding="utf-8"))["tools"]
    return {name: entry["server"] for name, entry in entries.items()}


class EiscMcpService:
    """Expose agent endpoints, test connectivity, and read a scoped daily report."""

    def __init__(
        self,
        config: EiscMcpConfig,
        settings: Any = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config
        self._settings = settings
        self._transport = transport

    @property
    def config(self) -> EiscMcpConfig:
        return self._config

    def view(self) -> EiscMcpConfigView:
        return self._config.view()

    async def reconfigure(self, candidate: EiscMcpConfig) -> EiscMcpConfigView:
        if self._settings is not None:
            candidate.apply(self._settings)
        self._config = candidate
        return candidate.view()

    async def maintain_agent_connections(self, agent: AgentClient) -> None:
        """Reconnect configured EISC servers the agent reports as failed."""
        delay = RECONNECT_INTERVAL
        while True:
            config = self._config
            names = [name for _, name, url in config.endpoints() if url]
            if names:
                try:
                    statuses = await agent.mcp_server_statuses(timeout=AGENT_MCP_STATUS_TIMEOUT)
                except AgentUpstreamError:
                    delay = min(delay * 2, RECONNECT_MAX_DELAY)
                else:
                    failed = [name for name in names if statuses.get(name) == "failed"]
                    if failed and self._config is config:
                        await asyncio.gather(*(self._reconnect(agent, name) for name in failed))
                        delay = min(delay * 2, RECONNECT_MAX_DELAY)
                    else:
                        delay = RECONNECT_INTERVAL
            else:
                delay = RECONNECT_INTERVAL
            await asyncio.sleep(delay)

    async def _reconnect(self, agent: AgentClient, name: str) -> None:
        with suppress(AgentUpstreamError):
            await agent.reconnect_mcp_server(name, timeout=AGENT_MCP_RECONNECT_TIMEOUT)

    async def daily_depth_answer(
        self, well: str, query_date: date, *, timeout: float = DAILY_DEPTH_TIMEOUT
    ) -> str | None:
        return await self.report_answer(ReportQuery(well, query_date, ("井深",)), timeout=timeout)

    async def report_answer(
        self, query: ReportQuery, *, timeout: float = DAILY_DEPTH_TIMEOUT
    ) -> str | None:
        """Return only requested measurements from a unique same-well, same-day record."""
        well = query.well
        url = self._config.records_url
        if not url or timeout <= 0:
            return None
        day = query.day.isoformat()
        call = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": DAILY_REPORT_TOOL,
                "arguments": {"well_name": well, "query_date": day},
            },
        }
        try:

            async def request(body):
                return await self._read(url, RECORDS_NAME, body, min(timeout, DAILY_DEPTH_TIMEOUT))

            result = await tool_request(request, well_registry(), call)
            return _report_measurements(
                result, result.get("_meta", {}).get("well_name", well), day, query.fields
            )
        except (httpx.HTTPError, TimeoutError, ValueError):
            return None

    async def agent_request(self, url: str, name: str, body) -> dict | None:
        async def request(message):
            return await self._read(url, name, message, REQUEST_TIMEOUT)

        return await dispatch(body, request, well_registry(), name)

    async def test(self, candidate: EiscMcpConfig | None = None) -> dict:
        config = candidate if candidate is not None else self._config
        started = time.monotonic()
        checks = await asyncio.gather(
            *(self._probe(stage, url) for stage, _, url in config.endpoints())
        )
        statuses = {check["status"] for check in checks}
        if len(statuses) == 1:
            status = statuses.pop()
        else:
            status = "partial" if "ok" in statuses else "failed"
        return {
            "status": status,
            "checks": checks,
            "latency_ms": round((time.monotonic() - started) * 1000, 2),
        }

    async def _probe(self, stage: str, url: str) -> dict:
        check = {
            "source": "backend",
            "stage": stage,
            "status": "incomplete",
            "code": "configuration_incomplete",
            "latency_ms": 0.0,
        }
        if not url:
            return check
        started = time.monotonic()
        try:
            items = (await self._request(url, TOOLS_BODY, REQUEST_TIMEOUT)).get("tools")
            if not isinstance(items, list) or not items:
                raise ValueError("EISC MCP response omitted the tool list")
            check.update(status="ok", code="mcp_tools_available")
        except (httpx.HTTPError, TimeoutError):
            check.update(status="failed", code="mcp_connection_failed")
        except ValueError:
            check.update(status="failed", code="mcp_protocol_error")
        check["latency_ms"] = round((time.monotonic() - started) * 1000, 2)
        return check

    async def _read(self, url: str, server: str, body: dict, timeout: float) -> dict:
        params = body.get("params") or {}
        name = params.get("name") if isinstance(params, dict) else None
        if (
            active_retrievals.get() is None
            or body["method"] != "tools/call"
            or not isinstance(name, str)
            or _query_catalog().get(name) != server
        ):
            return await self._request(url, body, timeout)

        async def fetch():
            try:
                return await self._request(url, body, timeout)
            except (httpx.HTTPError, TimeoutError, ValueError):
                return None

        # MCP progress tokens identify individual requests, including identical business reads.
        key = (server, url, name, json.dumps(params.get("arguments", {}), sort_keys=True))
        result = await read_once(key, fetch)
        if result is None:
            raise ValueError("EISC request failed")
        return result

    async def _request(self, url: str, body: dict, timeout: float) -> dict:
        return await mcp_request(url, body, timeout, self._transport)


def _report_measurements(result: dict, well: str, day: str, fields: tuple[str, ...]) -> str | None:
    """Render requested measurements from one unambiguous report record."""
    content = result.get("content")
    if result.get("isError") or not isinstance(content, list) or len(content) != 1:
        return None
    item = content[0]
    if not isinstance(item, dict) or item.get("type") != "text":
        return None
    text = item.get("text")
    if not isinstance(text, str):
        return None
    row = json.loads(text)
    if isinstance(row, list):
        if len(row) != 1:
            return None
        row = row[0]
    if (
        not isinstance(row, dict)
        or not isinstance(row.get("wellName"), str)
        or not well_registry().matches_record(well, row["wellName"])
        or row.get("dailyDate") not in (day, day + " 00:00:00")
    ):
        return None
    reported = []
    missing = []
    for label in fields:
        key, unit = REPORT_FIELDS[label]
        value = row.get(key)
        if (
            type(value) not in (int, float)
            or value < 0
            or (type(value) is float and not math.isfinite(value))
        ):
            missing.append(label)
            continue
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        reported.append(f"{label}为{value}{unit}")
    if not reported:
        return None
    label = well if well.endswith("井") else f"{well}井"
    answer = f"{label}的日报" + "，".join(reported) + "。"
    if missing:
        answer += "这条日报未提供可核实的" + "、".join(missing) + "。"
    return answer

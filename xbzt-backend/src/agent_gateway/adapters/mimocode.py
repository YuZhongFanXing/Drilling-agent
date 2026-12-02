"""MiMo-Code HTTP session and generation adapter."""

import asyncio
import hashlib
import json
import logging
import secrets
import time
from collections.abc import AsyncGenerator
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import quote
from weakref import WeakValueDictionary

import httpx

from agent_gateway.client import (
    AgentPromptOptions,
    AgentReply,
    AgentUpstreamError,
    TextCallback,
    public_session_title,
)
from agent_gateway.turn_context import (
    DIRECT_RECORD,
    model_step_timing,
    native_abort_acknowledged,
    record_answer_part,
    skipped_record_part,
)

logger = logging.getLogger(__name__)


class MiMoCodeAgentClient:
    """Use the resident agent's native HTTP session and event APIs."""

    def __init__(
        self,
        url: str,
        cwd: Path,
        timeout: float,
        *,
        progress_timeout: float,
        output_idle_timeout: float | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.cwd = cwd.resolve()
        self.timeout = timeout
        self.progress_timeout = progress_timeout
        self.output_idle_timeout = (
            progress_timeout if output_idle_timeout is None else output_idle_timeout
        )
        self._event_lock = asyncio.Lock()
        self._prompt_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._http = httpx.AsyncClient(
            base_url=url.rstrip("/"), timeout=timeout, transport=transport, trust_env=False
        )

    async def close(self) -> None:
        await self._http.aclose()

    async def _request(self, method: str, path: str, *, raw: bool = False, **kwargs) -> Any:
        started = time.monotonic()
        status_code = None
        operation = path if path in {"/global/health", "/session"} else "/session/{session_id}"
        if path == "/mcp":
            operation = path
        elif path.startswith("/mcp/") and path.endswith("/connect"):
            operation = "/mcp/{name}/connect"
        elif path.endswith("/message"):
            operation += "/message"
        elif path.endswith("/abort"):
            operation += "/abort"
        try:
            async with asyncio.timeout(kwargs.get("timeout", self.timeout)):
                response = await self._http.request(
                    method,
                    path,
                    params={"directory": str(self.cwd), **kwargs.pop("params", {})},
                    **kwargs,
                )
                status_code = response.status_code
                response.raise_for_status()
                return response if raw else response.json()
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise AgentUpstreamError(504, "Agent request timed out") from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            raise AgentUpstreamError(
                status if status in {404, 409, 503} else 502, "Agent request failed"
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise AgentUpstreamError(502, "Agent response unavailable or invalid") from exc
        finally:
            logger.log(
                logging.DEBUG if operation in {"/global/health", "/mcp"} else logging.INFO,
                "agent.request",
                extra={
                    "event": "agent.request",
                    "fields": {
                        "duration_ms": round((time.monotonic() - started) * 1000, 3),
                        "method": method,
                        "operation": operation,
                        "status_code": status_code,
                    },
                },
            )

    @staticmethod
    def _path(session_id: str) -> str:
        return "/session/" + quote(session_id, safe="")

    @staticmethod
    def _message_id(created_ms: int, suffix: str) -> str:
        # Native assistant IDs sort after their user message within the same millisecond.
        return f"msg_g{created_ms << 12:016x}{suffix[:9]}"

    def _scoped(self, session: Any) -> bool:
        return (
            isinstance(session, dict)
            and isinstance(session.get("directory"), str)
            and Path(session["directory"]).resolve() == self.cwd
        )

    async def health(self) -> dict[str, Any]:
        result = await self._request("GET", "/global/health")
        if not isinstance(result, dict) or result.get("healthy") is not True:
            raise AgentUpstreamError(503, "Agent service is not healthy")
        return {"status": "ready", "interface": "http", "version": result.get("version")}

    async def mcp_server_statuses(self, *, timeout: float) -> dict[str, str]:
        """Read connection states from the native MCP registry."""
        result = await self._request("GET", "/mcp", timeout=timeout)
        if not isinstance(result, dict):
            raise AgentUpstreamError(502, "Agent MCP status is invalid")
        return {
            name: entry["status"]
            for name, entry in result.items()
            if isinstance(entry, dict) and isinstance(entry.get("status"), str)
        }

    async def reconnect_mcp_server(self, name: str, *, timeout: float) -> None:
        """Ask the native agent to reconnect a configured MCP server."""
        await self._request("POST", f"/mcp/{quote(name, safe='')}/connect", timeout=timeout)

    async def create_session(self) -> str:
        """Create an empty session in this adapter's working directory."""
        session = await self._request("POST", "/session", json={})
        if not self._scoped(session) or not isinstance(session.get("id"), str):
            raise AgentUpstreamError(502, "Agent created an invalid session")
        return session["id"]

    async def record_event(self, session_id: str, event_id: str, data: dict[str, Any]) -> None:
        """Store external event data as machine context without generating a reply."""
        if not event_id or not isinstance(data, dict):
            raise ValueError("An event ID and JSON object are required")
        body = json.dumps(
            {"type": "business_event", "event_id": event_id, "data": data},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        digest = hashlib.sha256(f"{session_id}\0{event_id}".encode()).hexdigest()
        message_id = "msg_" + digest
        part_id = "prt_" + digest
        await self._record_context(session_id, message_id, part_id, body)

    async def record_answer(
        self,
        session_id: str,
        turn_id: str,
        created_ms: int,
        question: str,
        answer: str,
        *,
        message_id: str | None = None,
    ) -> None:
        """Record the user question and its completed answer without requesting a reply."""
        digest = hashlib.sha256(f"{session_id}\0{turn_id}".encode()).hexdigest()
        # Match ascending native IDs so subsequent prompts can see the record before their watermark.
        part_id = "prt_" + digest
        body = json.dumps(
            {"type": DIRECT_RECORD, "question": question, "answer": answer},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        if message_id is not None:
            path = self._path(session_id) + "/message/" + quote(message_id, safe="")
            try:
                message = await self._request("GET", path)
            except AgentUpstreamError as exc:
                if exc.status_code != 404:
                    raise
            else:
                info = message.get("info", {}) if isinstance(message, dict) else {}
                if info.get("id") != message_id or info.get("role") != "user":
                    raise AgentUpstreamError(502, "Agent fallback history target is invalid")
                await self._request(
                    "PATCH",
                    path + "/part/" + part_id,
                    json={
                        "id": part_id,
                        "sessionID": session_id,
                        "messageID": message_id,
                        "type": "text",
                        "text": body,
                        "synthetic": True,
                    },
                )
                return
        await self._record_context(
            session_id, self._message_id(created_ms, digest), part_id, body, question=question
        )

    async def _record_context(
        self,
        session_id: str,
        message_id: str,
        part_id: str,
        body: str,
        *,
        question: str | None = None,
    ) -> None:
        try:
            async with asyncio.timeout(self.timeout):
                async with self._event_lock:
                    await self.get_session(session_id)
                    path = self._path(session_id) + "/message"
                    try:
                        existing = await self._request("GET", path + "/" + message_id)
                    except AgentUpstreamError as exc:
                        if exc.status_code != 404:
                            raise
                    else:
                        self._check_event(existing, message_id, part_id, body)
                        return
                    parts = [{"id": part_id, "type": "text", "text": body, "synthetic": True}]
                    if question is not None:
                        # Native history sorts parts by ID. Keep the user text before the answer.
                        question_id = part_id.replace("prt_", "prt_-", 1)
                        parts.insert(0, {"id": question_id, "type": "text", "text": question})
                    result = await self._request(
                        "POST",
                        path,
                        json={
                            "messageID": message_id,
                            "noReply": True,
                            "source": "user" if question is not None else "hook",
                            "parts": parts,
                        },
                    )
                    self._check_event(result, message_id, part_id, body)
        except TimeoutError as exc:
            raise AgentUpstreamError(504, "Agent event recording timed out") from exc

    @staticmethod
    def _check_event(result: Any, message_id: str, part_id: str, body: str) -> None:
        if (
            not isinstance(result, dict)
            or result.get("info", {}).get("id") != message_id
            or result.get("info", {}).get("role") != "user"
            or not any(
                part.get("id") == part_id and part.get("text") == body
                for part in result.get("parts", [])
                if isinstance(part, dict)
            )
        ):
            raise AgentUpstreamError(409, "Agent event ID has conflicting content")

    async def list_sessions(self) -> list[dict[str, Any]]:
        result = await self._request("GET", "/session")
        if not isinstance(result, list):
            raise AgentUpstreamError(502, "Agent session list is invalid")
        return [item for item in result if self._scoped(item) and not item.get("parentID")]

    async def get_session(self, session_id: str) -> dict[str, Any]:
        result = await self._request("GET", self._path(session_id))
        if not self._scoped(result):
            raise AgentUpstreamError(404, "Agent session does not exist")
        return result

    async def watch_session_titles(self, session_id: str) -> AsyncGenerator[tuple[str, int], None]:
        """Follow one session and reconcile its latest title after reconnecting."""
        last_revision = 0
        while True:
            try:
                async with self._http.stream(
                    "GET",
                    "/event",
                    params={"directory": str(self.cwd)},
                    timeout=httpx.Timeout(self.timeout, read=max(self.timeout, 30.0)),
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        event = json.loads(line[5:])
                        if not isinstance(event, dict):
                            continue
                        if event.get("type") == "server.connected":
                            info = await self.get_session(session_id)
                        elif event.get("type") == "session.updated":
                            props = event.get("properties")
                            if not isinstance(props, dict) or props.get("sessionID") != session_id:
                                continue
                            info = props.get("info")
                            if not self._scoped(info) or info.get("id") != session_id:
                                continue
                        else:
                            continue
                        title, revision = public_session_title(info)
                        if revision is not None and revision > last_revision:
                            last_revision = revision
                            yield title, revision
            except (AgentUpstreamError, httpx.HTTPError, ValueError) as exc:
                logger.debug("agent.title_stream_reconnecting error_type=%s", type(exc).__name__)
            await asyncio.sleep(1)

    async def get_session_history(
        self, session_id: str
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        try:
            async with asyncio.timeout(self.timeout):
                session = await self.get_session(session_id)
                messages = []
                cursor = None
                seen = set()
                while True:
                    params = {"limit": 1000}
                    if cursor:
                        params["before"] = cursor
                    response = await self._request(
                        "GET", self._path(session_id) + "/message", raw=True, params=params
                    )
                    try:
                        page = response.json()
                    except ValueError as exc:
                        raise AgentUpstreamError(502, "Agent messages are invalid") from exc
                    if not isinstance(page, list) or any(
                        not isinstance(item, dict) for item in page
                    ):
                        raise AgentUpstreamError(502, "Agent messages are invalid")
                    messages = page + messages
                    cursor = response.headers.get("x-next-cursor")
                    if not cursor:
                        return session, messages
                    if cursor in seen:
                        raise AgentUpstreamError(502, "Agent history cursor repeated")
                    seen.add(cursor)
        except TimeoutError as exc:
            raise AgentUpstreamError(504, "Agent history request timed out") from exc

    async def _session_action(self, method: str, session_id: str, suffix: str = "") -> bool:
        try:
            async with asyncio.timeout(self.timeout):
                await self.get_session(session_id)
                result = await self._request(method, self._path(session_id) + suffix)
        except TimeoutError as exc:
            raise AgentUpstreamError(504, "Agent session operation timed out") from exc
        acknowledged = native_abort_acknowledged(result) if suffix == "/abort" else result is True
        if not acknowledged:
            raise AgentUpstreamError(502, "Agent session operation failed")
        return True

    async def delete_session(self, session_id: str) -> bool:
        try:
            return await self._session_action("DELETE", session_id)
        except AgentUpstreamError as exc:
            if exc.status_code == 404:
                return True
            raise

    async def abort(self, session_id: str) -> bool:
        return await self._session_action("POST", session_id, "/abort")

    async def _record_reply(self, session_id: str, skipped: dict, part_id: str) -> dict:
        """Find the persisted answer next to its owning tool, after a skipped continuation."""
        messages = await self._request(
            "GET", self._path(session_id) + "/message", params={"limit": 3}
        )
        for message in reversed(messages):
            info = message.get("info", {})
            if info.get("role") == "user":
                break
            part = record_answer_part(message, skipped.get("parentID"), part_id)
            if part:
                return {"info": info, "parts": [part]}
        raise AgentUpstreamError(502, "Agent record reply is missing")

    async def prompt_text(
        self,
        session_id: str | None,
        text: str,
        *,
        on_text: TextCallback | None = None,
        options: AgentPromptOptions | None = None,
    ) -> AgentReply:
        if session_id is None:
            session_id = await self.create_session()
        else:
            await self.get_session(session_id)
        # Native abort applies to the entire session. Finish the old prompt's
        # cancellation before a subsequent request can start in that session.
        lock = self._prompt_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            return await self._prompt_text(session_id, text, on_text=on_text, options=options)

    async def _prompt_text(
        self,
        session_id: str,
        text: str,
        *,
        on_text: TextCallback | None,
        options: AgentPromptOptions | None,
    ) -> AgentReply:
        started = time.monotonic()
        user_message_id = self._message_id(time.time_ns() // 1_000_000, secrets.token_hex(5))
        payload: dict[str, Any] = {
            "messageID": user_message_id,
            "parts": [{"type": "text", "text": text}],
        }
        if options is not None:
            if options.agent is not None:
                payload["agent"] = options.agent
            if options.variant is not None:
                payload["variant"] = options.variant
            if options.provider_id is not None and options.model_id is not None:
                payload["model"] = {"providerID": options.provider_id, "modelID": options.model_id}
        logger.info(
            "agent.prompt_started",
            extra={
                "event": "agent.prompt_started",
                "fields": {
                    "session_id": session_id,
                    "input_chars": len(text),
                },
            },
        )
        steps: dict[str, dict] = {}
        activities: dict[str, dict] = {}
        chunks: list[str] = []
        emitted: dict[str, str] = {}
        first_event_at: float | None = None
        first_text_at: float | None = None

        async def deliver(part_id: str, value: str, progress: asyncio.Timeout) -> None:
            if not value:
                return
            emitted[part_id] = emitted.get(part_id, "") + value
            chunks.append(value)
            progress.reschedule(asyncio.get_running_loop().time() + self.output_idle_timeout)
            if on_text:
                await on_text(value)

        async def events(response: httpx.Response, progress: asyncio.Timeout) -> None:
            nonlocal first_event_at, first_text_at
            messages: set[str] = set()
            parts: set[tuple[str, str]] = set()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:])
                if first_event_at is None:
                    first_event_at = time.monotonic()
                    logger.info(
                        "agent.prompt_first_event",
                        extra={
                            "event": "agent.prompt_first_event",
                            "fields": {
                                "session_id": session_id,
                                "duration_ms": round((first_event_at - started) * 1000, 3),
                            },
                        },
                    )
                props = event.get("properties", {})
                if event.get("type") == "message.updated":
                    info = props.get("info", {})
                    if (
                        info.get("sessionID") == session_id
                        and info.get("role") == "assistant"
                        and info.get("parentID") == user_message_id
                        and info.get("agentID", "main") == "main"
                        and (message_id := info.get("id"))
                    ):
                        messages.add(message_id)
                        steps[message_id] = info
                elif (
                    event.get("type") == "session.retry.attempt"
                    and props.get("sessionID") == session_id
                    and (
                        props.get("messageID") == user_message_id
                        or props.get("messageID") in messages
                    )
                    and props.get("scope") in {"request", "live-step"}
                    and props.get("kind") in {"network", "server", "rate_limit", "stream"}
                ):
                    raise AgentUpstreamError(503, "Model provider unavailable")
                elif event.get("type") == "message.part.updated":
                    part = props.get("part", {})
                    if part.get("sessionID") == session_id and part.get("type") in (
                        "tool",
                        "reasoning",
                        "text",
                    ):
                        activities.setdefault(part.get("messageID"), {})[part.get("id")] = {
                            "type": part.get("type"),
                            "time": part.get("time"),
                            "ignored": part.get("ignored"),
                            "synthetic": part.get("synthetic"),
                            "state": {"time": (part.get("state") or {}).get("time")},
                        }
                    if (
                        part.get("sessionID") == session_id
                        and part.get("type") == "text"
                        and not part.get("ignored")
                        and not part.get("synthetic")
                    ):
                        parts.add((part.get("messageID"), part.get("id")))
                elif (
                    event.get("type") == "message.part.delta"
                    and props.get("sessionID") == session_id
                    and props.get("field") == "text"
                    and props.get("messageID") in messages
                    and (props.get("messageID"), props.get("partID")) in parts
                ):
                    value = props.get("delta")
                    if isinstance(value, str):
                        if first_text_at is None:
                            first_text_at = time.monotonic()
                            logger.info(
                                "agent.prompt_first_text",
                                extra={
                                    "event": "agent.prompt_first_text",
                                    "fields": {
                                        "session_id": session_id,
                                        "duration_ms": round((first_text_at - started) * 1000, 3),
                                    },
                                },
                            )
                        await deliver(props["partID"], value, progress)
            raise AgentUpstreamError(502, "Agent event stream disconnected")

        tasks: list[asyncio.Task] = []
        try:
            async with asyncio.timeout(self.progress_timeout) as progress:
                async with self._http.stream(
                    "GET", "/event", params={"directory": str(self.cwd)}, timeout=None
                ) as response:
                    response.raise_for_status()
                    event_task = asyncio.create_task(events(response, progress))
                    prompt_task = asyncio.create_task(
                        self._request(
                            "POST",
                            self._path(session_id) + "/message",
                            json=payload,
                            timeout=None,
                        )
                    )
                    tasks = [event_task, prompt_task]
                    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    if event_task in done:
                        await event_task
                    reply = await prompt_task
                    event_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await event_task
                    if not isinstance(reply, dict) or not isinstance(reply.get("info"), dict):
                        raise AgentUpstreamError(502, "Agent reply is invalid")
                    info = reply["info"]
                    if info.get("parentID") != user_message_id:
                        raise AgentUpstreamError(502, "Agent reply belongs to a different prompt")
                    if part_id := skipped_record_part(reply):
                        reply = await self._record_reply(session_id, info, part_id)
                        info = reply["info"]
                    if (
                        info.get("error")
                        or info.get("role") != "assistant"
                        or info.get("agentID", "main") != "main"
                    ):
                        raise AgentUpstreamError(502, "Agent prompt failed")
                    if message_id := info.get("id"):
                        steps[message_id] = info
                        activities[message_id] = {
                            part.get("id"): part for part in reply.get("parts", [])
                        }
                    for part in reply.get("parts", []):
                        if (
                            part.get("type") == "text"
                            and isinstance(part.get("text"), str)
                            and not part.get("ignored")
                            and not part.get("synthetic")
                        ):
                            part_id = str(part.get("id"))
                            previous = emitted.get(part_id, "")
                            if not part["text"].startswith(previous):
                                raise AgentUpstreamError(502, "Agent text stream is inconsistent")
                            await deliver(part_id, part["text"][len(previous) :], progress)
        except (Exception, asyncio.CancelledError) as exc:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if tasks and not (isinstance(exc, AgentUpstreamError) and exc.status_code == 409):
                with suppress(AgentUpstreamError):
                    await self.abort(session_id)
            if isinstance(exc, asyncio.CancelledError):
                raise
            if isinstance(exc, AgentUpstreamError):
                exc.message_id = user_message_id if tasks else None
                raise
            raise AgentUpstreamError(
                504 if isinstance(exc, TimeoutError) else 502,
                "Agent prompt interrupted",
                message_id=user_message_id if tasks else None,
            ) from exc
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            logger.info(
                "agent.prompt_finished",
                extra={
                    "event": "agent.prompt_finished",
                    "fields": {
                        "session_id": session_id,
                        "duration_ms": round((time.monotonic() - started) * 1000, 3),
                        "first_event_ms": round((first_event_at - started) * 1000, 3)
                        if first_event_at
                        else None,
                        "first_text_ms": round((first_text_at - started) * 1000, 3)
                        if first_text_at
                        else None,
                        "output_chars": sum(len(chunk) for chunk in chunks),
                    },
                },
            )
        timings = tuple(
            t
            for mid, info in steps.items()
            if not info.get("error")
            and (t := model_step_timing(info, list(activities.get(mid, {}).values())))
        )
        return AgentReply(session_id, tuple(chunks), timings)

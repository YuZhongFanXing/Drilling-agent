"""Forward the configured EISC tools with a verified well identity."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from .well_registry import WellRegistry

INITIALIZE_BODY = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "xbzt-backend", "version": "1.0"},
    },
}
INITIALIZED_BODY = {"jsonrpc": "2.0", "method": "notifications/initialized"}
TOOLS_BODY = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}


async def tool_request(request, registry: WellRegistry, body: dict) -> dict:
    """Bind a complete well name before the outbound call and return its identity to the client."""
    params = body.get("params") or {}
    args = params.get("arguments") if isinstance(params, dict) else None
    well = None
    if (
        body["method"] == "tools/call"
        and isinstance(args, dict)
        and isinstance(args.get("well_name"), str)
    ):
        well = registry.resolve(args["well_name"])
        if not well and registry.is_ambiguous(args["well_name"]):
            return {
                "isError": True,
                "content": [{"type": "text", "text": "请先确认完整的登记井名和编号。"}],
            }
        if well:
            body = {**body, "params": {**params, "arguments": {**args, "well_name": well.name}}}
    result = await request(body)
    if well:
        result = {
            **result,
            "_meta": {**(result.get("_meta") or {}), "well_name": well.name},
        }
    return result


async def dispatch(body, request, registry, server_name):
    """Serve the records or analysis tool catalog over HTTP or standard input/output."""
    if not isinstance(body, dict) or not isinstance(body.get("method"), str):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid request"},
        }
    method = body["method"]
    rpc = {"jsonrpc": "2.0", "id": body.get("id")}
    if "id" not in body:
        return None
    if method == "initialize":
        result = {
            "protocolVersion": INITIALIZE_BODY["params"]["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": server_name, "version": "1.0"},
        }
    elif method == "ping":
        result = {}
    elif method in ("tools/list", "tools/call"):
        try:
            result = await tool_request(request, registry, body)
            # MCP metadata belongs to the client. The model sees the content blocks.
            meta = result.get("_meta") or {}
            if method == "tools/call" and meta.get("well_name"):
                identity = {
                    "type": "text",
                    "text": f"本次查询已匹配登记井名「{meta['well_name']}」。沿用此井名。"
                    "适用来源均无所问记录时，直接说明该井未查到这项数据。",
                }
                result = {**result, "content": [*result.get("content", []), identity]}
        except (httpx.HTTPError, TimeoutError, ValueError):
            return {**rpc, "error": {"code": -32603, "message": "EISC request failed"}}
    else:
        return {**rpc, "error": {"code": -32601, "message": "Method not found"}}
    return {**rpc, "result": result}


async def mcp_request(
    url: str, body: dict, timeout: float, transport=None, headers: dict | None = None
) -> dict:
    """Complete one upstream MCP request within a single handshake and response budget."""
    headers = {"Accept": "application/json, text/event-stream", **(headers or {})}
    deadline = asyncio.get_running_loop().time() + timeout
    async with httpx.AsyncClient(
        timeout=timeout,
        trust_env=False,
        follow_redirects=False,
        transport=transport,
    ) as client:
        try:
            # SSE keep-alives do not renew the budget for the routed question.
            async with asyncio.timeout_at(deadline):
                async with client.stream(
                    "POST", url, json=INITIALIZE_BODY, headers=headers
                ) as response:
                    response.raise_for_status()
                    if session := response.headers.get("mcp-session-id"):
                        headers["Mcp-Session-Id"] = session
                    handshake = await _rpc_result(response, INITIALIZE_BODY["id"])
                version = handshake.get("protocolVersion")
                if not isinstance(version, str) or not version:
                    raise ValueError("MCP response omitted the protocol version")
                headers["MCP-Protocol-Version"] = version
                async with client.stream(
                    "POST", url, json=INITIALIZED_BODY, headers=headers
                ) as response:
                    response.raise_for_status()
                async with client.stream("POST", url, json=body, headers=headers) as response:
                    response.raise_for_status()
                    return await _rpc_result(response, body["id"])
        finally:
            if "Mcp-Session-Id" in headers and asyncio.get_running_loop().time() < deadline:
                with suppress(httpx.HTTPError, TimeoutError):
                    async with (
                        asyncio.timeout_at(deadline),
                        client.stream("DELETE", url, headers=headers),
                    ):
                        pass


async def _rpc_result(response: httpx.Response, request_id: int) -> dict:
    content_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type == "text/event-stream":
        payload = await _sse_response(response, request_id)
    else:
        await response.aread()
        payload = response.json()
    if (
        isinstance(payload, dict)
        and payload.get("jsonrpc") == "2.0"
        and payload.get("id") == request_id
        and isinstance(payload.get("result"), dict)
    ):
        return payload["result"]
    raise ValueError("Invalid MCP response")


async def _sse_response(response: httpx.Response, request_id: int) -> dict:
    """Read the JSON-RPC reply to this POST, skipping unrelated SSE messages."""
    response.encoding = "utf-8-sig"
    data: list[str] = []
    async for line in response.aiter_lines():
        if line:
            field, _, value = line.partition(":")
            if field == "data":
                data.append(value.removeprefix(" "))
            continue
        message = "\n".join(data)
        data.clear()
        if not message.strip():
            continue
        payload = json.loads(message)
        if (
            isinstance(payload, dict)
            and "method" not in payload
            and payload.get("id") == request_id
        ):
            return payload
    raise ValueError("MCP event stream closed without the requested response")

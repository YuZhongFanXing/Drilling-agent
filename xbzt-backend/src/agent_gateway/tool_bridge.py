"""Authenticated callbacks from tools in the resident Agent process."""

import asyncio
import json
import logging
import re
import secrets
import time
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime
from typing import Any, Self

from anyio import CancelScope
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.datastructures import State
from starlette.types import Send

from agent_gateway.client import AgentPromptOptions, AgentReply, AgentUpstreamError, TextCallback
from agent_gateway.eisc_mcp import ReportQuery, explicit_daily_report
from agent_gateway.kb_routes import (
    RetrieveRequest,
    interactive_retrieval,
    render_document_excerpt,
    retrieve_documents,
)
from agent_gateway.mqtt_query import (
    ambiguous_well,
    mqtt_route,
    mqtt_tools,
    query_alarms,
    query_expert_commands,
    query_formation_risks,
    query_latest,
    query_models,
    query_recommendation,
    query_topics,
    realtime_snapshot,
    realtime_topic,
    topic_well_scope,
    valid_risk_range,
)
from agent_gateway.sip_control import notify_redial
from agent_gateway.source_router import load_known_wells, normalize_well, well_registry
from agent_gateway.timeouts import WEBSOCKET_SEND_TIMEOUT
from agent_gateway.turn_context import (
    KB_FIXED_NOTICES,
    MAX_LOOKUP_QUESTION_CHARS,
    AnswerGuard,
    DocumentEvidence,
    PreparedTurn,
    contains_cjk,
    lookup_budget,
    prepare_turn,
)
from agent_gateway.turn_retrievals import TurnRetrievals, retrieval_scope
from voice_gateway.farewell import fixed_prompt_text

router = APIRouter(prefix="/internal/agent", include_in_schema=False)
logger = logging.getLogger(__name__)
MODEL_RECOVERY_SECONDS = 5.0
FALLBACK_HISTORY_SECONDS = 1.0
SOURCE_FAILURE_INSTRUCTIONS = (
    "优先使用本轮已取得的适用证据。用户限定来源时遵守其范围。"
    "某项缺证或来源查空时，查能核实同一对象、日期与口径的其他可用来源，再回答缺项。"
    "来源已明确断开或查询超时时，本轮跳过该项重复查询，尽快答复。"
    "逐项回答已核实的内容，并明确哪些所问项因数据不可用无法核实。"
    "不得用不同的井、日期、测量口径或相近条款填补缺项。"
    "如果全部所问项均没有适用依据，只说明无法核实的原因。"
)


def mqtt_topic_scope(state: State) -> tuple[str | None, str]:
    """Derive the typed query scope from the current concrete subscriptions."""
    filters = tuple(state.mqtt.collection_filters)
    realtime = realtime_topic(filters, "")
    rig = realtime.rsplit("/", 2)[1] if realtime else ""
    well = topic_well_scope(filters)
    if well == "":
        well = topic_well_scope(state.mqtt.state_cache.keys())
    return well, rig if rig not in {"+", "#"} else ""


def current_voice_well(state: State) -> str:
    """Read the case-preserving realtime well name from this backend's selected rig."""
    if not state.mqtt.connected.is_set():
        return ""
    well, rig = mqtt_topic_scope(state)
    if well is None:
        return ""
    _, _, payload = realtime_snapshot(state.mqtt.state_cache, rig)
    name = payload.get("井号")
    return name.strip() if isinstance(name, str) else ""


def _authorized(request: Request) -> None:
    expected = "Bearer " + request.app.state.agent_tool_token
    if not secrets.compare_digest(
        request.headers.get("authorization", "").encode(), expected.encode()
    ):
        raise HTTPException(401, "Agent tool authentication failed")


def _rpc_error(request_id: Any, code: int, message: str) -> JSONResponse:
    return JSONResponse(
        {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}
    )


def _mqtt_result(request_id: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "result": {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                }
            ],
            "structuredContent": payload,
            "isError": False,
        },
    }


class NewConversationRequest(BaseModel):
    """Identify the calling Agent session without accepting a device or target."""

    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(min_length=1, max_length=128)


class SipRedialRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hardware_code: str = Field(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")
    request_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")


@router.post("/new-conversation")
async def new_conversation(body: NewConversationRequest, request: Request):
    _authorized(request)
    connections = [
        connection
        for connection in request.app.state.realtime_sessions
        if connection.agent_session_id == body.session_id
        and not connection.closing
        and not connection.cleaned_up
    ]
    if len(connections) != 1:
        raise HTTPException(409, "No active conversation for this tool request")
    try:
        conversation_id = connections[0].schedule_new_conversation()
    except ValueError as exc:
        raise HTTPException(409, "Conversation cannot be changed during this operation") from exc
    return {"conversation_id": conversation_id, "status": "scheduled"}


@router.post("/sip/redial")
async def sip_redial(body: SipRedialRequest, request: Request):
    """Notify the App; the App performs the Linphone redial locally."""
    _authorized(request)
    delivered = await notify_redial(
        request, body.hardware_code, source="agent", request_id=body.request_id
    )
    if delivered == 0:
        raise HTTPException(409, "No active App realtime connection")
    return {"status": "notified", "delivered": delivered, "request_id": body.request_id}


class FastMqttQuery(BaseModel):
    """One original user question for the deterministic MQTT fast path."""

    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=MAX_LOOKUP_QUESTION_CHARS)


@router.post("/mqtt-fast")
async def mqtt_fast(body: FastMqttQuery, request: Request):
    """Route high-confidence realtime MQTT questions without the Agent."""
    _authorized(request)
    return route_question(body.question, request.app.state)


def route_question(question: str, state: State) -> dict[str, Any]:
    """Plan the same business query for voice and HTTP sessions."""
    well, rig = mqtt_topic_scope(state)
    result = mqtt_route(
        state.mqtt.state_cache,
        question=question,
        topic_rig=rig,
        topic_well=well,
        broker_connected=state.mqtt.connected.is_set(),
        collector=state.mqtt.alarm_risks,
        max_bytes=state.settings.mqtt_query_max_bytes,
        max_items=state.settings.mqtt_query_max_items,
    )
    plan = result.get("plan")
    if (
        result["status"] == "unroutable"
        and plan
        and (plan["document"] or (plan["caliber"] == "design" and "kb" in plan["sources"]))
        and not plan["attributes"]
        and plan["caliber"] != "mixed"
    ):
        plan["kb_timeout_seconds"] = state.kb_service.interactive_timeout
    return result


class VoiceTurnIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    turn_id: str = Field(min_length=1, max_length=128)
    session_id: str = Field(min_length=1, max_length=128)


class TurnRequest(VoiceTurnIdentity):
    question: str = Field(min_length=1, max_length=16000)
    well_candidates: tuple[tuple[str, str], ...] = ()


class VoicePromptRequest(VoiceTurnIdentity):
    prompt: str = Field(min_length=1)
    agent: str | None = Field(default=None, min_length=1)
    provider_id: str | None = Field(default=None, min_length=1)
    model_id: str | None = Field(default=None, min_length=1)
    variant: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_model_selection(self) -> Self:
        if (self.provider_id is None) != (self.model_id is None):
            raise ValueError("Model selection requires a provider ID and model ID")
        return self


def _check_turn(owner, turn_id: str, session_id: str) -> None:
    if (
        owner.current_turn_id != turn_id
        or owner.agent_session_id != session_id
        or owner.closing
        or owner.cleaned_up
        or owner.turn_cancellations
        or owner.turn_finishing
    ):
        raise HTTPException(409, "Turn is no longer active")


def _voice_turn_owner(body: VoiceTurnIdentity, state: State):
    owner = next(
        (
            c
            for c in state.realtime_sessions
            if c.current_turn_id == body.turn_id
            and c.agent_session_id == body.session_id
            and c.turn_via_voice
        ),
        None,
    )
    if owner is None:
        raise HTTPException(409, "Turn is no longer active")
    _check_turn(owner, body.turn_id, body.session_id)
    return owner


@router.post("/prepare-turn")
async def prepare_voice_turn(
    body: TurnRequest, request: Request, background_tasks: BackgroundTasks
):
    _authorized(request)
    owner = _voice_turn_owner(body, request.app.state)
    turn = await prepare_answer(
        body.question,
        request.app.state,
        owner,
        body.turn_id,
        well_candidates=body.well_candidates,
        record_direct=False,
    )
    if turn.answer:
        background_tasks.add_task(
            record_local_answer,
            owner.agent,
            body.session_id,
            body.turn_id,
            owner.turn_created_ms,
            body.question,
            turn.answer,
        )
    return asdict(turn)


class VoicePromptResponse(StreamingResponse):
    """Close the agent stream even when the client disconnects during a write."""

    def __init__(self, stream: AsyncGenerator[str, None]) -> None:
        super().__init__(stream, media_type="application/x-ndjson")
        self.stream = stream

    async def stream_response(self, send: Send) -> None:
        async with aclosing(self.stream):
            await super().stream_response(send)


@router.post("/prompt-turn")
async def prompt_voice_turn(body: VoicePromptRequest, request: Request) -> StreamingResponse:
    """Stream a voice turn through the same native agent adapter as text turns."""
    _authorized(request)
    owner = _voice_turn_owner(body, request.app.state)

    async def stream() -> AsyncGenerator[str, None]:
        # The HTTP writer applies backpressure to the event consumer.
        chunks: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1)

        async def on_text(text: str) -> None:
            _check_turn(owner, body.turn_id, body.session_id)
            await chunks.put({"type": "text", "text": text, "at_ms": time.time_ns() // 1_000_000})

        async def produce() -> None:
            try:
                _check_turn(owner, body.turn_id, body.session_id)
                reply = await prompt_prepared_answer(
                    request.app.state,
                    owner,
                    body.turn_id,
                    body.prompt,
                    on_text=on_text,
                    options=AgentPromptOptions(
                        agent=body.agent,
                        provider_id=body.provider_id,
                        model_id=body.model_id,
                        variant=body.variant,
                    ),
                )
                _check_turn(owner, body.turn_id, body.session_id)
                first_text_at_ms = min(
                    (
                        step["started_at_ms"] + step["first_text_ms"]
                        for step in reply.model_steps
                        if "first_text_ms" in step
                    ),
                    default=None,
                )
                terminal = {
                    "type": "done",
                    "model_steps": reply.model_steps,
                    "model_first_text_at_ms": first_text_at_ms,
                }
            except (AgentUpstreamError, HTTPException) as exc:
                terminal = {"type": "error", "status_code": exc.status_code}
            except Exception as exc:  # noqa: BLE001 - report stream failure without private details.
                logger.error("agent.voice_prompt_failed error_type=%s", type(exc).__name__)
                terminal = {"type": "error", "status_code": 502}
            await chunks.put(terminal)

        producer = asyncio.create_task(produce())
        try:
            while True:
                chunk = await chunks.get()
                yield json.dumps(chunk, ensure_ascii=False) + "\n"
                if chunk["type"] != "text":
                    break
        finally:
            producer.cancel()
            with CancelScope(shield=True):
                await asyncio.gather(producer, return_exceptions=True)

    return VoicePromptResponse(stream())


def well_confirmation(
    question: str,
    candidates: tuple[tuple[str, str], ...],
    *,
    unresolved_well: str = "",
    current_well: str = "",
) -> tuple[str, str]:
    """Return an immediate clarification for a well subject, or context for incidental mentions."""
    grouped: dict[str, list[str]] = {unresolved_well: []} if unresolved_well else {}
    if candidates:
        known = load_known_wells() | {normalize_well(current_well)}
        for source, well in dict.fromkeys(candidates):
            if not source or source not in question or normalize_well(source) in known:
                continue
            if well and normalize_well(well) not in known:
                continue
            if unresolved_well and source != unresolved_well:
                continue
            names = grouped.setdefault(source, [])
            if well:
                names.append(well)
    if not grouped:
        return "", ""
    for source, names in grouped.items():
        for occurrence in re.finditer(re.escape(source), question):
            # The voice resolver emits an empty target only for a subject missing its identifier.
            if (
                unresolved_well
                or not names
                or well_registry().subject_context(question, *occurrence.span(), candidate=True)
            ):
                if names:
                    return f"您说的“{source}”是指{'还是'.join(names)}？", ""
                return f"请确认“{source}”的完整井名和编号。", ""
    return "", (
        "以下是这轮待确认的井名及候选。空列表表示需要用户提供完整登记井名。"
        "当片段指代本轮要查询的井时，先请用户确认登记井名。片段与所查井无关时，按用户原话继续。"
        "此时暂不使用未经确认的井名、原片段或默认井查询这项数据。"
        "用户在下一轮确认后，继续回答上一轮的问题。\n" + json.dumps(grouped, ensure_ascii=False)
    )


async def prepare_answer(
    question: str,
    state: State,
    owner,
    turn_id: str,
    *,
    well_candidates: tuple[tuple[str, str], ...] = (),
    record_direct: bool = True,
) -> PreparedTurn:
    """Resolve source, relevance, documents and direct history once for either transport."""
    session_id = owner.agent_session_id
    now = datetime.now().astimezone()
    document_excerpt = ""
    owner.turn_retrievals = TurnRetrievals(turn_id)

    def check_owner() -> None:
        _check_turn(owner, turn_id, session_id)

    async def lookup(question: str, timeout: float | None) -> str | DocumentEvidence:
        nonlocal document_excerpt
        if timeout is not None and (deadline := getattr(owner, "_first_answer_deadline", 0)):
            remaining = deadline - time.monotonic() - WEBSOCKET_SEND_TIMEOUT
            if remaining <= 0:
                return DocumentEvidence("")
            timeout = min(timeout, remaining)
        if plan.get("caliber") == "design" and not plan.get("explicit_well"):
            if not plan.get("well"):
                return DocumentEvidence("")
            question = f"{plan['well']}井。{question}"
        required = interactive_retrieval.set(timeout is not None)
        try:
            with retrieval_scope(owner.turn_retrievals):
                evidence = await state.turn_documents.evidence(question, timeout)
        finally:
            interactive_retrieval.reset(required)
        if isinstance(evidence, DocumentEvidence):
            document_excerpt = evidence.excerpt
        return evidence

    check_owner()
    start = time.monotonic()
    clarification, confirmation = well_confirmation(
        question, well_candidates, current_well=getattr(owner, "voice_well", "")
    )
    route = {}
    if not (clarification or confirmation) and len(question) <= MAX_LOOKUP_QUESTION_CHARS:
        route = route_question(question, state)
    route_ms = round((time.monotonic() - start) * 1000)
    plan = route.get("plan") or {}
    if unresolved_well := plan.get("unresolved_well"):
        clarification, confirmation = well_confirmation(
            question, (), unresolved_well=unresolved_well
        )
    defer_lookup = (
        bool(clarification or confirmation) or route.get("reason") == "uncertain_well_boundary"
    )
    direct = clarification or (
        route.get("answer", "") if route.get("status") == "ok" and not confirmation else ""
    )
    report = None if defer_lookup else explicit_daily_report(question, plan, now.date())
    if not defer_lookup and not direct and (well := plan.get("daily_depth_well")):
        report = report or ReportQuery(well, now.date(), ("井深",))
    if report:
        with retrieval_scope(owner.turn_retrievals):
            measured = await state.eisc_mcp.report_answer(report)
        direct = (
            measured
            or f"本轮无法从{report.well}井{report.day.isoformat()}的日报核实{'、'.join(report.fields)}。"
        )
        if measured and report.day != now.date():
            direct = f"{report.day.isoformat()}，{measured}"
        check_owner()
    start = time.monotonic()
    topic = getattr(state.voice, "topic_reply", None)
    if topic is not None and not (defer_lookup or direct):
        reply = await topic(
            session_id or owner.conversation_id, question, bool(route.get("skip_topic_gate"))
        )
        direct = direct or reply
    verdict_ms = round((time.monotonic() - start) * 1000)
    check_owner()
    if direct:
        turn = PreparedTurn("", None, 0, answer=direct)
    else:
        turn = await prepare_turn(
            question,
            context=confirmation
            or "\n".join(
                filter(
                    None,
                    (
                        route.get("context"),
                        "按本轮所问口径使用已有证据。文件缺项时查询适用的同井记录。"
                        if plan.get("caliber") == "design" and "eisc" in plan.get("sources", ())
                        else "",
                    ),
                )
            ),
            turn_id=None if defer_lookup else turn_id,
            daily_well=None if defer_lookup else plan.get("daily_depth_well"),
            document_timeout=lookup_budget(plan),
            has_search_tool=bool(state.agent_tools and state.agent_tools.get("mcp_url")),
            lookup=None if defer_lookup else lookup,
            instructions="" if defer_lookup else SOURCE_FAILURE_INSTRUCTIONS,
            now=now,
        )
        check_owner()
        if turn.fixed_prompt_id:
            answer = fixed_prompt_text(turn.fixed_prompt_id, KB_FIXED_NOTICES[turn.fixed_prompt_id])
            turn = replace(turn, answer=answer)
    if turn.answer and record_direct:
        await record_local_answer(
            owner.agent, session_id, turn_id, owner.turn_created_ms, question, turn.answer
        )
        check_owner()
    owner.fallback_question = (
        FallbackQuestion(turn_id, question, now.date(), document_excerpt, turn.kb_ms is not None)
        if not (turn.answer or defer_lookup)
        else None
    )
    return replace(turn, verdict_ms=verdict_ms, route_ms=route_ms)


async def record_local_answer(agent, session_id, turn_id, created_ms, question, answer):
    """Keep history best effort once the local answer is ready for delivery."""
    try:
        async with asyncio.timeout(FALLBACK_HISTORY_SECONDS):
            await agent.record_answer(session_id, turn_id, created_ms, question, answer)
    except (AgentUpstreamError, TimeoutError):
        logger.warning("agent.direct_history_unavailable")


@dataclass(frozen=True)
class FallbackQuestion:
    """Original question and evidence already retrieved for this turn."""

    turn_id: str
    question: str
    date: date
    document_excerpt: str
    document_searched: bool


async def _fallback_answer(
    state: State, request: FallbackQuestion, *, deadline: float = 0, timed_out: bool = False
) -> str:
    route = route_question(request.question, state)
    if route.get("status") == "ok":
        return route.get("answer", "")
    plan = route.get("plan") or {}
    if plan.get("unresolved_well") or route.get("reason") == "uncertain_well_boundary":
        return ""
    # Leave the existing write budget for publishing the recovered answer.
    remaining = max(0, deadline - time.monotonic() - WEBSOCKET_SEND_TIMEOUT) if deadline else None
    parts = []
    if facts := route.get("available_facts"):
        parts.extend(facts.splitlines())
    excerpt = request.document_excerpt
    useful_document = plan.get("document") or (
        plan.get("caliber") == "design" and "kb" in plan.get("sources", ())
    )
    if remaining is None or remaining > 0:
        try:
            async with asyncio.timeout(remaining):
                # This route covers one unambiguous fact and preserves the report's scope.
                if (well := plan.get("daily_depth_well")) and (
                    answer := await state.eisc_mcp.daily_depth_answer(well, request.date)
                ):
                    return answer
                if useful_document and not request.document_searched:
                    question = request.question
                    if plan.get("caliber") == "design" and not plan.get("explicit_well"):
                        question = f"{plan['well']}井。{question}" if plan.get("well") else ""
                    if question:
                        evidence = await state.turn_documents.evidence(question)
                        excerpt = evidence.excerpt
        except TimeoutError:
            pass
    if excerpt:
        parts.append(excerpt)
    if not parts:
        return ""
    reason = "本轮生成超时。" if timed_out else "问答服务暂不可用。"
    lead = "本轮取得的资料如下。" if excerpt else "当前能确认的是"
    return (
        reason + lead + "。".join(part.rstrip("。") for part in parts) + "。其余内容暂时无法核实。"
    )


async def prompt_prepared_answer(
    state: State,
    owner,
    turn_id: str,
    prompt: str,
    *,
    on_text: TextCallback,
    options: AgentPromptOptions | None = None,
) -> AgentReply:
    """Stream one owned reply, using validated local facts when generation fails."""
    session_id = owner.agent_session_id
    _check_turn(owner, turn_id, session_id)
    fallback = getattr(owner, "fallback_question", None)
    guard = AnswerGuard(contains_cjk(fallback.question)) if fallback else None
    output_started = False
    deadline = getattr(owner, "_first_answer_deadline", 0)
    # The outer deadline must still have time to publish a locally recovered reply.
    reserve = WEBSOCKET_SEND_TIMEOUT
    timed = (
        fallback
        and deadline
        and getattr(getattr(state, "settings", None), "turn_first_answer_timeout", 0) > reserve
    )
    timer = asyncio.timeout_at(deadline - reserve if timed else None)

    async def deliver(text: str) -> None:
        nonlocal output_started
        visible = guard.feed(text) if guard is not None else (text,)
        output_started |= any(chunk.strip() for chunk in visible)
        if output_started and timer.when() is not None:
            timer.reschedule(None)
        await on_text(text)

    key = (options.provider_id, options.model_id) if options else (None, None)
    if not hasattr(state, "model_recovery"):
        state.model_recovery = {}
    recovery = state.model_recovery
    retry_at = recovery.get(key)
    cooling_down = retry_at is not None and retry_at > time.monotonic()
    probing = retry_at is not None and not cooling_down
    if probing:
        recovery[key] = float("inf")
    try:
        if cooling_down:
            raise AgentUpstreamError(503, "Agent generation cooling down")
        if timed and deadline - reserve <= time.monotonic():
            raise TimeoutError("First-answer budget exhausted")
        async with timer:
            if options is None:
                reply = await owner.agent.prompt_text(session_id, prompt, on_text=deliver)
            else:
                reply = await owner.agent.prompt_text(
                    session_id, prompt, on_text=deliver, options=options
                )
    except (AgentUpstreamError, TimeoutError) as exc:
        if isinstance(exc, AgentUpstreamError) and exc.status_code not in {502, 503, 504}:
            raise
        _check_turn(owner, turn_id, session_id)
        if guard is not None:
            output_started |= any(chunk.strip() for chunk in guard.flush())
        if (
            not cooling_down
            and not output_started
            and not (timed and deadline - reserve <= time.monotonic())
        ):
            recovery[key] = time.monotonic() + MODEL_RECOVERY_SECONDS
        if output_started or not fallback or fallback.turn_id != turn_id:
            raise
        deadlines = (
            getattr(owner, "_first_answer_deadline", 0),
            getattr(owner, "_turn_progress_deadline", 0),
        )
        deadline = min((value for value in deadlines if value > 0), default=0)
        fallback = owner.fallback_question or fallback
        with retrieval_scope(getattr(owner, "turn_retrievals", None)):
            answer = await _fallback_answer(
                state, fallback, deadline=deadline, timed_out=isinstance(exc, TimeoutError)
            )
        _check_turn(owner, turn_id, session_id)
        if not answer:
            raise
        question = fallback.question
        message_id = exc.message_id if isinstance(exc, AgentUpstreamError) else None
        await on_text(answer)
        try:
            async with asyncio.timeout(FALLBACK_HISTORY_SECONDS):
                record_options = {"message_id": message_id} if message_id is not None else {}
                await owner.agent.record_answer(
                    session_id, turn_id, owner.turn_created_ms, question, answer, **record_options
                )
        except (AgentUpstreamError, TimeoutError):
            logger.warning("agent.fallback_history_unavailable")
        return AgentReply(session_id, (answer,))
    finally:
        if probing and recovery.get(key) == float("inf"):
            recovery.pop(key, None)
    return reply


def _turn_schema(schema: dict) -> dict:
    # Deferred tools validate the arguments again after the native plugin adds the identity.
    identity = {
        key: {"type": "string", "description": "由运行时填写。"}
        for key in ("_turn_id", "_session_id")
    }
    return {**schema, "properties": {**schema.get("properties", {}), **identity}}


def _retrieval_owner(arguments: dict, state: State):
    if "_turn_id" not in arguments and "_session_id" not in arguments:
        return None
    turn_id = arguments.pop("_turn_id", None)
    session_id = arguments.pop("_session_id", None)
    if not isinstance(turn_id, str) or not isinstance(session_id, str):
        raise ValueError("Missing retrieval turn identity")
    owners = [
        c
        for c in state.realtime_sessions
        if c.current_turn_id == turn_id
        and c.agent_session_id == session_id
        and getattr(getattr(c, "turn_retrievals", None), "turn_id", None) == turn_id
    ]
    if len(owners) != 1:
        raise ValueError("Retrieval turn expired")
    _check_turn(owners[0], turn_id, session_id)
    return owners[0]


@router.post("/mcp/{name}/{revision}")
async def agent_eisc_tool(name: str, revision: str, request: Request):
    """Dispatch agent EISC calls through the same well registry as backend queries."""
    _authorized(request)
    service = request.app.state.eisc_mcp
    for _, server, url in service.config.endpoints():
        if server == name and url and revision == service.config.endpoint_revision(url):
            break
    else:
        raise HTTPException(404, "Unknown EISC endpoint")
    try:
        body = await request.json()
    except ValueError:
        return _rpc_error(None, -32700, "Invalid JSON")
    owner = None
    if isinstance(body, dict) and body.get("method") == "tools/call":
        params = body.get("params")
        args = params.get("arguments") if isinstance(params, dict) else None
        if isinstance(args, dict):
            try:
                owner = _retrieval_owner(args, request.app.state)
            except ValueError as exc:
                return _rpc_error(body.get("id"), -32602, str(exc))
    scope = owner.turn_retrievals if owner else None
    session_id = owner.agent_session_id if owner else None
    with retrieval_scope(scope):
        result = await service.agent_request(url, name, body)
    if owner:
        _check_turn(owner, scope.turn_id, session_id)
    if result and body.get("method") == "tools/list":
        for tool in result.get("result", {}).get("tools", []):
            if isinstance(tool, dict) and isinstance(tool.get("inputSchema"), dict):
                tool["inputSchema"] = _turn_schema(tool["inputSchema"])
    return Response(status_code=202) if result is None else result


@router.post("/mcp")
async def agent_mcp_tool(request: Request):
    """Expose backend agent tools through the MCP JSON-RPC surface."""
    _authorized(request)
    try:
        body = await request.json()
    except ValueError:
        return _rpc_error(None, -32700, "Invalid JSON")
    if not isinstance(body, dict):
        return _rpc_error(None, -32600, "Invalid request")
    request_id = body.get("id")
    method = body.get("method")
    params = body.get("params")
    if not isinstance(method, str):
        return _rpc_error(request_id, -32600, "Invalid request")
    if method == "notifications/initialized":
        return Response(status_code=202)
    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}
    if method == "initialize":
        requested = params.get("protocolVersion") if isinstance(params, dict) else None
        version = requested if isinstance(requested, str) else "2025-06-18"
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "backend", "version": "1.0"},
            },
        }
    if method == "tools/list":
        settings = request.app.state.settings
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "tools": mqtt_tools(
                    max_bytes=settings.mqtt_query_max_bytes,
                    max_items=settings.mqtt_query_max_items,
                )
                + [
                    {
                        "name": "search_documents",
                        "description": (
                            "检索制度、规范和设计文件。先使用本轮已有的适用条款。"
                            "补查时只提交缺失的条款或资料，并保留适用范围和完整井名（如有）。"
                            "同一条款检索过后，只在获得新的文件名、条号或适用条件时再次检索。"
                            "检索不可用时结束知识库查询。"
                        ),
                        "inputSchema": _turn_schema(RetrieveRequest.model_json_schema()),
                    }
                ]
            },
        }
    if method == "tools/call":
        if not isinstance(params, dict) or params.get("name") not in {
            "mqtt_current",
            "mqtt_topic",
            "mqtt_risk",
            "mqtt_model",
            "mqtt_expert_commands",
            "mqtt_recommendation",
            "search_documents",
        }:
            return _rpc_error(request_id, -32602, "Unknown tool")
        arguments = params.get("arguments", {})
        if not isinstance(arguments, dict):
            return _rpc_error(request_id, -32602, "Tool arguments must be an object")
        if params["name"] == "search_documents":
            try:
                owner = _retrieval_owner(arguments, request.app.state)
            except ValueError as exc:
                return _rpc_error(request_id, -32602, str(exc))
            try:
                query = RetrieveRequest.model_validate(arguments)
            except ValidationError:
                return _rpc_error(request_id, -32602, "Invalid document query")
            scope = owner.turn_retrievals if owner else None
            session_id = owner.agent_session_id if owner else None
            with retrieval_scope(scope):
                evidence = await retrieve_documents(query, request.app.state)
            if owner:
                _check_turn(owner, scope.turn_id, session_id)
                fallback = owner.fallback_question
                if fallback and fallback.question.strip() == query.question.strip():
                    owner.fallback_question = replace(
                        fallback,
                        document_searched=True,
                        document_excerpt=render_document_excerpt(fallback.question, evidence),
                    )
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(evidence, ensure_ascii=False)}],
                    "isError": bool(evidence.get("degraded")),
                },
            }
        tool = params["name"]
        if tool in {"mqtt_recommendation", "mqtt_model", "mqtt_expert_commands"}:
            today_only = arguments.get("today_only", False)
            if tool == "mqtt_expert_commands":
                if not isinstance(today_only, bool) or set(arguments) - {"today_only"}:
                    return _rpc_error(request_id, -32602, "today_only must be a boolean")
            elif arguments:
                return _rpc_error(request_id, -32602, f"{tool} takes no arguments")
            state = request.app.state
            mqtt = state.mqtt
            topic_well, topic_rig = mqtt_topic_scope(state)
            connected = mqtt.connected.is_set()
            if topic_well is None and connected:
                return _mqtt_result(request_id, ambiguous_well())
            _topic, _entry, realtime = realtime_snapshot(mqtt.state_cache, topic_rig)
            well = str(realtime.get("井号") or "").strip()
            if tool == "mqtt_recommendation":
                payload = query_recommendation(
                    mqtt.state_cache,
                    topic_well=topic_well or "",
                    well=well,
                    broker_connected=connected,
                )
            elif tool == "mqtt_model":
                payload = query_models(
                    mqtt.state_cache,
                    topic_well=topic_well or "",
                    well=well,
                    broker_connected=connected,
                    max_bytes=state.settings.mqtt_query_max_bytes,
                )
            else:
                payload = query_expert_commands(
                    mqtt.state_cache,
                    topic_well=topic_well,
                    today_only=today_only,
                    well=well,
                    broker_connected=connected,
                )
            return _mqtt_result(request_id, payload)
        if params["name"] == "mqtt_risk":
            range_m = arguments.get("range_m")
            current_formation = arguments.get("current_formation", False)
            if not isinstance(current_formation, bool):
                return _rpc_error(request_id, -32602, "current_formation must be a boolean")
            if current_formation and range_m is not None:
                return _rpc_error(request_id, -32602, "current_formation and range_m are exclusive")
            if not valid_risk_range(range_m):
                return _rpc_error(request_id, -32602, "range_m is outside the supported range")
            settings = request.app.state.settings
            mqtt = request.app.state.mqtt
            topic_well, topic_rig = mqtt_topic_scope(request.app.state)
            if topic_well is None and mqtt.connected.is_set():
                return _mqtt_result(request_id, ambiguous_well())
            if current_formation:
                payload = query_formation_risks(
                    mqtt.state_cache,
                    mqtt.alarm_risks,
                    topic_well=topic_well or "",
                    broker_connected=mqtt.connected.is_set(),
                    max_bytes=settings.mqtt_query_max_bytes,
                    max_items=settings.mqtt_query_max_items,
                )
            else:
                payload = query_alarms(
                    mqtt.alarm_risks,
                    mqtt.state_cache,
                    range_m=float(range_m) if range_m is not None else None,
                    topic_rig=topic_rig,
                    broker_connected=mqtt.connected.is_set(),
                    max_bytes=settings.mqtt_query_max_bytes,
                    max_items=settings.mqtt_query_max_items,
                    topic_well=topic_well or "",
                )
            return _mqtt_result(request_id, payload)
        if params["name"] == "mqtt_topic":
            topics = arguments.get("topics")
            if (
                not isinstance(topics, list)
                or not topics
                or any(not isinstance(topic, str) or not topic.strip() for topic in topics)
            ):
                return _rpc_error(request_id, -32602, "topics must be a non-empty topic list")
            settings = request.app.state.settings
            payload = query_topics(
                request.app.state.mqtt.state_cache,
                topics=topics,
                collection_filters=tuple(request.app.state.mqtt.collection_filters),
                broker_connected=request.app.state.mqtt.connected.is_set(),
                max_bytes=settings.mqtt_query_max_bytes,
                max_items=settings.mqtt_query_max_items,
            )
            return _mqtt_result(request_id, payload)
        question = arguments.get("question")
        if not isinstance(question, str) or not question.strip():
            return _rpc_error(request_id, -32602, "question is required")
        well, rig = mqtt_topic_scope(request.app.state)
        payload = query_latest(
            request.app.state.mqtt.state_cache,
            question=question,
            topic_rig=rig,
            broker_connected=request.app.state.mqtt.connected.is_set(),
        )
        if payload["status"] == "ok" and not payload.get("missing"):
            complete = mqtt_route(
                request.app.state.mqtt.state_cache,
                question=question,
                topic_rig=rig,
                topic_well=well,
                broker_connected=request.app.state.mqtt.connected.is_set(),
                collector=request.app.state.mqtt.alarm_risks,
            )
            if complete.get("tool") == "mqtt_current" and complete.get("status") == "ok":
                payload["answer"] = complete["answer"]
        return _mqtt_result(request_id, payload)
    if request_id is None:
        return Response(status_code=202)
    return _rpc_error(request_id, -32601, "Method not found")

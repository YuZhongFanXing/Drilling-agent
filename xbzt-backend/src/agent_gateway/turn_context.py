"""Business context and completed record answers shared by both Agent transports."""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

OPEN_INSTRUCTIONS = "[Voice Agent Instructions]"
CLOSE_INSTRUCTIONS = "[/Voice Agent Instructions]"
USER_REQUEST = "用户请求："
OPEN_TAG = "[知识库资料]"
CLOSE_TAG = "[/知识库资料]"
FAILURE_NOTICE = "本轮知识库检索不可用。"
EMPTY_NOTICE = "本题已检索，未取得可用条款。"
PARTIAL_NOTICE = "部分知识库查询未完成。请仅依据实际取得的适用条款回答。"
# Generated from the Snow Wolf fixed prompt catalog by sync_turn_context.py.
DEFAULT_PROMPT_TEXTS = {
    "wake": "我在！",
    "chitchat": "我不能回答与现场工作无关的问题",
    "farewell": "好的，有需要随时叫我",
    "timeout": "本轮处理超时，请稍后重试。",
    "failure": "本轮处理失败，请稍后重试。",
    "model_unavailable": "问答服务暂时不可用，请稍后重试。",
    "empty": "没有获取到有效回答，请稍后重试。",
    "kb_no_evidence": "本轮未检索到能确认该要求的条款。",
    "kb_unavailable": "本轮知识库检索暂不可用。",
}
# End of generated fixed prompts.
KB_FIXED_NOTICES = {key: DEFAULT_PROMPT_TEXTS[key] for key in ("kb_no_evidence", "kb_unavailable")}
DEFAULT_AGENT_REQUEST_SECONDS = 180.0
DEFAULT_AGENT_FIRST_TEXT_SECONDS = 40.0
DEFAULT_AGENT_OUTPUT_IDLE_SECONDS = 60.0
MAX_LOOKUP_QUESTION_CHARS = 2000
DEFAULT_TIMEOUT_SECONDS = 8.0
DEFAULT_MAX_CHARS = 2000


ANSWER_NOTICES = {
    key: DEFAULT_PROMPT_TEXTS[key] for key in ("empty", "timeout", "failure", "model_unavailable")
}


def prompt_catalog(env: Mapping[str, str], default_path: Path | None = None) -> dict[str, str]:
    """Merge installed and configured prompt texts over the generated emergency catalog."""
    texts = DEFAULT_PROMPT_TEXTS.copy()
    voice_root = env.get("VOICE_ROOT", "").strip()
    if default_path is None and voice_root:
        default_path = Path(voice_root) / "deployments/snowwolf/data/runtime/fixed_prompts.json"
    configured = env.get("FIXED_PROMPTS_FILE", "").strip()
    paths = (default_path, Path(configured).expanduser() if configured else None)
    for path in dict.fromkeys(paths):
        if path is None or not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("fixed_prompts.catalog_unreadable")
            continue
        if isinstance(data, dict):
            for key in texts:
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    texts[key] = value.strip()
    return texts


def native_abort_acknowledged(result: object) -> bool:
    """Check the resident agent acknowledgement for a cancelled generation epoch."""
    return (
        isinstance(result, dict)
        and result.get("ok") is True
        and type(result.get("epoch")) is int
        and result["epoch"] >= 0
    )


def fallback_prompt(reason: str, has_output: bool) -> str | None:
    """Keep partial output and use a fixed reply when the turn produced no answer."""
    return None if has_output else reason


_CJK = re.compile(r"[\u3400-\u9fff]")
_PLANNING = re.compile(
    r"^\s*(?:the user|the question|this question|i need|i should|i will|i'll|"
    r"let me|we need|we should|first,|now,|next,)\b",
    re.IGNORECASE,
)


def contains_cjk(text: str) -> bool:
    """Whether text belongs to a Chinese interaction."""
    return _CJK.search(text) is not None


class AnswerGuard:
    """Filter leading planning text while preserving measurements and identifiers.

    Some models emit a sentence such as ``The user is asking ... I need to
    query ...`` as regular answer text before calling a tool. The guard holds
    the beginning of a turn until it sees Chinese text, discards a detected
    planning prefix, and releases measurements or identifiers at completion.
    """

    # A run of English longer than this is not a Chinese answer. Drop it and
    # keep discarding until Chinese appears or the turn ends.
    MAX_PENDING_CHARS = 240

    def __init__(self, enabled: bool):
        """Initialize the guard.

        Args:
            enabled: Whether the turn is expected to answer in Chinese.
        """
        self._enabled = enabled
        self._pending = ""
        self._dropping = False
        self._decided = not enabled

    def feed(self, chunk: str) -> list[str]:
        """Process one streamed chunk and return the visible text."""
        if self._decided or not chunk:
            return [chunk] if chunk else []
        self._pending += chunk
        if _CJK.search(self._pending):
            start = _CJK.search(self._pending).start()
            if self._dropping or _PLANNING.match(self._pending):
                visible = self._pending[start:]
            else:
                visible = self._pending
            self._pending = ""
            self._decided = True
            return [visible] if visible else []
        if self._dropping:
            self._pending = ""
            return []
        if _PLANNING.match(self._pending):
            self._dropping = True
            self._pending = ""
            return []
        if len(self._pending) >= self.MAX_PENDING_CHARS:
            self._pending = ""
            self._dropping = True
            return []
        return []

    def flush(self) -> list[str]:
        """Release a standalone measurement or short identifier at completion."""
        pending = self._pending
        value = pending.strip()
        # Numeric measurements, dates and short uppercase identifiers may have no CJK.
        visible = not self._dropping and (
            bool(re.fullmatch(r"[-+]?\d[\d.,:/%°µμΩ℃a-zA-Z+×^()²³⁻\s-]*", value))
            or bool(re.fullmatch(r"[A-Z][A-Z0-9_.-]*(?:\s+[-+]?\d+(?:\.\d+)?%?)?", value))
        )
        self._pending = ""
        self._decided = True
        return [pending] if visible else []


def turn_prompt(
    question: str,
    *,
    context: str = "",
    turn_id: str | None = None,
    daily_well: str | None = None,
    instructions: str = "",
    now: datetime | None = None,
) -> str:
    """Keep turn evidence inside the private block and preserve the original question."""
    stamp = (now or datetime.now().astimezone()).strftime("%Y-%m-%d %H:%M %Z")
    clock = f"[当前时间] {stamp}"
    if daily_well:
        clock += " " + json.dumps({"daily_depth_well": daily_well}, ensure_ascii=False)
        args = json.dumps({"well_name": daily_well, "query_date": stamp[:10]}, ensure_ascii=False)
    if turn_id:
        clock += f"\n[检索轮次] {turn_id}"
    if daily_well:
        clock += f"\n本轮查询当日日报井深。调用 get_drill_ops_days_rept_data，参数为 {args}，读取 mdCurrent。"
    hidden = "\n".join(filter(None, (clock, context, instructions)))
    hidden = hidden.replace(CLOSE_INSTRUCTIONS, "［/Voice Agent Instructions］")
    return f"{OPEN_INSTRUCTIONS}\n{hidden}\n{CLOSE_INSTRUCTIONS}\n\n{USER_REQUEST}{question}"


def public_text(role: str, value: str) -> str:
    """Read the user's own text from both current and older stored prompts."""
    if role != "user" or not value.startswith(OPEN_INSTRUCTIONS):
        return value
    _, separator, remainder = value.partition(CLOSE_INSTRUCTIONS)
    return remainder.strip().removeprefix(USER_REQUEST).strip() if separator else value


DIRECT_RECORD = "answered_turn"


def direct_pair(message: dict) -> tuple[str, str] | None:
    """Read an atomic fast answer from its synthetic history part."""
    info = message.get("info")
    if not isinstance(info, dict) or info.get("role") != "user":
        return None
    for part in message.get("parts", []):
        if (
            not isinstance(part, dict)
            or part.get("type") != "text"
            or part.get("synthetic") is not True
        ):
            continue
        try:
            item = json.loads(part.get("text", ""))
        except (TypeError, ValueError):
            continue
        if not isinstance(item, dict) or item.get("type") != DIRECT_RECORD:
            continue
        q, a = item.get("question"), item.get("answer")
        if isinstance(q, str) and isinstance(a, str) and q and a:
            return q, a
    return None


def document_block(notice: str) -> str:
    """Delimit retrieved evidence or a retrieval notice inside the private prompt."""
    return f"{OPEN_TAG}\n{notice}\n{CLOSE_TAG}"


def lookup_budget(plan: dict) -> float | None:
    """Return the positive document deadline requested by the source plan."""
    value = plan.get("kb_timeout_seconds")
    if type(value) in (int, float) and math.isfinite(value) and value > 0:
        return value
    return None


@dataclass(frozen=True)
class PreparedTurn:
    """Agent input and the time spent retrieving its supporting documents."""

    prompt: str
    kb_ms: int | None
    kb_chars: int
    answer: str = ""
    verdict_ms: int | None = None
    route_ms: int | None = None
    fixed_prompt_id: str = ""


@dataclass(frozen=True)
class DocumentEvidence:
    """Private evidence and an optional notice for a document-only turn."""

    text: str
    fixed_prompt_id: str = ""
    excerpt: str = ""


async def prepare_turn(
    question: str,
    *,
    context: str = "",
    turn_id: str | None = None,
    daily_well: str | None = None,
    document_timeout: float | None = None,
    has_search_tool: bool = True,
    lookup: Callable[[str, float | None], Awaitable[str | DocumentEvidence]] | None = None,
    instructions: str = "",
    now: datetime | None = None,
) -> PreparedTurn:
    """Choose the evidence and construct the Agent input for either transport."""
    now = now or datetime.now().astimezone()
    docs = ""
    kb_ms = None
    if lookup is not None and (document_timeout is not None or not has_search_tool):
        started = time.monotonic()
        evidence = await lookup(question, document_timeout)
        kb_ms = round((time.monotonic() - started) * 1000)
        if isinstance(evidence, DocumentEvidence):
            docs = evidence.text
            if (
                evidence.fixed_prompt_id
                and document_timeout is not None
                and not (context or daily_well)
            ):
                return PreparedTurn("", kb_ms, len(docs), fixed_prompt_id=evidence.fixed_prompt_id)
        else:
            docs = evidence
    prompt = turn_prompt(
        question,
        context="\n".join(filter(None, (context, docs))),
        turn_id=turn_id,
        daily_well=daily_well,
        instructions=instructions,
        now=now,
    )
    return PreparedTurn(prompt, kb_ms, len(docs))


class DocumentContext:
    """Render private evidence from a bounded document lookup."""

    def __init__(
        self,
        retrieve: Callable[[str, float], Awaitable[dict]],
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_chars: int = DEFAULT_MAX_CHARS,
        render_excerpt: Callable[[str, dict], str] | None = None,
    ) -> None:
        """Use the supplied retrieval transport and context budgets."""
        self._retrieve = retrieve
        self._timeout = timeout
        self._max_chars = max_chars
        self._render_excerpt = render_excerpt

    @staticmethod
    def options(environ: Mapping[str, str]) -> dict:
        """Read the deployment budgets for prefetched context."""
        settings = {}
        for name, key, default, minimum in (
            ("timeout", "KB_RETRIEVE_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS, 0.05),
            ("max_chars", "KB_CONTEXT_MAX_CHARS", DEFAULT_MAX_CHARS, 0),
        ):
            try:
                value = type(default)(environ.get(key, default))
            except (TypeError, ValueError):
                value = default
            settings[name] = max(minimum, value)
        return settings

    async def context(self, question: str, document_timeout: float | None = None) -> str:
        """Return private evidence for consumers that only render text."""
        return (await self.evidence(question, document_timeout)).text

    async def evidence(
        self, question: str, document_timeout: float | None = None
    ) -> DocumentEvidence:
        """Retrieve a bounded evidence block while keeping a failed service off the critical path."""
        text = question.strip()
        if not text or len(text) > MAX_LOOKUP_QUESTION_CHARS:
            return DocumentEvidence("")
        try:
            # The connector owns the deadline so it can return evidence from completed datasets.
            payload = await self._retrieve(text, document_timeout or self._timeout)
        except TimeoutError:
            logger.warning("kb.context_deadline")
            return DocumentEvidence(document_block(FAILURE_NOTICE), "kb_unavailable")
        except Exception as exc:  # noqa: BLE001 - retrieval transport failures must leave the turn usable
            logger.warning("kb.context_unavailable error_type=%s", type(exc).__name__)
            return DocumentEvidence(document_block(FAILURE_NOTICE), "kb_unavailable")
        if (
            not isinstance(payload, dict)
            or payload.get("degraded")
            or not isinstance(payload.get("chunks"), list)
        ):
            return DocumentEvidence(document_block(FAILURE_NOTICE), "kb_unavailable")
        partial = payload.get("status") == "partial" or bool(payload.get("dataset_errors"))
        if partial and not payload["chunks"]:
            return DocumentEvidence(document_block(FAILURE_NOTICE), "kb_unavailable")
        notice = PARTIAL_NOTICE if partial else payload.get("notice")
        lines = [notice.strip()] if isinstance(notice, str) and notice.strip() else []
        remaining = self._max_chars - sum(len(line) + 2 for line in lines)
        for chunk in payload["chunks"]:
            if remaining <= 0:
                break
            if isinstance(chunk, dict) and isinstance(chunk.get("content"), str):
                content = chunk["content"].strip()
                if content:
                    source = chunk.get("document_name")
                    label = (
                        f"- 《{source.strip()[:128]}》\n"
                        if isinstance(source, str) and source.strip()
                        else "- "
                    )
                    if len(label) + len(content) <= remaining:
                        lines.append(label + content)
                        remaining -= len(label) + len(content) + 1
        if lines:
            excerpt = self._render_excerpt(text, payload) if self._render_excerpt else ""
            return DocumentEvidence(document_block("\n".join(lines)), excerpt=excerpt)
        if document_timeout is None:
            return DocumentEvidence("")
        fixed = (
            "kb_no_evidence" if payload.get("status") == "empty" and not payload["chunks"] else ""
        )
        return DocumentEvidence(document_block(EMPTY_NOTICE), fixed)


def model_step_timing(info: dict, parts: list) -> dict:
    """Read local step, content and tool timestamps without retaining message content."""
    clock = info.get("time") or {}
    start = clock.get("created")
    if type(start) is not int:
        return {}
    result = {"started_at_ms": start}
    end = clock.get("completed")
    if type(end) is int and end >= start:
        result["total_ms"] = end - start
    for part in parts:
        kind = part.get("type")
        if (
            kind not in ("tool", "reasoning", "text")
            or part.get("synthetic")
            or part.get("ignored")
        ):
            continue
        state = part.get("state") if kind == "tool" else part
        times = (state or {}).get("time") or {}
        at = times.get("start")
        if type(at) is not int or at < start:
            continue
        elapsed = at - start
        result["first_activity_ms"] = min(result.get("first_activity_ms", elapsed), elapsed)
        if kind == "text":
            result["first_text_ms"] = min(result.get("first_text_ms", elapsed), elapsed)
        elif kind == "tool":
            done = times.get("end")
            if type(done) is int and done >= at:
                result.setdefault("tool_durations_ms", []).append(done - at)
    return result


SCOPE_REFUSAL_PREFIX = "scope-refusal:"
_SCOPE_REFUSAL = re.compile(r"scope-refusal:(prt_[^:]+):(prt_[^:]+)")


def skipped_record_part(message: dict) -> str | None:
    """Identify only the continuation skipped for a persisted answer."""
    info = message.get("info", {})
    error = info.get("error")
    if (
        message.get("parts")
        or info.get("role") != "assistant"
        or info.get("agentID", "main") != "main"
        or info.get("finish") != "cancelled"
        or not info.get("parentID")
        or not isinstance(error, dict)
        or error.get("name") != "MessageAbortedError"
    ):
        return None
    reason = (error.get("data") or {}).get("message")
    if isinstance(reason, str):
        if reason.startswith("record-reply:prt_"):
            return reason.removeprefix("record-reply:")
        if _SCOPE_REFUSAL.fullmatch(reason):
            return reason
    return None


def record_answer_part(message: dict, parent: str, record: str) -> dict | None:
    """Verify the visible answer belongs to this turn's completed tool lookup."""
    info = message.get("info", {})
    if (
        not parent
        or info.get("parentID") != parent
        or info.get("role") != "assistant"
        or info.get("agentID", "main") != "main"
        or info.get("error")
    ):
        return None
    refusal = _SCOPE_REFUSAL.fullmatch(record)
    if refusal:
        tool_id, part_id = refusal.groups()
    else:
        part_id = record
        tool_id = part_id.removesuffix("_reply")
        if tool_id == part_id:
            return None

    parts = message.get("parts", [])
    tool = next((p for p in parts if p.get("type") == "tool" and p.get("id") == tool_id), None)
    state = (tool.get("state") or {}) if tool else {}
    if state.get("status") != "completed":
        return None
    answer = next(
        (
            p
            for p in parts
            if p.get("type") == "text"
            and p.get("id") == part_id
            and isinstance(p.get("text"), str)
            and p["text"]
            and not p.get("ignored")
            and not p.get("synthetic")
        ),
        None,
    )
    if refusal and (
        not tool
        or tool.get("tool") != "decline_out_of_scope"
        or not answer
        or not answer["text"].strip()
        or answer["text"].strip() != state.get("output")
    ):
        return None
    return answer

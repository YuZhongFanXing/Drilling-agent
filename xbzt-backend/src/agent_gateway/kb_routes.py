"""Provide a shared knowledge-base retrieval result for turns and agent tools."""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from contextvars import ContextVar
from dataclasses import replace

from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import State

from agent_gateway.kb_query import (
    MAX_CHUNK_CHARS,
    MAX_CONTEXT_CHARS,
    KbChunk,
    KbError,
    retrieval_terms,
)
from agent_gateway.source_router import (
    QUERY_INTENT_MARKERS,
    QUESTION_WORDS,
    SPEC_WORDS,
    evidence_wells,
    normalize_well,
    well_mention,
)
from agent_gateway.turn_context import MAX_LOOKUP_QUESTION_CHARS
from agent_gateway.turn_retrievals import active_retrievals, read_once
from voice_gateway.logging_config import log_event

logger = logging.getLogger("app")

_DOCUMENT_TITLE = re.compile(r"《([^《》]+)》")
_ARTICLE = re.compile(r"第\s*([〇零一二三四五六七八九十百千万两\d]+)\s*条")
_ARTICLE_HEADING = re.compile(r"(?:^|[\n。！？；])\s*[#* ]*" + _ARTICLE.pattern)
_QUERY_WORDS = sorted(
    {word for word in (*QUESTION_WORDS, *QUERY_INTENT_MARKERS, *SPEC_WORDS) if len(word) > 1},
    key=lambda word: (-len(word), word),
)


interactive_retrieval: ContextVar[bool] = ContextVar("interactive_retrieval", default=False)


class RetrieveRequest(BaseModel):
    """One user question, already transcribed by the voice runtime."""

    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=MAX_LOOKUP_QUESTION_CHARS)
    top_k: int | None = Field(default=None, ge=1, le=50)


def _well_chunks(chunks: list[KbChunk], well: str) -> tuple[list[KbChunk], str]:
    """Keep only chunks that belong to the well the question names."""
    if not well:
        return chunks, ""
    target = {normalize_well(well)}
    matched = []
    for chunk in chunks:
        title = evidence_wells(chunk.document_name, well)
        body = evidence_wells(chunk.content, well)
        if title == target and body <= target:
            matched.append(chunk)
            continue
        # Without single-well document ownership, keep only explicit single-well records.
        records = [
            record.strip()
            for record in re.split(r"(?<=[。！？])|[\r\n]+", chunk.content)
            if evidence_wells(record, well) == target
        ]
        if records:
            matched.append(replace(chunk, content="\n".join(records)))
    if matched:
        return matched, ""
    return [], f"未检索到{well}井的资料"


def _passage(content: str, terms: tuple[str, ...]) -> str:
    if len(content) <= MAX_CHUNK_CHARS:
        return content
    lower = content.lower()
    # Prefer a specific match in the source, with room for its heading and text.
    offset = next((lower.find(term) for term in terms if term in lower), 0)
    start = max(0, offset - MAX_CHUNK_CHARS // 4)
    line = content.rfind("\n", start, offset)
    if line >= 0:
        start = line + 1
    return content[start : start + MAX_CHUNK_CHARS].strip()


def _chunk_payload(chunk: KbChunk, content: str) -> dict[str, object]:
    return {
        "content": content,
        "score": round(chunk.score, 6),
        "dataset_id": chunk.dataset_id,
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "document_name": chunk.document_name,
    }


def render_document_excerpt(question: str, payload: dict) -> str:
    """Quote one relevant, source-named passage from a completed retrieval."""
    if payload.get("degraded") or payload.get("status") not in {"matched", "partial"}:
        return ""
    normalized = unicodedata.normalize("NFKC", question).casefold()
    titles = set(_DOCUMENT_TITLE.findall(normalized))
    articles = set(_ARTICLE.findall(normalized))
    subject = _ARTICLE.sub(" ", _DOCUMENT_TITLE.sub(" ", normalized))
    mention = well_mention(question)
    if mention.name:
        subject = subject.replace(unicodedata.normalize("NFKC", mention.name).casefold(), " ")
    for word in _QUERY_WORDS:
        subject = subject.replace(word, " ")
    # Short matches commonly occur in unrelated clauses (such as “井控”).
    terms = tuple(term for term in retrieval_terms(subject) if len(term) >= 3)
    for chunk in payload.get("chunks", []):
        source, content = chunk.get("document_name"), chunk.get("content")
        if not source or not content:
            continue
        name = unicodedata.normalize("NFKC", source).casefold()
        if not all(title in name for title in titles):
            continue
        passage = unicodedata.normalize("NFKC", content).casefold()
        if articles and not articles.issubset(_ARTICLE_HEADING.findall(passage)):
            continue
        if not (any(term in passage for term in terms) or (titles and articles)):
            continue
        reply = f"《{source}》相关原文如下。\n“{content}”"
        if payload["status"] == "partial":
            reply += "\n部分知识库暂未返回结果。"
        return reply
    return ""


async def retrieve_documents(
    body: RetrieveRequest, state: State, *, timeout: float | None = None
) -> dict:
    """Retrieve and measure one authorized document lookup from voice or MCP."""
    if active_retrievals.get() is None:
        return await _logged_retrieval(body, state, timeout)
    client = state.kb_service.client
    key = (client, body.question.strip(), body.top_k or client.top_k)
    return await read_once(key, lambda: _logged_retrieval(body, state, timeout))



async def _logged_retrieval(body: RetrieveRequest, state: State, timeout: float | None) -> dict:
    started = time.monotonic()
    payload = await _retrieve(body, state, timeout)
    log_event(
        logger,
        logging.INFO,
        "kb.retrieve",
        duration_ms=round((time.monotonic() - started) * 1000, 2),
        chunks=len(payload.get("chunks") or []),
        status=payload["status"],
        candidates=payload.get("candidate_count"),
        degraded=bool(payload.get("degraded")),
        reason=payload.get("reason") or payload.get("notice") or None,
        failed_dataset_ids=list(payload.get("dataset_errors", {})),
    )
    return payload


async def _retrieve(body: RetrieveRequest, state: State, timeout: float | None) -> dict:
    """Build the retrieval payload before the duration is logged."""
    mention = well_mention(body.question)
    if mention.unresolved:
        return {
            "chunks": [],
            "degraded": False,
            "status": "clarify",
            "notice": "请先确认完整井名。",
        }
    if mention.uncertain_boundary:
        return {
            "chunks": [],
            "degraded": False,
            "status": "clarify",
            "notice": "请用完整的登记井名检索。",
        }
    async with state.kb_service.read_client() as client:
        if not client.configured:
            return {
                "chunks": [],
                "degraded": False,
                "status": "disabled",
                "notice": "本轮知识库未配置。",
            }
        if client.dataset_ids == ():
            return {
                "chunks": [],
                "degraded": False,
                "status": "disabled",
                "notice": "本轮未选择知识库。",
            }
        limit = client.top_k if body.top_k is None else body.top_k
        try:
            answer = await state.kb_service.retrieve_ranked(
                client,
                body.question,
                top_k=limit,
                timeout=timeout,
                interactive=interactive_retrieval.get(),
            )
        except KbError as exc:
            return {
                "chunks": [],
                "degraded": True,
                "status": "unavailable",
                "reason": exc.code or "retrieval_failed",
            }
    if not answer.dataset_results:
        return {
            "chunks": [],
            "degraded": False,
            "status": "disabled",
            "notice": "本轮没有可检索的知识库。",
        }
    errors = {
        dataset_id: result.error
        for dataset_id, result in answer.dataset_results.items()
        if result.error
    }
    if errors and len(errors) == len(answer.dataset_results):
        reason = (
            "timeout" if all(code == "timeout" for code in errors.values()) else "retrieval_failed"
        )
        return {
            "chunks": [],
            "degraded": True,
            "status": "unavailable",
            "reason": reason,
            "dataset_errors": errors,
        }
    chunks, notice = _well_chunks(answer.chunks, mention.name)
    terms = retrieval_terms(body.question)
    passages = []
    remaining = MAX_CONTEXT_CHARS
    for chunk in chunks:
        content = _passage(chunk.content, terms)
        if len(content) <= remaining:
            passages.append(_chunk_payload(chunk, content))
            remaining -= len(content)
            if len(passages) == limit:
                break
    status = "partial" if errors else ("matched" if passages else "empty")
    return {
        "chunks": passages,
        "degraded": False,
        "status": status,
        "candidate_count": len(chunks),
        "limited": len(passages) < len(chunks),
        "notice": notice,
        "dataset_errors": errors,
    }

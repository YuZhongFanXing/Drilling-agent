"""Deterministic data-source plan for one user question.

The voice fast path has to decide three things before it answers: which well
the question is about, which value version it asks for, and therefore which
source can answer it. All three are string rules so the plan is testable
without a model. The field catalog and the value formatting stay in
:mod:`agent_gateway.mqtt_query`; this module only classifies the question.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from agent_gateway.well_registry import (
    WellRegistry,
    numeric_well_code,
    spelling_key,
    well_subject_start,
    well_text,
)

DESIGN_WORDS = ("设计", "完钻", "计划", "预计")
SPEC_WORDS = ("规定", "规范", "标准", "制度", "原则", "要求", "细则")
# Qualifiers that turn a field name into a written value ("设计井深").
# “细则” only names a document kind, so it is not a field qualifier. Listed out
# rather than sliced from SPEC_WORDS so reordering that tuple cannot change it.
FIELD_QUALIFIERS = ("设计", "完钻", "计划", "预计", "规定", "规范", "标准", "制度", "原则", "要求")
RECOMMEND_WORD = "推荐"
SUGGEST_WORD = "建议"
# Spoken concepts the model_ROP recommendation covers. The payload label can be
# renamed; the words a question uses are the stable side of the mapping.
RECOMMENDATION_TERMS = ("钻压", "转速")

QUERY_INTENT_MARKERS = (
    "当前",
    "现在",
    "实时",
    "最新",
    "目前",
    "多少",
    "是多少",
    "报一下",
    "查一下",
    "查询",
    "推荐",
)
CURRENT_TIME_MARKERS = ("当前", "现在", "实时", "目前")
_DESIGN_DOCUMENT_SOURCE = re.compile(
    r"(?:^|[，。？！；,.;!?])请?(?:"
    r"以设计(?:文件|文档)为准|"
    r"(?:按照|根据|依据|按)设计(?:文件|文档)(?=[，,。？！；;.!?]|$|来?(?:回答|答复|查询)))"
)

QUESTION_WORDS = (
    "的",
    "了",
    "吗",
    "呢",
    "吧",
    "啊",
    "呀",
    "是",
    "在",
    "有",
    "和",
    "与",
    "及",
    "跟",
    "同",
    "或",
    "就",
    "都",
    "也",
    "还",
    "很",
    "太",
    "更",
    "最",
    "这",
    "那",
    "哪",
    "个",
    "些",
    "口",
    "多少",
    "什么",
    "怎么",
    "为什么",
    "如何",
    "几",
    "一下",
    "请",
    "帮",
    "我",
    "你",
    "他",
    "她",
    "它",
    "我们",
    "你们",
    "看看",
    "看",
    "查",
    "报",
    "问",
    "说",
    "讲",
    "念",
    "读",
    "要",
    "能",
    "可以",
    "行",
    "该",
    "先",
    "再",
    "然后",
    "以及",
    "等",
    "给",
    "把",
    "被",
    "对",
    "从",
    "到",
    "向",
    "上",
    "下",
    "里",
    "中",
    "内",
    "外",
    "时候",
    "现在",
    "当前",
    "目前",
    "实时",
    "最新",
    "今天",
    "明天",
    "昨天",
    "刚才",
    "最近",
    "大概",
    "大约",
    "左右",
    "还有",
    "另外",
    "并且",
    "但是",
    "如果",
    "因为",
    "所以",
    "接着",
    "同时",
    "已经",
    "正在",
    "将要",
    "会",
    "有没有",
    "怎么样",
)


def unknown_text(question: str, known: list[str], *, include_numbers: bool = False) -> str:
    """Return unrecognized words that can change the requested value."""
    text = question
    for term in known:
        if term:
            text = text.replace(term, " ")
    return "".join(ch for ch in text if ch.isalpha() or include_numbers and ch.isdecimal())


def uncovered_terms(question: str, well: str, *terms: str) -> str:
    """Find words a special MQTT reply cannot cover."""
    subjects = sorted({*terms, "本井", "该井", "这口井", well}, key=len, reverse=True)
    for subject in filter(None, subjects):
        question = question.replace(subject, " ")
    known = set(QUESTION_WORDS) | set(QUERY_INTENT_MARKERS)
    return unknown_text(question, sorted(known, key=len, reverse=True))


def recommendation_covered(
    question: str, well: str, attributes: tuple[str, ...], labels: set[str]
) -> bool:
    """Check that the recommendation source covers the requested subject and fields."""
    targets = labels | set(RECOMMENDATION_TERMS) | {"参数", "工参", "推荐值", "建议值"}
    return (
        set(attributes) <= labels
        and any(term in question for term in targets)
        and not uncovered_terms(
            question, well, *targets, RECOMMEND_WORD, SUGGEST_WORD, "井", "分别"
        )
    )


_BACKEND_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)


def voice_resource(relative: str) -> Path:
    """Locate a resource in the backend image or its source voice deployment."""
    path = _BACKEND_ROOT / "configs/voice" / Path(relative).name
    if path.is_file():
        return path
    voice_root = Path(os.environ.get("VOICE_ROOT") or _BACKEND_ROOT.parent / "pipecat")
    return voice_root / "deployments/snowwolf" / relative


@lru_cache(maxsize=1)
def well_registry() -> WellRegistry:
    return WellRegistry.load(
        voice_resource("data/runtime/well_names.txt"),
        record_catalog=voice_resource("agent-skills/eisc-query/references/field_definitions.json"),
        terms=voice_resource("data/runtime/terms.txt").read_text(encoding="utf-8").splitlines(),
    )


def query_well_name(name: str) -> str:
    """Return the confirmed name with its canonical punctuation and case."""
    well = well_registry().resolve(name)
    return well.name if well else name


@lru_cache(maxsize=1)
def load_known_wells() -> frozenset[str]:
    """Provide complete input spellings to the question span matcher."""
    registry = well_registry()
    return frozenset(
        _well_text(key).replace(" ", "")
        for name in (*registry.wells, *registry.aliases)
        for key in (name, spelling_key(name))
    )


def well_query_text(question: str) -> str:
    """Replace complete, reviewed well mentions in outbound query text."""
    text = _well_text(question)
    pieces = []
    cursor = 0
    for _, start, end in _registered_spans(text):
        if _mixed_number_end(text, end) is not None:
            continue
        raw = question[start:end]
        well = query_well_name(raw)
        if well != raw:
            pieces.extend((question[cursor:start], well))
            cursor = end
    return "".join(pieces) + question[cursor:] if pieces else question


def evidence_wells(text: str, well: str) -> set[str]:
    """Identify complete well names for document ownership checks."""
    text = _well_text(text)
    spans = list(_registered_spans(text, (spelling_key(well),)))
    accepted = [
        (name, start, end)
        for name, start, end in spans
        if (not numeric_well_code(name) or well_subject_start(text, start))
        and _mixed_number_end(text, end) is None
    ]
    result = {name for name, _, _ in accepted}
    for match in WELL_PATTERN.finditer(text):
        if not any(start < match.end(1) and end == match.end(1) for _, start, end in accepted):
            result.add(normalize_well(match[1]))
    return result


def mentions_well(text: str, well: str) -> bool:
    """Return whether the document contains the requested full well name."""
    return bool(well and normalize_well(well) in evidence_wells(text, well))


# ``designDepth`` is the design well depth only. Other qualifiers in
# ``DESIGN_WORDS`` mark a value the live data does not carry, but the design
# Topic cannot answer them either, so they stay on the knowledge base.
DESIGN_ANSWER_WORD = "设计"

# An explicit well can have a prefix or a standalone numeric identifier
# before "井". The suffix distinguishes a numeric well from a measurement.
_CJK_WELL_PREFIX = r"[\u4e00-\u9fff]{1,4}"
_WELL_CODE = r"[0-9][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)*(?:\s*\([^()\r\n]+\))?"
_WELL_SUFFIX = r"\s*(?:的\s*)?井"
WELL_PATTERN = re.compile(
    rf"({_CJK_WELL_PREFIX}\s*[A-Za-z]*{_WELL_CODE}|(?<![\w.-])[A-Za-z]+{_WELL_CODE}){_WELL_SUFFIX}"
)

_NUMBERED_WELL_PATTERN = re.compile(rf"(?<![A-Z0-9_.-])({_WELL_CODE}){_WELL_SUFFIX}")
_CODE_CHARACTER = re.compile(r"[A-Z0-9_.-]")
_BRANCH_ENDING = re.compile(r"\s*\(")
_QUALIFIED_WELL_PATTERN = re.compile(
    r"(?<![A-Z0-9_.-])(?=[A-Z0-9_.-]*[0-9])([A-Z0-9][A-Z0-9_.-]*)"
    r"\s*\(([^()\r\n]+)\)(?![A-Z0-9_.-])"
)

_POSSIBLE_WELL = re.compile(
    rf"(?<![A-Z0-9_.-])([A-Z]+(?:[-_杠]\s*)?[0-9][A-Z0-9_.-]*|"
    rf"{_CJK_WELL_PREFIX}[0-9]+侧钻?)(?=\s*(?:的|井|当前|实时|设计|推荐|建议))"
    r"|(?<![A-Z0-9_.-])([0-9]+)(?![A-Z0-9_.-])"
)

_WELL_NUMBER_BOUNDARY = re.compile(r"井|[^\w]|\Z")


def _spoken_numeral(char: str) -> bool:
    """Use the voice correction criterion for numerals distinct from ASCII codes."""
    return not char.isascii() and (char.isnumeric() or char == "两")


def _mixed_number_end(text: str, start: int) -> int | None:
    """Return a delimited numeral continuation after an Arabic well code."""
    if start == len(text) or not _spoken_numeral(text[start]):
        return None
    end = start + 1
    while end < len(text):
        char = text[end]
        if not (_spoken_numeral(char) or char.isascii() and char.isalnum() or char in "-_"):
            break
        end += 1
    return end if _WELL_NUMBER_BOUNDARY.match(text, end) else None


@dataclass(frozen=True)
class SourcePlan:
    """Which well, which value version, and which sources one question needs.

    Parameters:
        well: Well the question names, or the configured well when unnamed.
        explicit_well: Whether the question named a well at all.
        other_well: Whether the named well is outside the configured one.
        unknown_well: Whether the named well is missing from the well vocabulary.
        unresolved_well: Numbered well mention that needs user clarification.
        uncertain_well_boundary: Whether adjacent text could be part of the well
            name and needs interpretation before automatic lookup.
        caliber: Value version: ``current``, ``design``, ``spec``, ``mixed``
            or ``recommend``.
        attributes: Requested realtime labels.
        design_attributes: Requested labels the question qualifies as design
            values.
        document: Whether the question calls for knowledge-base text.
        sources: Candidate sources for this turn, in the order the agent should
            consult them.
    """

    well: str
    explicit_well: bool
    other_well: bool
    unknown_well: bool
    caliber: str
    attributes: tuple[str, ...] = ()
    design_attributes: tuple[str, ...] = ()
    document: bool = False
    sources: tuple[str, ...] = ()
    unresolved_well: str = ""
    uncertain_well_boundary: bool = False


def _well_text(text: str) -> str:
    return well_text(text or "")


def normalize_well(name: str) -> str:
    """Normalize written well identities while preserving parenthesized qualifiers."""
    text = re.sub(r"\s+", "", _well_text(name))
    name = text.removesuffix("井") if len(text) > 1 else text
    return _well_text(query_well_name(name)).replace(" ", "")


NON_WELL_PREFIXES = (
    "第",
    "共",
    "约",
    "近",
    "前",
    "后",
    "每",
    "这",
    "那",
    "该",
    "本",
    "各",
    "另",
    "余",
)


@dataclass(frozen=True)
class WellMention:
    """Well identity or the boundary requiring interpretation."""

    name: str = ""
    unresolved: str = ""
    uncertain_boundary: bool = False


def _registered_spans(text: str, extra: tuple[str, ...] = ()) -> Iterator[tuple[str, int, int]]:
    """Yield complete registered spellings with offsets in the original text."""
    registry = well_registry()
    end = 0
    for start in range(len(text)):
        if start < end:
            continue
        candidate_end = max(
            registry.prefix_ends(text, start, variants=True, extra=extra), default=0
        )
        if not candidate_end:
            continue
        end = candidate_end
        name = _well_text("".join(text[start:end].split()))
        before = text[start - 1 : start] if start else ""
        if name[0].isascii() and _CODE_CHARACTER.match(before):
            continue
        right = text[end:]
        if _CODE_CHARACTER.match(right) or _BRANCH_ENDING.match(right):
            continue
        if (numeric_well_code(name) or name[-1].isdigit() and right.lstrip().startswith("米")) and (
            not registry.subject_context(text, start, end)
        ):
            continue
        yield normalize_well(name), start, end


def _unregistered_mention(question: str, text: str) -> WellMention:
    """Recognize explicit unknown identifiers for clarification or external lookup."""
    if match := WELL_PATTERN.search(text):
        name = normalize_well(match[1])
        if not any(char.isascii() and (char.isalpha() or char in "-_") for char in name):
            number = _NUMBERED_WELL_PATTERN.search(text, match.start())
            if number is not None and number.end() == match.end():
                return WellMention(unresolved=question[number.start(1) : number.end(1)])
        return WellMention(name=name)
    if match := _NUMBERED_WELL_PATTERN.search(text):
        return WellMention(unresolved=question[match.start(1) : match.end(1)])
    for match in re.finditer(rf"{_CJK_WELL_PREFIX}\s*[A-Z]*{_WELL_CODE}", text):
        name = match[0]
        before = text[match.start() - 1] if match.start() else ""
        if (
            before.isalnum() and not well_registry().adjacent_well(text, match.start(), before=True)
        ) or name.startswith(NON_WELL_PREFIXES):
            continue
        digits = re.search(r"[0-9]", name)
        if (
            digits
            and numeric_well_code(name[digits.start() :])
            and well_subject_start(text, match.start() + digits.start())
        ):
            continue
        if "井" not in name and re.search(r"[A-Z-]", name):
            return WellMention(name=normalize_well(name))
    return WellMention()


def well_mention(question: str, *, aliases: frozenset[str] = frozenset()) -> WellMention:
    """Resolve a full written well name before planning any data lookup."""
    question = question or ""
    text = _well_text(question)
    spans = list(_registered_spans(text, tuple(map(spelling_key, aliases))))
    for candidate in _QUALIFIED_WELL_PATTERN.finditer(text):
        if any(start <= candidate.start() < end for _, start, end in spans):
            continue
        code_start = candidate.start()
        qualifier = re.sub(r"\s+", "", candidate[2])
        code = candidate[1]
        cleaned = code if qualifier == "井" else code + qualifier
        prefix = re.search(rf"{_CJK_WELL_PREFIX}$", text[:code_start])
        earliest = prefix.start() if prefix else code_start
        for start in range(earliest, code_start + 1):
            registry = well_registry()
            prefix = text[start:code_start]
            candidate_name = prefix + cleaned
            if (
                candidate_name in aliases
                or registry.resolve(candidate_name)
                or (
                    registry.resolve(prefix + code)
                    and registry.subject_context(question, start, candidate.end())
                )
            ):
                return WellMention(unresolved=question[start : candidate.end()])
    if not spans:
        unregistered = _unregistered_mention(question, text)
        if unregistered.name and well_registry().is_ambiguous(unregistered.name):
            return WellMention(unresolved=unregistered.name)
        if unregistered.name or unregistered.unresolved:
            return unregistered
    for candidate in _POSSIBLE_WELL.finditer(text):
        start, end = candidate.span(candidate.lastindex)
        if candidate.lastindex == 2 and not (
            well_registry().subject_context(question, start, end)
            or well_registry().adjacent_well(question, start, before=True, aliases=aliases)
            or well_subject_start(question, start)
            and well_registry().adjacent_well(question, end, before=False, aliases=aliases)
        ):
            continue
        if not any(start < known_end and known_start < end for _, known_start, known_end in spans):
            return WellMention(unresolved=question[start:end])
    if not spans:
        return WellMention()

    names = set()
    masked = list(text)
    uncertain = False
    for index, (key, start, end) in enumerate(spans):
        following = end
        while following < len(text) and text[following].isspace():
            following += 1
        mixed_end = _mixed_number_end(text, following)
        qualified = mixed_end is not None and text[mixed_end:].lstrip().startswith("井")
        if mixed_end is not None and (following == end or qualified):
            return WellMention(unresolved=question[start:mixed_end])
        if following == end and _spoken_numeral(text[end : end + 1]):
            uncertain = True
        before = text[start - 1 : start] if start else ""
        if (
            before.isalnum()
            and not well_subject_start(text, start)
            and not (
                index and well_registry().adjacent_well(text, start, before=True, aliases=aliases)
            )
            and not (numeric_well_code(key) and well_registry().subject_context(text, start, end))
        ):
            uncertain = True
        names.add(key)
        suffix = re.match(_WELL_SUFFIX, text[end:])
        if suffix:
            end += suffix.end()
        masked[start:end] = " " * (end - start)

    remaining = "".join(masked)
    if extra := _NUMBERED_WELL_PATTERN.search(remaining):
        return WellMention(unresolved=question[extra.start(1) : extra.end(1)])
    _, start, end = spans[0]
    name = re.sub(r"\s+", "", question[start:end])
    return WellMention(
        name=name,
        uncertain_boundary=uncertain
        or len(names) > 1
        or (WELL_PATTERN.search(remaining) is not None),
    )


def named_well(question: str, *, aliases: frozenset[str] = frozenset()) -> str:
    """Return the complete well the question names, or an empty string."""
    return well_mention(question, aliases=aliases).name


def resolve_sources(
    question: str,
    *,
    current_well: str,
    current_aliases: frozenset[str] = frozenset(),
    attributes: tuple[str, ...] = (),
    design_attributes: tuple[str, ...] = (),
    recommendation_fields: set[str] | None = None,
    known_wells: frozenset[str] | None = None,
) -> SourcePlan:
    """Classify one question into the source plan the fast path follows.

    Args:
        question: Original transcribed question.
        current_well: Well the MQTT subscription covers.
        current_aliases: Normalized names reported for the current query source.
        attributes: Realtime labels the question names.
        design_attributes: Labels the question qualifies as design values.
        recommendation_fields: Confirmed live labels served by the recommendation source.
        known_wells: Well vocabulary; defaults to the generated file.
    """
    compact = re.sub(r"\s+", "", question or "")
    current_names = current_aliases | {_well_text(current_well), normalize_well(current_well)}
    mention = well_mention(question, aliases=current_names)
    reported = _well_text(mention.name) in current_names
    explicit = mention.name if reported else query_well_name(mention.name)
    unresolved = mention.unresolved
    normalized_well = normalize_well(explicit)
    other = bool(explicit) and not reported and normalized_well not in current_names
    vocabulary = load_known_wells() if known_wells is None else known_wells
    unknown = bool(other and vocabulary and normalized_well not in vocabulary)
    document_source = _DESIGN_DOCUMENT_SOURCE.search(compact) is not None
    has_spec = any(word in compact for word in SPEC_WORDS)
    has_design = any(word in compact for word in DESIGN_WORDS) and (
        bool(design_attributes) or (DESIGN_ANSWER_WORD in compact and bool(explicit))
    )
    recommendation = RECOMMEND_WORD in compact or SUGGEST_WORD in compact
    covered = recommendation and recommendation_covered(
        compact,
        explicit or current_well,
        attributes,
        set(RECOMMENDATION_TERMS) if recommendation_fields is None else recommendation_fields,
    )
    if document_source:
        live_value = bool(attributes) or any(word in compact for word in CURRENT_TIME_MARKERS)
        caliber = "mixed" if live_value else "design"
    elif has_spec and (has_design or any(word in compact for word in CURRENT_TIME_MARKERS)):
        caliber = "mixed"
    elif has_spec:
        caliber = "spec"
    elif has_design:
        caliber = "design"
    elif recommendation and (
        RECOMMEND_WORD in compact
        or attributes
        or covered
        or any(term in compact for term in RECOMMENDATION_TERMS)
    ):
        caliber = "recommend"
    else:
        caliber = "current"
    # The design Topic only carries the well depth; any other design-qualified
    # field is a document value, not a live one.
    design_answerable = (
        has_design and DESIGN_ANSWER_WORD in compact and set(design_attributes) == {"井深"}
    )
    document = not unresolved and (
        document_source
        or has_spec
        or (not other and (caliber == "mixed" or (has_design and not design_answerable)))
    )
    return SourcePlan(
        well="" if unresolved else explicit or current_well,
        explicit_well=bool(explicit or unresolved),
        other_well=other,
        unknown_well=unknown,
        caliber=caliber,
        attributes=attributes,
        design_attributes=design_attributes,
        document=document,
        sources=()
        if unresolved or mention.uncertain_boundary
        else _sources(
            other=other,
            caliber=caliber,
            attributes=attributes,
            design_answerable=design_answerable,
            design_source=DESIGN_ANSWER_WORD in compact,
            document_source=document_source,
            recommendation_covered=covered,
        ),
        unresolved_well=unresolved,
        uncertain_well_boundary=mention.uncertain_boundary,
    )


def _sources(
    *,
    other: bool,
    caliber: str,
    attributes: tuple[str, ...],
    design_answerable: bool,
    design_source: bool,
    document_source: bool,
    recommendation_covered: bool,
) -> tuple[str, ...]:
    if document_source and caliber == "design":
        return ("kb",)
    if other:
        if caliber == "spec":
            return ("kb",)
        if caliber == "recommend":
            return ()
        # These are candidates for the agent. Only the well's records can
        # establish a reported measurement, while documents can supply rules.
        return ("eisc", "kb")
    if caliber in ("spec", "mixed"):
        return ("mqtt_current", "kb") if attributes or document_source else ("kb",)
    if caliber == "design" and not design_answerable:
        return ("kb", "eisc") if design_source else ("kb",)
    if caliber == "design":
        return ("design",) + (("mqtt_current",) if attributes else ()) + ("kb", "eisc")
    if caliber == "recommend":
        return ("model_ROP",) if recommendation_covered else ()
    if attributes:
        return ("mqtt_current",)
    return ()

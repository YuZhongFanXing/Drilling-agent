"""Latest-value MQTT queries for the product agent.

The agent never connects to the broker. The backend keeps one bounded latest
payload per collected topic; this module provides typed realtime values and exact-topic
access. Exact queries use complete MQTT Topic names.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_gateway.mqtt_fields import (
    Field,
    derive_fields,
    format_number,
    load_term_defaults,
    render,
    split_key,
)
from agent_gateway.source_router import (
    CURRENT_TIME_MARKERS,
    DESIGN_WORDS,
    FIELD_QUALIFIERS,
    QUERY_INTENT_MARKERS,
    QUESTION_WORDS,
    RECOMMEND_WORD,
    RECOMMENDATION_TERMS,
    SPEC_WORDS,
    SUGGEST_WORD,
    SourcePlan,
    load_known_wells,
    normalize_well,
    recommendation_covered,
    resolve_sources,
    uncovered_terms,
    unknown_text,
    well_mention,
    well_query_text,
)
from voice_gateway import mqtt_defaults
from voice_gateway.mqtt_config import topic_matches


def _broker_state(broker_connected: bool) -> dict[str, bool]:
    """Expose the broker outage flag only when it changes how to read data."""
    return {} if broker_connected else {"broker_connected": False}


def _disconnected_payload(**fields: Any) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "message": "MQTT 连接已断开，当前数据不可用。",
        "broker_connected": False,
        **fields,
    }


CATALOG_DIR = Path(__file__).resolve().parents[2] / "configs/mqtt"


def _topic_aliases(fields: dict[str, list[str]]) -> dict[str, str]:
    """Return spoken names for a Topic's fields, longest term first."""
    pairs = [(term, field) for field, terms in fields.items() for term in terms]
    return dict(sorted(pairs, key=lambda pair: len(pair[0]), reverse=True))


# An alias applies only while the current payload still carries its key, so a
# renamed field never keeps an old name alive.
_TOPIC_TERMS = load_term_defaults(
    CATALOG_DIR / "term_defaults.json",
    json.loads((CATALOG_DIR / "topic_manifest.json").read_text(encoding="utf-8"))["topics"],
)
TERM_DEFAULTS = _topic_aliases(_TOPIC_TERMS.get("realtime", {}))
_FORMATION_TERM = "当前地层"
_FORMATION_FIELD = _topic_aliases(_TOPIC_TERMS.get("geology", {})).get(_FORMATION_TERM)
_FORMATION_RISK_QUESTION = re.compile(
    rf"(?:本井的?)?{_FORMATION_TERM}(?:内|里|中)?(?:都)?有(?:哪些|什么)(?:邻井)?风险点?[？?。]*"
)
_ALARM_FORMATION_LABEL = re.compile(r"(?:^|[。；;，,！!\n])\s*层位\s*[:：]\s*([^。；;，,！!\r\n]+)")

# A qualifier binds to a field within its own clause, even with words between
# them ("设计钻井液密度"); a conjunction or punctuation ends the clause.
_QUALIFIER_WINDOW = 12
_CLAUSE_BREAKS = "，。？！；、和与及跟同"


def _mention_kinds(question: str, term: str) -> tuple[bool, bool]:
    """Return whether the term has a plain and a design-qualified mention."""
    plain = design = False
    index = question.find(term)
    while index != -1:
        start = index
        while start > 0 and index - start < _QUALIFIER_WINDOW:
            if question[start - 1] in _CLAUSE_BREAKS:
                break
            start -= 1
        end = index + len(term)
        while end < len(question) and end - index < _QUALIFIER_WINDOW:
            if question[end] in _CLAUSE_BREAKS:
                break
            end += 1
        around = question[start:end]
        if any(qualifier in around for qualifier in FIELD_QUALIFIERS):
            design = True
        else:
            plain = True
        index = question.find(term, index + len(term))
    if not plain and not design:
        # A synthetic label ("井号" for "哪口井") has no literal mention.
        return True, False
    return plain, design


def _requested_fields(question: str, fields: dict[str, Field]) -> list[tuple[str, str]]:
    """Pair each requested business label with the term that named it."""
    matched: list[tuple[str, str]] = [(label, label) for label in fields if label in question]
    # "钻头垂深" contains "垂深" and "转盘转速" contains "转速"; keep the more specific label.
    matched = [
        (label, term)
        for label, term in matched
        if not any(label != other and label in other for other, _ in matched)
    ]
    for term, raw in TERM_DEFAULTS.items():
        if term not in question:
            continue
        if any(term != other and term in other for _, other in matched):
            continue
        if any(term in label and label in question for label, _ in matched):
            continue
        label = next((name for name, field in fields.items() if raw in field.raws), None)
        if label is not None and label not in {name for name, _ in matched}:
            matched.append((label, term))
    if (
        any(token in question for token in ("哪口井", "什么井"))
        and "井号" in fields
        and not any(label in ("井号", "井名") for label, _ in matched)
    ):
        matched.append(("井号", "井号"))
    matched.sort(key=lambda item: len(item[0]), reverse=True)
    seen: set[tuple[str, ...]] = set()
    result: list[tuple[str, str]] = []
    for label, term in matched:
        keys = fields[label].raws
        if keys in seen:
            continue
        seen.add(keys)
        result.append((label, term))
    return result


def request_fields(question: str, fields: dict[str, Field]) -> list[str]:
    """Return the requested realtime labels, longest-first and deduplicated."""
    return [
        label
        for label, term in _requested_fields(question, fields)
        if _mention_kinds(question, term)[0]
    ]


def design_fields(question: str, fields: dict[str, Field]) -> list[str]:
    """Return the requested labels the question asks for as design values."""
    return [
        label
        for label, term in _requested_fields(question, fields)
        if _mention_kinds(question, term)[1]
    ]


def realtime_topic(keys: tuple[str, ...], topic_rig: str) -> str | None:
    """Pick the realtime rig topic from the cached topic keys."""
    prefix = f"{mqtt_defaults.PREFIX}/"
    if not topic_rig:
        pattern = f"{prefix}+/up"
        matches = [key for key in keys if topic_matches(pattern, key)]
        return matches[0] if len(matches) == 1 else None
    topic = f"{prefix}{topic_rig}/up"
    if topic in keys:
        return topic
    suffix = f"/{topic_rig}/up"
    return next((key for key in keys if not key.startswith(prefix) and key.endswith(suffix)), None)


def active_topic_well(keys: tuple[str, ...], segments: tuple[str, ...] = ()) -> str:
    """Resolve a well only when the matching concrete Topics identify one source."""
    wells = _topic_wells(keys, segments)
    return wells.pop() if len(wells) == 1 else ""


def topic_well_scope(keys: tuple[str, ...]) -> str | None:
    """Distinguish multiple candidate wells from an empty set of Topics."""
    wells = _topic_wells(keys, ())
    return None if len(wells) > 1 else next(iter(wells), "")


def _topic_wells(keys: tuple[str, ...], segments: tuple[str, ...]) -> set[str]:
    """Collect the well segments of concrete Topics."""
    return {
        well
        for key in keys
        if (well := mqtt_defaults.topic_well(key))
        and (not segments or key.rsplit("/", 3)[-3] in segments)
    }


def ambiguous_well() -> dict[str, str]:
    return {"status": "unavailable", "message": "当前订阅涉及多口井，无法确认当前井。"}


def _value(payload: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in payload and payload[key] is not None:
            return payload[key]
    return None


def _number(value: object) -> float | None:
    if type(value) in (int, float):
        try:
            result = float(value)
        except OverflowError:
            return None
        return result if math.isfinite(result) else None
    if isinstance(value, str):
        try:
            result = float(value.strip())
        except ValueError:
            return None
        return result if math.isfinite(result) else None
    return None


def recommendation_labels(fields: dict[str, Field]) -> set[str]:
    """Return the fields model_ROP actually recommends, matched by exact label.

    The recommendation covers weight on bit and rotary speed. A question that
    names a different label (for example a bit speed beside the rotary table
    speed) is not answered from the model, even if the label contains 转速.
    """
    labels = {term for term in RECOMMENDATION_TERMS if term in fields}
    raw = TERM_DEFAULTS.get("转速")
    if raw:
        alias_label = next((name for name, field in fields.items() if raw in field.raws), None)
        if alias_label:
            labels.add(alias_label)
    return labels


def realtime_snapshot(
    cache: Any, topic_rig: str
) -> tuple[str | None, dict[str, Any], dict[str, Any]]:
    """Return the rig Topic, its newest cache entry, and that entry's payload."""
    topic = realtime_topic(cache.keys(), topic_rig)
    if topic is None:
        return None, {}, {}
    entries = json.loads(cache.snapshot(keys=[topic])).get("entries") or []
    if not entries:
        return topic, {}, {}
    entry = entries[0]
    payload = entry.get("payload")
    return topic, entry, payload if isinstance(payload, dict) else {}


def current_bit_depth(cache: Any, topic_rig: str) -> tuple[str | None, float | None]:
    """Return the latest rig Topic and its bit depth, when available."""
    topic, _entry, payload = realtime_snapshot(cache, topic_rig)
    if topic is None:
        return None, None
    return topic, _number(payload.get("钻头深度m"))


def query_topics(
    cache: Any,
    *,
    topics: list[str],
    collection_filters: tuple[str, ...],
    broker_connected: bool,
    max_bytes: int,
    max_items: int,
) -> dict[str, Any]:
    """Return bounded latest values for exact, authorized MQTT topics.

    Invalid and out-of-scope Topics are reported per Topic instead of failing the
    whole batch. When the count or byte budget is exceeded, the response keeps the
    values that fit and lists the omitted Topics in ``truncated_topics``.
    """
    unique_topics = list(dict.fromkeys(topics))
    forbidden_topics = [
        topic
        for topic in unique_topics
        if any(char in topic for char in "+#") or "{topic_well}" in topic or "{topic_rig}" in topic
    ]
    candidates = [topic for topic in unique_topics if topic not in forbidden_topics]
    out_of_scope = [
        topic
        for topic in candidates
        if not any(topic_matches(pattern, topic) for pattern in collection_filters)
    ]
    forbidden_topics.extend(topic for topic in out_of_scope if topic not in forbidden_topics)
    candidates = [topic for topic in candidates if topic not in forbidden_topics]
    truncated_topics = candidates[max_items:]
    selected = candidates[:max_items]

    if selected and not broker_connected:
        return _disconnected_payload(
            entries=[],
            missing_topics=[],
            forbidden_topics=forbidden_topics,
            allowed_topics=list(collection_filters),
            truncated_topics=[],
            truncated=False,
        )
    live = set(cache.keys())
    snapshot = json.loads(cache.snapshot(keys=selected)) if selected else {"entries": []}
    entries = snapshot.get("entries") or []
    for entry in entries:
        if "key" in entry:
            entry["topic"] = entry.pop("key")
    found = {entry["topic"] for entry in entries}
    missing_topics = [topic for topic in selected if topic not in found and topic not in live]
    omitted = [topic for topic in selected if topic not in found and topic in live]
    truncated_topics.extend(topic for topic in omitted if topic not in truncated_topics)
    snapshot_truncated = bool(snapshot.get("truncated"))

    def result() -> dict[str, Any]:
        if entries:
            status = "truncated" if truncated_topics or snapshot_truncated else "ok"
        elif truncated_topics:
            status = "truncated"
        elif not selected:
            status = "forbidden" if forbidden_topics else "empty"
        elif not broker_connected:
            status = "unavailable"
        else:
            status = "empty"
        return {
            "status": status,
            "entries": entries,
            "missing_topics": missing_topics,
            "forbidden_topics": forbidden_topics,
            # Nothing matched: hand back the configured paths so the caller
            # corrects the Topic instead of guessing another one.
            "allowed_topics": [] if entries else list(collection_filters),
            "truncated_topics": truncated_topics,
            **_broker_state(broker_connected),
            "truncated": status == "truncated",
        }

    while True:
        payload = result()
        if len(json.dumps(payload, ensure_ascii=False).encode()) <= max_bytes:
            return payload
        if not entries:
            return payload
        dropped = entries.pop()
        truncated_topics.append(dropped["topic"])


def _display_label(question: str, label: str, fields: dict[str, Field]) -> str:
    """Use the user's term when a confirmed term default resolved to this field."""
    if label in question:
        return label
    raws = fields[label].raws if label in fields else ()
    for term, raw in TERM_DEFAULTS.items():
        if term in question and raw in raws:
            return term
    return label


def query_latest(
    cache: Any,
    *,
    question: str,
    topic_rig: str,
    broker_connected: bool,
) -> dict[str, Any]:
    """Read the newest realtime values for the requested fields."""
    if not broker_connected:
        return _disconnected_payload(data=[])
    topic, entry, payload = realtime_snapshot(cache, topic_rig)
    well = _value(payload, ("井号",))
    mention = well_mention(question, aliases=frozenset({normalize_well(str(well or ""))}))
    if mention.unresolved or mention.uncertain_boundary:
        return {
            "status": "unroutable",
            "message": f"请先确认完整井名「{mention.unresolved}」。"
            if mention.unresolved
            else "请用完整的登记井名查询。",
            "data": [],
        }
    if mention.name and normalize_well(mention.name) != normalize_well(str(well or "")):
        return {
            "status": "unroutable",
            "message": "这条实时记录不能核实所问井的参数。",
            "well_name": well,
            "data": [],
        }
    fields = derive_fields(payload)
    if _unknown_value_subject(question, fields, mention.name):
        return {"status": "unroutable", "message": "请确认所问井后再查询实时值。", "data": []}
    labels = request_fields(question, fields)
    recommendation_requested = RECOMMEND_WORD in question or SUGGEST_WORD in question
    if recommendation_requested:
        covered = recommendation_covered(
            question, str(well or ""), tuple(labels), recommendation_labels(fields)
        )
        if not covered:
            return {
                "status": "unroutable",
                "message": "实时数据无法提供所问的推荐值。",
                "data": [],
            }
        if not any(marker in question for marker in CURRENT_TIME_MARKERS):
            return {
                "status": "unroutable",
                "message": "推荐钻压/转速来自 model_ROP，请使用 mqtt_recommendation 查询。",
                "data": [],
                "candidates": ["mqtt_recommendation"],
            }
    if topic is None:
        return {
            "status": "unavailable",
            "message": "尚未收到钻机实时数据，请确认 MQTT 订阅和数据源。",
            "data": [],
            **_broker_state(broker_connected),
        }
    if not entry:
        return {
            "status": "unavailable",
            "message": "钻机实时数据当前不可用。",
            "data": [],
            "topic": topic,
            **_broker_state(broker_connected),
        }
    # Field names come from the payload itself, so recognition and the value
    # lookup always describe the same snapshot.
    if not labels:
        design = design_fields(question, fields)
        if design:
            names = "、".join(_display_label(question, label, fields) for label in design)
            return {
                "status": "unroutable",
                "message": f"{names}的设计值不在实时数据中。",
                "data": [],
            }
        return {
            "status": "unroutable",
            "message": "问题中没有可识别的实时参数，请说明要查询的钻压、转速、扭矩、气测等字段。",
            "data": [],
            "candidates": sorted(fields),
        }
    if _NONCURRENT_SCOPE.search(question) or (
        not any(word in question for word in CURRENT_TIME_MARKERS)
        and any(word in question for word in ("历史", "趋势", "平均", "累计", "最大值", "最小值")
                if not any(word in label for label in labels))
    ):
        return {"status": "unroutable", "message": "实时报文只提供当前读数。", "data": []}
    # Unrecognized unit symbols must not be silently interpreted as the native unit.
    remainder = unknown_text(question, _known_terms(fields, mention.name or ""))
    if not _units_match(question, {fields[label].suffix for label in labels}, remainder):
        return {"status": "unroutable", "message": "无法按所问单位核实实时值。", "data": []}
    values: list[dict[str, Any]] = []
    missing: list[str] = []
    for label in labels:
        field = fields[label]
        keys = [key for key in field.raws if payload.get(key) is not None]
        units = {(split_key(key) or (key, ""))[1] for key in field.raws}
        value = payload[keys[0]] if keys else None
        # A label with conflicting dimensions is ambiguous even if one value is null.
        if value is None or len(units) != 1 or (field.suffix and _number(value) is None):
            missing.append(_display_label(question, label, fields))
            continue
        values.append(
            {
                "name": _display_label(question, label, fields),
                "value": value,
                "text": render(value, field.suffix),
            }
        )
    return {
        "status": "ok" if values else "empty",
        "message": None if values else "最新实时数据中没有这几个字段的上报值。",
        "topic": topic,
        "well_name": well,
        "data_time": _value(payload, ("时间",)),
        "received_at": entry.get("received_at"),
        "changed_at": entry.get("changed_at"),
        "values": values,
        "missing": missing,
        "recommendation_requested": recommendation_requested,
        **_broker_state(broker_connected),
    }


DESIGN_TOPIC_SEGMENTS = ("realgeology", "geology")


def _well_names(payload: dict[str, Any]) -> frozenset[str]:
    return frozenset(
        normalize_well(name)
        for key in ("wellName", "wellEnName", "井号")
        if isinstance(name := payload.get(key), str) and name.strip()
    )


def _well_id(payload: dict[str, Any]) -> str:
    value = payload.get("wellId")
    return str(value).strip() if type(value) in (str, int) else ""


@dataclass(frozen=True)
class _WellIdentity:
    names: frozenset[str]
    well_id: str

    def covers(self, requested_well: str) -> bool:
        return not requested_well or normalize_well(requested_well) in self.names

    def matches(self, payload: dict[str, Any]) -> bool:
        record_id = _well_id(payload)
        if self.well_id and record_id:
            return self.well_id == record_id
        names = _well_names(payload)
        if names and self.names:
            return not self.names.isdisjoint(names)
        # A record without identity metadata inherits its concrete Topic scope.
        return not record_id


def _geology_payload(cache: Any, topic_well: str) -> dict[str, Any]:
    if not topic_well:
        return {}
    topic = f"{mqtt_defaults.PREFIX}/geology/{topic_well}/down"
    entries = json.loads(cache.snapshot(keys=[topic])).get("entries") or []
    payload = entries[0].get("payload") if entries else None
    return payload if isinstance(payload, dict) else {}


def _current_well_identity(cache: Any, topic_well: str, reported_well: str) -> _WellIdentity:
    geology = _geology_payload(cache, topic_well)
    names = _well_names(geology) or _well_names({"井号": reported_well})
    return _WellIdentity(names, _well_id(geology))


def _well_mismatch() -> dict[str, str]:
    return {"status": "well_mismatch", "message": "该 MQTT 数据源无法核实所问井。"}


def query_design_depth(
    cache: Any, *, topic_well: str, well: str, broker_connected: bool, requested_well: str = ""
) -> dict[str, Any]:
    """Read the configured well's design well depth from the geology snapshots."""
    if not broker_connected:
        return _disconnected_payload()
    live_keys = list(cache.keys())
    identity = _current_well_identity(cache, topic_well, well)
    if not identity.covers(requested_well):
        return _well_mismatch()
    for segment in DESIGN_TOPIC_SEGMENTS:
        candidates = [key for key in live_keys if topic_well and f"/{segment}/{topic_well}/" in key]
        candidates.sort(key=lambda key: (not key.endswith("/down"), key))
        for topic in candidates:
            snapshot = json.loads(cache.snapshot(keys=[topic]))
            entries = snapshot.get("entries") or []
            if not entries:
                continue
            payload = entries[0].get("payload")
            if not isinstance(payload, dict):
                continue
            depth = _number(payload.get("designDepth"))
            if depth is None:
                continue
            well_name = payload.get("wellName")
            if not identity.matches(payload):
                continue
            return {
                "status": "ok",
                "design_depth_m": depth,
                "well_name": well_name,
                "data_time": payload.get("数据时间"),
                "topic": topic,
                "received_at": entries[0].get("received_at"),
            }
    return {
        "status": "empty" if broker_connected else "unavailable",
        "message": "最新设计数据中没有 designDepth。",
        **_broker_state(broker_connected),
    }


MODEL_ROP_SEGMENT = "model_ROP"
RECOMMENDATION_WOB = re.compile(r"钻压[：:]\s*([0-9]+(?:\.[0-9]+)?)")
RECOMMENDATION_RPM = re.compile(r"转速[：:]\s*([0-9]+(?:\.[0-9]+)?)")


def _recommendation_values(payload: dict[str, Any]) -> tuple[float | None, float | None]:
    weight = rotary = None
    message = payload.get("modelMsg")
    if isinstance(message, str):
        found = RECOMMENDATION_WOB.search(message)
        weight = _number(found.group(1)) if found else None
        found = RECOMMENDATION_RPM.search(message)
        rotary = _number(found.group(1)) if found else None
    data = payload.get("modelData")
    if isinstance(data, dict):
        if weight is None:
            weight = _number(data.get("drillPressure"))
        if rotary is None:
            rotary = _number(data.get("rotarySpeed"))
    return weight, rotary


def query_recommendation(
    cache: Any,
    *,
    topic_well: str,
    broker_connected: bool,
    well: str = "",
    requested_well: str = "",
) -> dict[str, Any]:
    """Read the latest model_ROP recommendation instead of realtime values."""
    if not broker_connected:
        return _disconnected_payload()
    keys = cache.keys()
    topic_well = topic_well or active_topic_well(keys, (MODEL_ROP_SEGMENT,))
    candidates = [
        key for key in keys if topic_well and f"/{MODEL_ROP_SEGMENT}/{topic_well}/" in key
    ]
    candidates.sort(key=lambda key: (not key.endswith("/down"), key))
    topic = candidates[0] if candidates else None
    if topic is None:
        return {
            "status": "unavailable",
            "message": "尚未收到 model_ROP 推荐数据，请确认 MQTT 订阅和数据源。",
            **_broker_state(broker_connected),
        }
    snapshot = json.loads(cache.snapshot(keys=[topic]))
    entries = snapshot.get("entries") or []
    if not entries:
        return {
            "status": "unavailable",
            "message": "model_ROP 推荐数据当前不可用。",
            "topic": topic,
            **_broker_state(broker_connected),
        }
    entry = entries[0]
    identity = _current_well_identity(cache, topic_well, well)
    if not identity.covers(requested_well):
        return _well_mismatch()
    payload = _model_payload(entry.get("payload"), identity) or {}
    weight, rotary = _recommendation_values(payload)
    status = "ok" if weight is not None or rotary is not None else "empty"
    return {
        "status": status,
        "message": None if status == "ok" else "model_ROP 最新数据没有推荐钻压或转速。",
        "topic": topic,
        "recommended_weight_on_bit_kn": weight,
        "recommended_rotary_speed_rpm": rotary,
        "model_name": payload.get("modelName"),
        "model_level": payload.get("modelLevel"),
        "model_time": payload.get("modelMsgTime"),
        "model_message": payload.get("modelMsg"),
        "received_at": entry.get("received_at"),
        "changed_at": entry.get("changed_at"),
        **_broker_state(broker_connected),
    }


MODEL_QUERY_TOPICS = (
    ("wellLeak", "model_wellLeak", "井漏"),
    ("overFlow", "model_overFlow", "溢流"),
    ("pipeSticking", "model_pipeSticking", "卡钻"),
    ("workStatus", "model_workStatus", "工况"),
    ("MSE", "model_MSE_ZiZhuTiSheng", "MSE"),
)
_RISK_MODEL_LABELS = {
    key: label
    for key, segment, label in MODEL_QUERY_TOPICS
    if segment in mqtt_defaults.ALERT_MODEL_NAMES
}

# A model label alone does not make a status question: "溢流的征兆有哪些"
# asks for knowledge and belongs to the Agent with the knowledge base.
# "怎么样" is omitted: 怎么 is a complex-intent marker, so it never reaches this
# branch and would only be a dead entry.
MODEL_STATUS_WORDS = ("风险", "概率", "情况", "等级", "状态", "多大", "大不大", "多少")


def _model_payload(payload: Any, identity: _WellIdentity) -> dict[str, Any] | None:
    """Unwrap the optional API envelope around a model result."""
    if not isinstance(payload, dict):
        return {}
    if not identity.matches(payload):
        return None
    data = payload.get("data")
    if isinstance(data, dict):
        return data if identity.matches(data) else None
    return payload


def query_models(
    cache: Any,
    *,
    topic_well: str,
    broker_connected: bool,
    max_bytes: int,
    well: str = "",
    requested: set[str] | None = None,
    requested_well: str = "",
) -> dict[str, Any]:
    """Read and normalize the latest drilling-model results."""
    selected = [
        (key, segment, label)
        for key, segment, label in MODEL_QUERY_TOPICS
        if requested is None or key in requested
    ]
    if not broker_connected:
        return _disconnected_payload(
            models=[],
            missing_models=[key for key, _, _ in selected],
            truncated=False,
            missing_risk_models=[label for key, _, label in selected if key in _RISK_MODEL_LABELS],
        )
    live_keys = cache.keys()
    topic_well = topic_well or active_topic_well(
        live_keys, tuple(segment for _, segment, _ in MODEL_QUERY_TOPICS)
    )
    identity = _current_well_identity(cache, topic_well, well)
    if not identity.covers(requested_well):
        return _well_mismatch()
    models: list[dict[str, Any]] = []
    missing: list[str] = []
    for key, segment, label in selected:
        candidates = [
            topic for topic in live_keys if topic_well and f"/{segment}/{topic_well}/" in topic
        ]
        candidates.sort(key=lambda topic: (not topic.endswith("/down"), topic))
        if not candidates:
            missing.append(key)
            continue
        topic = candidates[0]
        snapshot = json.loads(cache.snapshot(keys=[topic]))
        entries = snapshot.get("entries") or []
        if not entries:
            missing.append(key)
            continue
        entry = entries[0]
        payload = _model_payload(entry.get("payload"), identity)
        if payload is None:
            missing.append(key)
            continue
        message = payload.get("modelMsg")
        if not isinstance(message, str) or not message.strip():
            work_status = payload.get("workStatus")
            message = work_status if isinstance(work_status, str) and work_status.strip() else None
        if message is None:
            missing.append(key)
        model_time = payload.get("modelMsgTime")
        if model_time is None:
            model_time = payload.get("数据时间")
        offline = isinstance(message, str) and message.startswith("模型离线")
        level = payload.get("modelLevel")
        models.append(
            {
                "model": key,
                "label": label,
                "topic": topic,
                "model_name": payload.get("modelName"),
                "model_level": level,
                "risk": segment in mqtt_defaults.ALERT_MODEL_NAMES,
                "active_alarm": (
                    segment in mqtt_defaults.ALERT_MODEL_NAMES
                    and type(level) is int
                    and level > 0
                    and not offline
                ),
                "offline": offline,
                "model_msg": message,
                "model_time": model_time,
                "received_at": entry.get("received_at"),
                "changed_at": entry.get("changed_at"),
            }
        )
    payload: dict[str, Any] = {
        "status": "ok" if models else ("empty" if broker_connected else "unavailable"),
        "models": models,
        "missing_models": missing,
        "missing_risk_models": [
            label for key, label in _RISK_MODEL_LABELS.items() if key in missing
        ],
        **_broker_state(broker_connected),
        "truncated": False,
    }
    if not models:
        payload["message"] = (
            "尚未收到模型数据。" if broker_connected else "模型数据当前不可用，MQTT 连接已断开。"
        )
    while payload["models"] and len(json.dumps(payload, ensure_ascii=False).encode()) > max_bytes:
        dropped = payload["models"].pop()
        if dropped["model"] not in missing:
            missing.append(dropped["model"])
            if dropped["risk"]:
                payload["missing_risk_models"].append(dropped["label"])
        payload["truncated"] = True
    return payload


RISK_DEFAULT_RANGE_M = 30.0
RISK_MIN_RANGE_M = 1
RISK_MAX_RANGE_M = 1000


def valid_risk_range(value: object) -> bool:
    """Check the shared optional depth-window argument."""
    return value is None or (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and RISK_MIN_RANGE_M <= value <= RISK_MAX_RANGE_M
    )


def query_alarms(
    collector: Any,
    cache: Any,
    *,
    range_m: float | None,
    topic_rig: str,
    broker_connected: bool,
    max_bytes: int,
    max_items: int,
    topic_well: str = "",
) -> dict[str, Any]:
    """Return collected neighbour-well risks inside a depth window."""
    effective_range = RISK_DEFAULT_RANGE_M if range_m is None else range_m
    if not broker_connected:
        return _disconnected_payload(
            range_m=effective_range,
            bit_depth_m=None,
            bit_depth_topic=None,
            window_applied=False,
            total_collected=0,
            total_matched=0,
            risks=[],
            truncated=False,
        )
    bit_topic = bit_depth = None
    if topic_rig:
        bit_topic, bit_depth = current_bit_depth(cache, topic_rig)
    risks, window_applied = collector.select(
        bit_depth=bit_depth, range_m=effective_range, topic_well=topic_well or None
    )
    total = len(collector.snapshot(topic_well=topic_well or None))
    truncated = len(risks) > max_items
    selected = risks[:max_items]
    payload: dict[str, Any] = {
        "status": "ok" if risks else "empty",
        "range_m": effective_range,
        "bit_depth_m": bit_depth,
        "bit_depth_topic": bit_topic,
        "window_applied": window_applied,
        "total_collected": total,
        "total_matched": len(risks),
        "risks": selected,
        **_broker_state(broker_connected),
        "truncated": truncated,
    }
    return _limit_risk_bytes(payload, max_bytes)


def _limit_risk_bytes(payload: dict[str, Any], max_bytes: int) -> dict[str, Any]:
    while payload["risks"] and len(json.dumps(payload, ensure_ascii=False).encode()) > max_bytes:
        payload["risks"].pop()
        payload["truncated"] = True
    return payload


def query_formation_risks(
    cache: Any,
    collector: Any,
    *,
    topic_well: str,
    broker_connected: bool,
    max_bytes: int,
    max_items: int,
) -> dict[str, Any]:
    """Match the current formation and risk details within the same Topic well."""
    result: dict[str, Any] = {
        "status": "empty" if broker_connected else "unavailable",
        "message": (
            "暂未读取到本井当前地层，无法核对该地层的邻井风险点。"
            if broker_connected
            else "MQTT 连接已断开，当前地层风险数据不可用。"
        ),
        "scope": "current_formation",
        "formation": None,
        "total_collected": 0,
        "total_matched": 0,
        "unclassified_count": 0,
        "risks": [],
        "truncated": False,
        **_broker_state(broker_connected),
    }
    if not broker_connected or not topic_well or not _FORMATION_FIELD:
        return result
    geology = _geology_payload(cache, topic_well)
    formation = geology.get(_FORMATION_FIELD)
    if not isinstance(formation, str) or not formation.strip():
        return result
    formation = formation.strip()
    names = {formation}
    layers = geology.get("layer")
    if isinstance(layers, list):
        for layer in layers:
            name = layer.get("层位") if isinstance(layer, dict) else None
            if isinstance(name, str) and name.strip():
                names.add(name.strip())
    pattern = re.compile("|".join(map(re.escape, sorted(names, key=len, reverse=True))))
    risks = collector.snapshot(topic_well=topic_well)
    matches = []
    unclassified = 0
    for risk in risks:
        detail = risk.get("detail") or ""
        labeled = {name.strip() for name in _ALARM_FORMATION_LABEL.findall(detail) if name.strip()}
        mentioned = labeled or set(pattern.findall(detail))
        if mentioned == {formation}:
            matches.append(risk)
        elif len(mentioned) != 1:
            unclassified += 1
    result.update(
        status="ok" if matches else "empty",
        formation=formation,
        total_collected=len(risks),
        total_matched=len(matches),
        unclassified_count=unclassified,
        risks=matches[:max_items],
        truncated=len(matches) > max_items,
    )
    result.pop("message")
    return _limit_risk_bytes(result, max_bytes)


COMPLEX_INTENT_MARKERS = (
    "为什么",
    "怎么",
    "如何",
    "历史",
    "趋势",
    "变化",
    "对比",
    "比较",
    "分析",
    "处理",
    "是什么",
    "什么意思",
    "定义",
    "不要",
    "除了",
    "只看",
    "分别",
    "原因",
    "影响",
)
# "是什么" is how a recency question about a command is actually asked, so it
# must not disqualify the expert-command branch; every other complex marker
# still sends causal, historical or comparative questions to the Agent.
EXPERT_QUERY_MARKERS = (*QUERY_INTENT_MARKERS, "最近", "刚才", "上一条", "是什么")
EXPERT_ANALYTIC_MARKERS = tuple(marker for marker in COMPLEX_INTENT_MARKERS if marker != "是什么")
# Yes/no questions ask for a judgement over evidence rather than a value, so a
# model status dump cannot answer them. These are grammar markers, not domain words.
YES_NO_MARKERS = ("是不是", "是否", "会不会", "能不能", "吗")
ANALYTIC_MARKERS = (*COMPLEX_INTENT_MARKERS, *YES_NO_MARKERS)


def _expert_command_question(text: str) -> bool:
    """Return whether the question asks for the latest EISC expert command."""
    if "指令" not in text:
        return False
    if any(marker in text for marker in EXPERT_ANALYTIC_MARKERS):
        return False
    return "专家指令" in text or any(marker in text for marker in EXPERT_QUERY_MARKERS)


def _fast_miss(
    reason: str,
    *,
    skip_topic_gate: bool = False,
    plan: SourcePlan | None = None,
    context: str = "",
) -> dict[str, Any]:
    result: dict[str, Any] = {"status": "unroutable", "reason": reason}
    if skip_topic_gate:
        result["skip_topic_gate"] = True
    if plan is not None and _plan_is_informative(plan):
        result["plan"] = plan_payload(plan)
    if context:
        result["context"] = context
    return result


def plan_payload(plan: SourcePlan) -> dict[str, Any]:
    """Serialize a source plan for the HTTP response."""
    return {
        "well": plan.well,
        "explicit_well": plan.explicit_well,
        "other_well": plan.other_well,
        "unknown_well": plan.unknown_well,
        "caliber": plan.caliber,
        "attributes": list(plan.attributes),
        "design_attributes": list(plan.design_attributes),
        "document": plan.document,
        "sources": list(plan.sources),
        **({"unresolved_well": plan.unresolved_well} if plan.unresolved_well else {}),
    }


def _plan_is_informative(plan: SourcePlan) -> bool:
    """Report a plan only when it adds routing information."""
    return bool(plan.sources or plan.document or plan.other_well or plan.explicit_well)


# Causal and historical questions name live fields without asking for live
# values; injecting them would answer a different question than the one asked.
# Words that never change what a value question asks: particles, question forms,
# spoken units, and the domain nouns that name the payload itself. Anything left
# after removing every known term is unknown content, and the question is handed
# to the Agent instead of being answered as the current value.
SPEECH_WORDS = (
    *QUESTION_WORDS,
    "井",
    "井口",
    "井底",
    "井眼",
    "泥浆",
    "钻井液",
    "钻头",
    "钻具",
    "环空",
    "米",
    "立方米",
    "千牛",
    "兆帕",
    "转每分",
    "分钟",
    "小时",
    "天",
    "冲",
    "升",
    "毫西门子",
    "摄氏度",
    "度",
    "百分之",
    "百万分之",
    "千牛米",
    "升每分",
    "米每小时",
    "米每分",
    "冲每分",
    "分钟每米",
    "秒",
    "吨",
    "方",
    "公斤",
    "次",
    "点",
    "多深",
    "多大",
    "多高",
    "值",
    "率",
    "参数",
)

_SPECIAL_WORDS = (
    "哪口井",
    "什么井",
    "哪个井",
    "井号",
    "井名",
    "钻头位置",
    "钻头在哪",
    "本井",
    "该井",
    "这口井",
)


# Native unit spellings already accepted by the spoken query grammar. Tying them
# to protocol suffixes prevents a different dimension from authorizing a fast answer.
_SPOKEN_UNITS = {
    "m": "米", "kN": "千牛", "KN·m": "千牛米", "MPa": "兆帕", "RPM": "转每分",
    "m_3": "立方米", "strpmin": "冲每分", "minpm": "分钟每米", "mpHr": "米每小时",
    "mpmin": "米每分", "lpmin": "升每分", "degC": "摄氏度", "Hour": "小时",
    "min": "分钟", "百分比": "百分之", "ppm": "百万分之",
}


def _units_match(question: str, suffixes: set[str], remainder: str) -> bool:
    """Validate an explicit measurement unit without treating it as a generic filler."""
    tokens = re.findall(r"[A-Za-z]+", remainder)
    if tokens and not (len(suffixes) == 1 and all(t in suffixes for t in tokens)):
        return False
    tail = re.search(r"多少\s*([^，,。？?！!\s]+)", question)
    if not tail:
        return True
    requested = tail[1].removesuffix("呢").removesuffix("啊")
    if not requested or requested in QUESTION_WORDS:
        return True
    if requested in _SPOKEN_UNITS.values() or re.fullmatch(r"[A-Za-z/%·³]+", requested):
        return len(suffixes) == 1 and requested in {
            token for suffix in suffixes for token in (suffix, _SPOKEN_UNITS.get(suffix))
        }
    # Unknown words following the value question may specify a conversion.
    return not any(char.isalpha() for char in unknown_text(requested, list(QUESTION_WORDS)))


def _known_terms(fields: dict[str, Field], well: str) -> list[str]:
    """Return every term that can appear in a value question without changing it."""
    known = set(SPEECH_WORDS)
    known.update(_SPECIAL_WORDS)
    known.update(fields)
    known.update(TERM_DEFAULTS)
    known.update(QUERY_INTENT_MARKERS)
    known.update(CURRENT_TIME_MARKERS)
    known.update(COMPLEX_INTENT_MARKERS)
    known.update(YES_NO_MARKERS)
    known.update(DESIGN_WORDS)
    known.update(SPEC_WORDS)
    known.update((RECOMMEND_WORD, SUGGEST_WORD))
    known.update(RECOMMENDATION_TERMS)
    known.add("工参")
    if well:
        known.add(well)
    return sorted(known, key=len, reverse=True)


def _unknown_value_subject(question: str, fields: dict[str, Field], well: str) -> bool:
    """Require the owner of a requested field to be identifiable before using the current well."""
    if not _requested_fields(question, fields):
        return False
    known = _known_terms(fields, well)
    known.extend(label for _, _, label in MODEL_QUERY_TOPICS)
    known.extend(MODEL_STATUS_WORDS)
    known.sort(key=len, reverse=True)
    for clause in re.split(r"[，,。！？?!；;]", question):
        mentions = [term for _, term in _requested_fields(clause, fields) if term in clause]
        if not mentions:
            # A separately spoken owner may precede or follow the requested readings.
            if any(char.isdecimal() for char in clause) and unknown_text(clause, known, include_numbers=True):
                return True
            continue
        for term in mentions:
            for occurrence in re.finditer(re.escape(term), clause):
                prefix = clause[:occurrence.start()]
                if unknown_text(prefix, known, include_numbers=True):
                    return True
    return False


# Scope words change the requested time even when the field name is recognized.
_NONCURRENT_SCOPE = re.compile(
    r"昨天|前天|昨晚|明天|后天|刚才|(?:上|下)(?:一|个)?(?:班|周|月|年)|"
    r"[0-9]+\s*(?:年|月|日|号|点|时)|[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}"
)
_RISK_RANGE = re.compile(r"([+＋\-－−]?\s*[0-9]+(?:\.[0-9]+)?)\s*米")


def _daily_depth_well(question: str, plan: SourcePlan) -> str:
    """Accept a single named well and an unqualified request for today's depth."""
    if not plan.explicit_well or plan.unknown_well or plan.caliber != "current":
        return ""
    # Consume the complete utterance. A second well, time, unit, comparison,
    # clause or explicit instrument qualifier must survive and veto the shortcut.
    text = re.sub(r"\s+", "", question).replace("－", "-").upper()
    well = normalize_well(plan.well)
    if well not in load_known_wells() or text.count(well) != 1 or text.count("井深") != 1:
        return ""
    text = text.replace(well, "", 1).replace("井深", "", 1)
    modifiers = (
        set(QUERY_INTENT_MARKERS) | {"的", "井", "米", "今天", "日报", "请问", "请", "是"}
    ) - {
        "实时",
        RECOMMEND_WORD,
    }
    for term in sorted(modifiers, key=len, reverse=True):
        text = text.replace(term, "")
    return plan.well if not text.strip("，,。.?？!！") else ""


FACTS_SKIP_MARKERS = ("为什么", "怎么", "如何", "原因", "趋势", "历史")
FACTS_MAX_CHARS = 400


def _value_parts(payload: dict[str, Any]) -> list[str]:
    """Format the reported values of a ``query_latest`` payload."""
    values = payload.get("values")
    if not isinstance(values, list):
        return []
    return [_format_value(item) for item in values if isinstance(item, dict)]


def _facts_context(
    cache: Any,
    plan: SourcePlan,
    *,
    question: str,
    topic_rig: str,
    topic_well: str | None,
    broker_connected: bool,
    reported_well: str,
) -> tuple[str, str]:
    """Prefetch the values the plan already knows how to read, for the Agent prompt."""
    lines: list[str] = []
    answers: list[str] = []
    requested_well = plan.well if plan.explicit_well else ""
    # A disconnected broker makes every cached value suspect; the fast path
    # already declines on the same flag, so the Agent must fetch fresh data.
    if broker_connected and not _NONCURRENT_SCOPE.search(question):
        mentions_now = any(marker in question for marker in CURRENT_TIME_MARKERS)
        if "mqtt_current" in plan.sources and (
            mentions_now or not any(marker in question for marker in FACTS_SKIP_MARKERS)
        ):
            payload = query_latest(
                cache, question=question, topic_rig=topic_rig, broker_connected=broker_connected
            )
            parts = _value_parts(payload) if payload.get("status") == "ok" else []
            if parts:
                well = payload.get("well_name") or plan.well
                stamp = payload.get("data_time")
                header = f"[实时数据·{well}" + (f"·{stamp}" if stamp else "") + "]"
                lines.append(f"{header} {'，'.join(parts)}")
                scope = f"{well}的实时报文" if well else "实时报文"
                if stamp:
                    scope += f"（{stamp}）"
                answers.append(f"{scope}显示，" + "，".join(parts))
        if topic_well is not None and "design" in plan.sources:
            payload = query_design_depth(
                cache,
                topic_well=topic_well,
                well=reported_well,
                broker_connected=broker_connected,
                requested_well=requested_well,
            )
            if payload.get("status") == "ok":
                well = payload.get("well_name") or plan.well
                depth = format_number(payload["design_depth_m"])
                lines.append(f"[设计数据·{well}] 设计井深 {depth} 米")
                answers.append(f"{well}的设计井深 {depth} 米" if well else f"设计井深 {depth} 米")
            elif payload.get("status") == "well_mismatch":
                lines.append(f"{payload['message']} 请按所问井名在 EISC 或知识库查询设计资料。")
        if topic_well is not None and "model_ROP" in plan.sources:
            payload = query_recommendation(
                cache,
                topic_well=topic_well,
                well=reported_well,
                broker_connected=broker_connected,
                requested_well=requested_well,
            )
            text = _format_recommendation(payload, question)
            if text:
                lines.append(f"[推荐数据·{plan.well}] {text.rstrip('。')}")
                answers.append(
                    f"{plan.well}的{text.rstrip('。')}" if plan.well else text.rstrip("。")
                )
    elif not broker_connected and any(
        source.startswith("mqtt_") or source in {"design", "model_ROP"} for source in plan.sources
    ):
        lines.append("本轮 MQTT 已断开，实时数据不可用。保留其他来源能确认的结果，区分各自口径。")
    return _join_bounded(lines, FACTS_MAX_CHARS), _join_bounded(answers, FACTS_MAX_CHARS)


def _join_bounded(lines: list[str], limit: int) -> str:
    """Join whole lines up to the limit, never cutting a value in half."""
    kept: list[str] = []
    total = 0
    for line in lines:
        cost = len(line) + (1 if kept else 0)
        if total + cost > limit:
            break
        kept.append(line)
        total += cost
    return "\n".join(kept)


def _format_value(item: dict[str, Any]) -> str:
    name = str(item.get("name") or "").strip()
    text = str(item.get("text") or "").strip()
    return f"{name} {text}".strip()


def _format_current(payload: dict[str, Any]) -> str | None:
    parts = _value_parts(payload)
    if not parts:
        return None
    answer = "当前" + "，".join(parts)
    missing = [str(item) for item in payload.get("missing") or []]
    if missing:
        answer += "；" + "、".join(missing) + " 未上报"
    return answer + "。"


def _format_recommendation(payload: dict[str, Any], question: str) -> str | None:
    fields = (
        ("钻压", "recommended_weight_on_bit_kn", "kN"),
        ("转速", "recommended_rotary_speed_rpm", "RPM"),
    )
    requested = [field for field in fields if field[0] in question] or fields
    parts = []
    missing = []
    for label, key, unit in requested:
        value = payload.get(key)
        if value is None:
            missing.append(f"推荐{label}")
        else:
            parts.append(f"推荐{label} {render(value, unit)}")
    if not parts:
        return None
    answer = "，".join(parts)
    if missing:
        answer += "；" + "、".join(missing) + " 未上报"
    return answer + "。"


def _format_risk_items(risks: list[dict[str, Any]]) -> str:
    parts = []
    for index, risk in enumerate(risks, 1):
        name = risk.get("risk_name") or "风险"
        level = risk.get("level")
        detail = risk.get("detail") or ""
        depth = risk.get("depth_m")
        location = f"{depth:g} 米 " if depth is not None else ""
        suffix = f"，等级 {level}" if level is not None else ""
        parts.append(f"{index}. {location}{name}{suffix}：{detail}".rstrip("："))
    return "；".join(parts)


def _format_risk_answer(payload: dict[str, Any]) -> str | None:
    if payload["status"] == "unavailable":
        return None
    if not payload["total_collected"]:
        return "暂未收到邻井风险数据。"
    if not payload["window_applied"]:
        return None
    risks = payload["risks"]
    range_m = payload["range_m"]
    total = payload["total_matched"]
    if not total:
        return f"已收到的记录中，前方 {range_m:g} 米内没有匹配的邻井风险点。"
    answer = f"前方 {range_m:g} 米内有 {total} 个已收集的邻井风险点。"
    if payload["truncated"]:
        answer += f"本次展示 {len(risks)} 个。"
    if risks:
        answer += _format_risk_items(risks).rstrip("。") + "。"
    return answer


def _format_formation_risk_answer(payload: dict[str, Any]) -> str:
    formation = payload["formation"]
    if formation is None:
        return payload["message"]
    parts = [f"当前地层是{formation}。"]
    if not payload["total_collected"]:
        return parts[0] + "暂未收到本井对应的邻井风险数据。"
    if total := payload["total_matched"]:
        parts.append(f"已收到的邻井风险中，有 {total} 条详情明确提到该地层。")
        risks = payload["risks"]
        if payload["truncated"]:
            parts.append(f"本次展示 {len(risks)} 条。")
        if risks:
            parts.append(_format_risk_items(risks).rstrip("。") + "。")
    else:
        parts.append("已收到的邻井风险中，暂未查到详情明确提到该地层的记录。")
    if count := payload["unclassified_count"]:
        parts.append(f"另有 {count} 条风险无法单凭详情确认层位。")
    return "".join(parts)


def _format_model_answer(
    payload: dict[str, Any], wanted: set[str], *, require_all: bool
) -> str | None:
    models = [
        item
        for item in payload.get("models") or []
        if item.get("model") in wanted and item.get("model_msg")
    ]
    returned = {item["model"] for item in models}
    if not models or (require_all and returned != wanted):
        return None
    messages = [f"{item.get('label') or item['model']}：{item['model_msg']}" for item in models]
    missing = [label for key, _, label in MODEL_QUERY_TOPICS if key in wanted - returned]
    if missing:
        messages.append(f"{'、'.join(missing)}模型的结果当前不可用")
    return "；".join(messages)


def query_expert_commands(
    cache: Any,
    *,
    topic_well: str | None,
    today_only: bool,
    well: str,
    broker_connected: bool,
    requested_well: str = "",
) -> dict[str, Any]:
    """Select verified expert commands for both the agent and the fast route."""
    if not broker_connected:
        return _disconnected_payload()
    if topic_well == "":
        topic_well = topic_well_scope(cache.keys())
    if topic_well is None:
        return ambiguous_well()
    empty = {"status": "empty", "message": "暂未收到本井的专家指令。"}
    if not topic_well:
        return empty
    topic = f"{mqtt_defaults.PREFIX}/commandEISC/{topic_well}/down"
    snapshot = json.loads(cache.snapshot(keys=[topic]))
    entries = snapshot.get("entries") or []
    if not entries:
        return empty
    payload = entries[0].get("payload")
    if not isinstance(payload, dict):
        return empty
    commands = payload.get("commandList")
    if not isinstance(commands, list):
        return empty
    candidates = [row for row in commands if isinstance(row, dict) and row.get("describe")]
    identity = _current_well_identity(cache, topic_well, well)
    if not identity.covers(requested_well):
        return _well_mismatch()
    rows = [row for row in candidates if identity.matches(row)]
    if not rows:
        if candidates and (identity.well_id or identity.names - {normalize_well(well)}):
            return {"status": "empty", "message": "已收到专家指令，但无法确认指令归属当前井。"}
        return empty
    today = datetime.now().date().isoformat()
    today_rows = [row for row in rows if str(row.get("createDate") or "").startswith(today)]
    if today_only and today_rows:
        parts = [
            f"{index}. {row['describe']}（发送时间 {row.get('createDate') or '未提供'}）"
            for index, row in enumerate(today_rows, 1)
        ]
        return {
            "status": "ok",
            "answer": f"今天的专家指令有 {len(today_rows)} 条：" + "；".join(parts),
        }
    latest_rows = [row for row in rows if type(row.get("rowId")) is int and row["rowId"] == 1]
    if len(latest_rows) != 1:
        prefix = "已收到的记录中暂未查到今天的指令。" if today_only else ""
        return {"status": "empty", "message": prefix + "现有记录无法确认最新一条专家指令。"}
    latest = latest_rows[0]
    prefix = "已收到的记录中暂未查到今天的指令。最新一条：" if today_only else "最新一条："
    answer = f"{prefix}{latest['describe']}（发送时间 {latest.get('createDate') or '未提供'}）。"
    return {"status": "ok", "answer": answer}


def mqtt_route(
    cache: Any,
    *,
    question: str,
    topic_rig: str,
    topic_well: str | None,
    broker_connected: bool,
    collector: Any | None = None,
    max_bytes: int = mqtt_defaults.QUERY_MAX_BYTES,
    max_items: int = mqtt_defaults.QUERY_MAX_ITEMS,
) -> dict[str, Any]:
    """Route one question to the deterministic MQTT fast path when confident."""
    normalized = well_query_text(question.strip())
    if not normalized:
        return _fast_miss("empty_question")
    # Field names follow the live payload, so the plan and the answer always
    # describe the same structure.
    _topic, _entry, payload = realtime_snapshot(cache, topic_rig)
    fields = derive_fields(payload)
    reported_well = str(payload.get("井号") or "").strip()
    if topic_well == "":
        topic_well = topic_well_scope(cache.keys())
    expert_command = _expert_command_question(normalized)
    current_aliases = (
        _current_well_identity(cache, topic_well, reported_well).names
        if expert_command and broker_connected and topic_well
        else frozenset()
    )
    plan = resolve_sources(
        normalized,
        current_well=reported_well,
        current_aliases=current_aliases,
        attributes=tuple(request_fields(normalized, fields)),
        design_attributes=tuple(design_fields(normalized, fields)),
        recommendation_fields=recommendation_labels(fields),
    )
    plan_json = plan_payload(plan)
    requested_well = plan.well if plan.explicit_well else ""
    has_field = bool(plan.attributes)
    attributes = set(plan.attributes)

    def uncovered(*served: str) -> bool:
        """Return whether the question also asks for values this branch never answers."""
        return any(label not in served for label in attributes)

    def reply(tool: str, answer: str) -> dict[str, Any]:
        return {"status": "ok", "tool": tool, "answer": answer, "plan": plan_json}

    def miss(reason: str, *, skip: bool | None = None) -> dict[str, Any]:
        context, facts = _facts_context(
            cache,
            plan,
            question=normalized,
            topic_rig=topic_rig,
            topic_well=topic_well,
            broker_connected=broker_connected,
            reported_well=reported_well,
        )
        result = _fast_miss(
            reason,
            skip_topic_gate=has_field if skip is None else skip,
            plan=plan,
            context=context,
        )
        if facts:
            result["available_facts"] = facts
        if reason in {"broker_disconnected", "empty", "unavailable"} and (
            well := _daily_depth_well(normalized, plan)
        ):
            result["plan"]["daily_depth_well"] = well
        return result

    # The fast path requires an unambiguous match to the current well.
    if plan.unresolved_well:
        return _fast_miss("unresolved_well", skip_topic_gate=True, plan=plan)
    if plan.uncertain_well_boundary:
        return _fast_miss(
            "uncertain_well_boundary",
            skip_topic_gate=True,
            plan=plan,
            context=(
                "井名附近的文字可能属于井名，也可能属于问句。"
                "请结合原话确定完整的登记井名后查询。"
                "仍无法确定所问井时，再请用户确认。"
            ),
        )
    if plan.other_well:
        reported = _value(payload, ("井号",)) if broker_connected else None
        context = ""
        if reported:
            if normalize_well(str(reported)) == normalize_well(plan.well):
                context = f"[钻机实时数据] 上报井号为{reported}。"
            else:
                context = "[钻机实时数据] 上报井号与所问井不符。"
        result = _fast_miss("other_well", skip_topic_gate=True, plan=plan, context=context)
        if (well := _daily_depth_well(normalized, plan)) and (
            not reported or normalize_well(str(reported)) != normalize_well(well)
        ):
            result["plan"]["daily_depth_well"] = well
        return result
    if _unknown_value_subject(normalized, fields, plan.well if plan.explicit_well else ""):
        return _fast_miss("unknown_words", skip_topic_gate=True, plan=plan)
    # Design documents, rules and principles are text, not live values.
    if plan.document:
        return miss("document", skip=True)

    time_text = normalized.replace("刚才", "") if expert_command else normalized
    if _NONCURRENT_SCOPE.search(time_text):
        domain = has_field or expert_command or "邻井" in normalized or "风险点" in normalized
        return miss("time_scope", skip=domain)

    if expert_command:
        if uncovered() or uncovered_terms(
            normalized,
            plan.well if plan.explicit_well else "",
            "井" if plan.explicit_well else "",
            "专家指令",
            "指令",
            "播报",
            "最新一条",
            "上一条",
            "那条",
            "是什么",
        ):
            return miss("mixed_intent", skip=True)
        result = query_expert_commands(
            cache,
            topic_well=topic_well,
            today_only="今天" in normalized,
            well=reported_well,
            broker_connected=broker_connected,
            requested_well=requested_well,
        )
        if result["status"] == "well_mismatch":
            return miss(result["status"], skip=True)
        return reply("mqtt_expert_commands", result.get("answer") or result["message"])

    formation_risk = _FORMATION_TERM in normalized and "风险" in normalized
    complex_intent = any(token in normalized for token in ANALYTIC_MARKERS)
    if complex_intent:
        # A model label already proves the question is domain work, so the gate
        # adds its latency without adding information.
        domain = (
            has_field
            or formation_risk
            or "专家指令" in normalized
            or any(label in normalized for _key, _segment, label in MODEL_QUERY_TOPICS)
        )
        return miss("complex_intent", skip=domain)

    if formation_risk:
        if uncovered() or not _FORMATION_RISK_QUESTION.fullmatch(normalized):
            return miss("mixed_intent", skip=True)
        if collector is None:
            return miss("empty", skip=True)
        if not broker_connected:
            return miss("broker_disconnected", skip=True)
        if topic_well is None:
            return reply("mqtt_risk", ambiguous_well()["message"])
        result = query_formation_risks(
            cache,
            collector,
            topic_well=topic_well,
            broker_connected=broker_connected,
            max_bytes=max_bytes,
            max_items=max_items,
        )
        return reply("mqtt_risk", _format_formation_risk_answer(result))

    nearby = "邻井" in normalized
    if nearby and "风险" not in normalized:
        return miss("unknown_words", skip=True)

    if collector is not None and ("风险点" in normalized or (nearby and "风险" in normalized)):
        ranges = _RISK_RANGE.findall(normalized)
        risk_text = _RISK_RANGE.sub("", normalized)
        if (
            uncovered()
            or len(ranges) > 1
            or uncovered_terms(
                risk_text,
                plan.well if plan.explicit_well else "",
                "邻井",
                "风险点",
                "风险",
                "附近",
                "前方",
                "哪些",
                "所有",
                "全部",
                "列出",
            )
        ):
            return miss("mixed_intent", skip=True)
        if not broker_connected:
            return miss("broker_disconnected", skip=True)
        if topic_well is None:
            return reply("mqtt_risk", ambiguous_well()["message"])
        if requested_well and not _current_well_identity(cache, topic_well, "").covers(
            requested_well
        ):
            return miss("well_mismatch", skip=True)
        raw_range = ranges[0].translate(str.maketrans("－−＋", "--+")) if ranges else ""
        range_m = float(re.sub(r"\s+", "", raw_range)) if raw_range else None
        if not valid_risk_range(range_m):
            return miss("invalid_range", skip=True)
        payload = query_alarms(
            collector,
            cache,
            range_m=range_m,
            topic_rig=topic_rig,
            broker_connected=broker_connected,
            max_bytes=max_bytes,
            max_items=max_items,
            topic_well=topic_well,
        )
        answer = _format_risk_answer(payload)
        if answer is not None:
            return reply("mqtt_risk", answer)
        return miss("empty", skip=True)

    model_wanted = {key for key, _, label in MODEL_QUERY_TOPICS if label in normalized}
    risk_summary = not model_wanted and "当前风险情况" in normalized
    if risk_summary:
        model_wanted = set(_RISK_MODEL_LABELS)
    if model_wanted:
        if not any(word in normalized for word in MODEL_STATUS_WORDS):
            return _fast_miss(
                "knowledge",
                skip_topic_gate=True,
                plan=replace(plan, document=True),
            )
        if uncovered() or uncovered_terms(
            normalized,
            plan.well if plan.explicit_well else "",
            *MODEL_STATUS_WORDS,
            *(label for key, _segment, label in MODEL_QUERY_TOPICS if key in model_wanted),
            "模型",
            "井段",
            "建议",
            "参数",
        ):
            return miss("mixed_intent", skip=True)
        if topic_well is None and broker_connected:
            return reply("mqtt_model", ambiguous_well()["message"])
        payload = query_models(
            cache,
            topic_well=topic_well or "",
            broker_connected=broker_connected,
            max_bytes=max_bytes,
            well=plan.well,
            requested=model_wanted,
            requested_well=requested_well,
        )
        if payload["status"] == "well_mismatch":
            return miss(payload["status"], skip=True)
        answer = _format_model_answer(payload, model_wanted, require_all=not risk_summary)
        if answer is not None:
            return reply("mqtt_model", answer)
        if not broker_connected:
            return miss("broker_disconnected", skip=True)
        return miss("empty", skip=True)

    if f"{mqtt_defaults.PREFIX}/" in normalized:
        return miss("exact_topic", skip=True)

    # A value question is answered only when every Chinese word in it is
    # accounted for. Anything left names something this layer cannot place
    # (a design caliber, a rule, another subject), so the Agent decides.
    unknown = unknown_text(
        normalized, _known_terms(fields, plan.well if plan.explicit_well else "")
    )
    if unknown:
        return miss("unknown_words", skip=has_field)

    if plan.caliber == "design":
        if "design" not in plan.sources or not _units_match(normalized, {"m"}, unknown):
            return miss("design_scope", skip=True)
        if uncovered():
            return miss("mixed_intent", skip=True)
        if topic_well is None and broker_connected:
            return reply("mqtt_design", ambiguous_well()["message"])
        if not topic_well:
            return miss("empty", skip=True)
        payload = query_design_depth(
            cache,
            topic_well=topic_well,
            well=reported_well,
            broker_connected=broker_connected,
            requested_well=requested_well,
        )
        if payload.get("status") == "ok":
            depth = format_number(payload["design_depth_m"])
            return reply("mqtt_design", f"设计井深 {depth} 米。")
        return miss(str(payload.get("status") or "empty"), skip=True)

    if not any(token in normalized for token in QUERY_INTENT_MARKERS):
        return miss("no_query_intent")
    if not broker_connected:
        return miss("broker_disconnected")

    if plan.caliber == "recommend":
        if any(token in normalized for token in CURRENT_TIME_MARKERS):
            return miss("mixed_intent")
        if "model_ROP" not in plan.sources:
            return miss("mixed_intent")
        if topic_well is None:
            return reply("mqtt_recommendation", ambiguous_well()["message"])
        payload = query_recommendation(
            cache,
            topic_well=topic_well,
            well=reported_well,
            broker_connected=broker_connected,
            requested_well=requested_well,
        )
        if payload.get("status") != "ok":
            return miss(str(payload.get("status") or "unavailable"), skip=True)
        answer = _format_recommendation(payload, normalized)
        if answer is None:
            return miss("empty", skip=True)
        return reply("mqtt_recommendation", answer)

    payload = query_latest(
        cache, question=normalized, topic_rig=topic_rig, broker_connected=broker_connected
    )
    if payload.get("status") != "ok" or payload.get("recommendation_requested"):
        return miss(str(payload.get("status") or "unroutable"))
    answer = _format_current(payload)
    if answer is None:
        return miss("empty")
    return reply("mqtt_current", answer)


def mqtt_tools(
    *,
    max_bytes: int = mqtt_defaults.QUERY_MAX_BYTES,
    max_items: int = mqtt_defaults.QUERY_MAX_ITEMS,
) -> list[dict[str, Any]]:
    """Build MCP tools for realtime values, model results and exact Topics."""
    return [
        {
            "name": "mqtt_current",
            "description": (
                "用自然语言读取最新 MQTT 实时钻井参数（钻压、转速、扭矩、气测、井深、"
                "垂深、钻头垂深、入口/出口密度、井号、泵压、排量、钻速等）。"
                "只返回当前值，不返回设计井深、完钻井深等设计值；点名查询时仅返回上报井号与所问井匹配的数据。"
                "每个值带 text（数值加单位的中文读法），播报时直接读 text，不要自己拼单位。"
                "推荐钻压/转速请使用 mqtt_recommendation；只问推荐值时不要调用本工具。"
                "每个用户问题最多调用一次。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "用户原始问题。"},
                },
                "required": ["question"],
                "additionalProperties": False,
            },
        },
        {
            "name": "mqtt_recommendation",
            "description": (
                "读取 model_ROP 最新推荐钻压和转速，不返回当前实时值。"
                "只问推荐值时只调用本工具，不要同时调用 mqtt_current；"
                "没有 model_ROP 数据时返回 unavailable/empty，不要用当前钻压/转速代替推荐值。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
        {
            "name": "mqtt_risk",
            "description": (
                "查询后端已收到并去重的邻井风险。查询当前地层时设 current_formation=true，"
                "按同井 geology 的当前层位与风险详情中提到的地层名匹配。"
                f"其余查询按当前钻头深度筛选向前 range_m 米，默认 {RISK_DEFAULT_RANGE_M:g} 米。"
                "total_collected 为已收集条数，total_matched 为筛选后条数。结果可能截断。"
                "没有当前钻头深度时 window_applied=false。alarm Topic 仅用于回答用户提问。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "current_formation": {
                        "type": "boolean",
                        "description": "查询当前地层的邻井风险。为 true 时省略 range_m。",
                    },
                    "range_m": {
                        "type": "number",
                        "minimum": RISK_MIN_RANGE_M,
                        "maximum": RISK_MAX_RANGE_M,
                        "description": f"向前深度范围（米），省略时用 {RISK_DEFAULT_RANGE_M:g}。",
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "mqtt_model",
            "description": (
                "读取井漏、溢流、卡钻、工况和 MSE 模型的最新结果。"
                "汇总当前风险情况时使用 risk=true 的结果，并说明 missing_risk_models 中所缺的风险模型。"
                "只读取顶层 modelMsg、modelLevel、modelMsgTime；工况模型的消息取 workStatus，时间取 modelMsgTime 或数据时间。risk 表示该模型属于后端警告 Topic。"
                "modelData 是模型私有结构，不解析也不返回。"
                "active_alarm 只在 risk=true 的模型在线且原始整数 modelLevel > 0 时为 true；"
                "offline 表示 modelMsg 以“模型离线”开头。不要用 mqtt_topic 查询模型结果。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
        {
            "name": "mqtt_expert_commands",
            "description": (
                "读取当前井的专家指令。today_only 为 true 时查询今天的指令，无今日记录时附最新一条。"
                "省略参数时查询最新一条。按 answer 播报，或说明 message 里的数据状态。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "today_only": {"type": "boolean", "description": "查询今天的专家指令。"},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "mqtt_topic",
            "description": (
                "读取受 backend 采集范围授权的 MQTT Topic 最新 JSON 状态。Topic 必须是完整路径，"
                "请按保存的 Topic 路径填写。每个 Topic 只返回最新值，不代表历史消息；缺少报文时说明暂无数据。"
                "没有匹配到任何 Topic 时，响应中的 allowed_topics 是可查询的完整路径，按它重试。"
                f"单次最多 {max_items} 个 Topic、约 {max_bytes // 1024} KiB。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "topics": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "minItems": 1,
                        "maxItems": max_items,
                        "description": "要查询的完整 MQTT Topic 列表，请填写完整路径。",
                    },
                },
                "required": ["topics"],
                "additionalProperties": False,
            },
        },
    ]

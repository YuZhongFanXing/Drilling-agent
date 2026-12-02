"""MQTT field names, units, and Topic-specific aliases.

A realtime payload key concatenates a Chinese name and a protocol unit without a
separator (``钻压kN``, ``转盘转速RPM``). This module recovers the name by
stripping the longest declared unit suffix that ends on a token boundary, and
carries the display form of that unit in the same table, so recognition and
display cannot drift apart. The voice layer reads the display form aloud.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path


def load_term_defaults(path: Path, topic_ids: Collection[str]) -> dict[str, dict[str, list[str]]]:
    """Load confirmed aliases by manifest Topic identifier and original payload key."""
    groups = json.loads(path.read_text(encoding="utf-8"))["defaults"]
    if not isinstance(groups, dict):
        raise ValueError(f"{path}: defaults must group aliases by Topic identifier")
    for topic, fields in groups.items():
        if topic not in topic_ids:
            raise ValueError(f"{path}: unknown Topic identifier {topic!r}")
        if not isinstance(fields, dict):
            raise ValueError(f"{path}: Topic {topic!r} must group aliases by payload key")
        seen: set[str] = set()
        for field, terms in fields.items():
            if not isinstance(terms, list) or any(
                not isinstance(term, str) or not term for term in terms
            ):
                raise ValueError(f"{path}: invalid aliases for {topic}.{field}")
            for term in terms:
                if term in seen:
                    raise ValueError(f"{path}: duplicate alias {term!r} in Topic {topic!r}")
                seen.add(term)
    return groups


# Suffix -> spoken template; ``{v}`` is the formatted value. The keys are the
# unit vocabulary of the protocol, so they are declared, not derived: without a
# known suffix there is no way to tell where a key's name ends.
UNITS: dict[str, str] = {
    "百分比": "{v}%",
    "strpmin": "{v} str/min",
    "minpm": "{v} min/m",
    "mpHr": "{v} m/h",
    "m_3": "{v} m³",
    "gpcm_3": "{v} g/cm³",
    "mspcm": "{v} mS/cm",
    "degC": "{v} °C",
    "lpmin": "{v} L/min",
    "mpmin": "{v} m/min",
    "kppm": "{v} kppm",
    "ppm": "{v} ppm",
    "KN·m": "{v} kN·m",
    "RPM": "{v} RPM",
    "MPa": "{v} MPa",
    "Hour": "{v} h",
    "day": "{v} day",
    "min": "{v} min",
    "str": "{v} str",
    "kN": "{v} kN",
    "m": "{v} m",
}


# Longest first so ``mpHr`` wins over ``m``. Equal-length suffixes cannot both
# match one key, so sorting by length alone is sufficient.
_ORDERED = tuple(sorted(UNITS, key=len, reverse=True))

# A suffix only ends a key when what precedes it ends a word; otherwise the
# match is inside a longer ASCII token (``转速rpm`` is not ``转速rp`` + metre).
_BOUNDARY = re.compile(r"[\u4e00-\u9fff0-9]$")


def split_key(raw: str) -> tuple[str, str] | None:
    """Return ``(label, suffix)`` for one payload key, or None when no suffix ends it.

    Args:
        raw: Payload key exactly as the broker sends it.
    """
    for suffix in _ORDERED:
        if not raw.endswith(suffix) or len(raw) <= len(suffix):
            continue
        label = raw[: -len(suffix)]
        if _BOUNDARY.search(label):
            return label, suffix
    return None


def format_number(value: object) -> str:
    """Return a number as written: integers as-is, floats with at most 3 decimals."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        places = 6 if 0 < abs(value) < 0.001 else 3
        text = f"{value:.{places}f}".rstrip("0").rstrip(".")
        return text or "0"
    return str(value)


def render(value: object, suffix: str) -> str:
    """Return the display form of one value with its unit, e.g. ``120.5 kN``."""
    template = UNITS.get(suffix)
    if template is None:
        return format_number(value)
    return template.format(v=format_number(value))


@dataclass(frozen=True)
class Field:
    """One recognized realtime field.

    Parameters:
        label: Chinese name the question is matched against.
        raws: Payload keys that carry this label; the first one with a value wins.
        suffix: Unit suffix that was stripped, or an empty string when the key
            has no unit.
    """

    label: str
    raws: tuple[str, ...]
    suffix: str


def _derive(payload: dict) -> dict[str, Field]:
    raws: dict[str, list[str]] = {}
    suffixes: dict[str, str] = {}
    for raw in payload:
        split = split_key(raw)
        label, suffix = split if split is not None else (raw, "")
        raws.setdefault(label, []).append(raw)
        suffixes.setdefault(label, suffix)
    return {
        label: Field(label=label, raws=tuple(keys), suffix=suffixes[label])
        for label, keys in raws.items()
    }


# Field sets change only when the payload's key set changes, so one entry per
# structure is enough; the cap keeps a misbehaving broker from growing it.
_CACHE: dict[tuple[str, ...], dict[str, Field]] = {}
_CACHE_LIMIT = 8


def derive_fields(payload: dict) -> dict[str, Field]:
    """Return ``label -> Field`` for one payload, recomputing only on key changes.

    Args:
        payload: Latest realtime payload; values do not affect the result.
    """
    key = tuple(payload)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.pop(next(iter(_CACHE)))
    fields = _CACHE[key] = _derive(payload)
    return fields

"""Public lexicon interfaces and result re-exports."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asr_corrector.models import Change, CorrectionResult, EntityMatch

__all__ = ["Change", "CorrectionResult", "EntityMatch", "Lexicon", "load_lexicon"]


@dataclass(frozen=True)
class Lexicon:
    terms: tuple[str, ...]
    metadata: dict[str, Any]


def load_lexicon(path: str | Path) -> Lexicon:
    source = Path(path)
    if source.suffix.lower() == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return Lexicon(tuple(str(k) for k in payload), dict(payload))
        if isinstance(payload, list) and all(isinstance(item, str) for item in payload):
            return Lexicon(tuple(payload), {})
        raise ValueError(f"JSON 词表必须是对象或字符串数组: {source}")
    terms = tuple(
        line.strip() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()
    )
    return Lexicon(terms, {})

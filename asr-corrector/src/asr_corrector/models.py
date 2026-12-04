"""Result objects shared by correction backends and the unified pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Change:
    source: str
    target: str
    score: float
    start: int | None = None
    end: int | None = None
    kind: str = "term"
    margin: float | None = None
    stage: str = "phoneme"
    original_start: int | None = None
    original_end: int | None = None


@dataclass(frozen=True)
class EntityMatch:
    """A canonical entity found in an ASR transcript."""

    source: str
    entity: str
    score: float
    start: int
    end: int
    exact: bool = False
    metadata: object = None


@dataclass(frozen=True)
class CorrectionResult:
    """Corrected text plus every replacement, candidate, and entity record."""

    text: str
    changes: tuple[Change, ...] = ()
    similars: tuple[Change, ...] = ()
    entities: tuple[EntityMatch, ...] = ()
    indexed: tuple[Change, ...] | None = None


@dataclass(frozen=True)
class Candidate:
    """A positioned, domain-neutral candidate before overlap selection."""

    source: str
    target: str
    score: float
    start: int
    end: int
    exact: bool = False
    kind: str = "term"

    def entity_match(self) -> EntityMatch:
        return EntityMatch(self.source, self.target, self.score, self.start, self.end, self.exact)

    def change(self) -> Change:
        return Change(self.source, self.target, self.score, self.start, self.end, self.kind)

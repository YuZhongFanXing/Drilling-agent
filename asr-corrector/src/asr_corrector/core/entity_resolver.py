"""Extract and resolve named entities from an ASR transcript."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, replace
from pathlib import Path

from asr_corrector.adapters.phoneme_hotword import (
    LENGTH_FALLBACK_THRESHOLD,
    LENGTH_THRESHOLDS,
    PhonemeHotwordCorrector,
)
from asr_corrector.api import load_lexicon
from asr_corrector.core.analysis import analyze
from asr_corrector.core.match_selection import select_matches
from asr_corrector.core.text_normalization import normalize_for_match
from asr_corrector.models import Candidate, CorrectionResult, EntityMatch


def _hotword_entries(
    entities: Iterable[str], aliases: Mapping[str, Iterable[str]] | None = None
) -> list[str]:
    """Build matcher entries while preserving canonical entity targets."""
    aliases = aliases or {}
    entries = []
    for entity in sorted(entities):
        variants = [entity, *(str(alias).strip() for alias in aliases.get(entity, ()))]
        entries.append(" | ".join(dict.fromkeys(v for v in variants if v)))
    return entries


class EntityResolver:
    """Find canonical entities without rewriting the surrounding sentence."""

    def __init__(
        self,
        entities: Iterable[str],
        *,
        additional_hotwords: Iterable[str] | None = None,
        aliases: Mapping[str, Iterable[str]] | None = None,
        threshold: float = 0.85,
        similar_threshold: float | None = None,
        length_thresholds: dict[int, float] | None = None,
        default_threshold: float | None = None,
        match_normalizer: Callable[[str], str] | None = None,
        ignore_spaces: bool = False,
        term_bonuses: Mapping[str, float] | None = None,
    ) -> None:
        if aliases is not None:
            for entity, values in aliases.items():
                if isinstance(values, str) or not isinstance(values, Iterable):
                    raise TypeError(
                        f"aliases for {entity!r} must be an iterable of strings, "
                        "not a single string"
                    )
        names = {str(name).strip() for name in entities if str(name).strip()}
        self.entities = frozenset(names)
        extras = {str(word).strip() for word in (additional_hotwords or ()) if str(word).strip()}
        self.additional_hotwords = frozenset(extras - self.entities)
        self.entries = self.entities | self.additional_hotwords
        self._match_normalizer = match_normalizer
        self._ignore_spaces = ignore_spaces
        self._normalized_entries: dict[str, str] | None = None
        if match_normalizer is not None or ignore_spaces:
            normalized: dict[str, str] = {}
            collisions: dict[str, list[str]] = {}
            for entity in sorted(self.entries):
                key = self._match_key(entity)
                if not key:
                    raise ValueError("normalized match keys must not be empty")
                if key in normalized:
                    collisions.setdefault(key, [normalized[key]]).append(entity)
                    continue
                normalized[key] = entity
            if collisions:
                details = "; ".join(
                    f"{key!r}: {', '.join(entities)}"
                    for key, entities in sorted(collisions.items())
                )
                raise ValueError(
                    "match keys are not unique after normalization: "
                    f"{details}; resolve duplicate spellings in the lexicon first"
                )
            self._normalized_entries = normalized
        hotwords = _hotword_entries(self.entities, aliases) + sorted(self.additional_hotwords)
        self._corrector = PhonemeHotwordCorrector(
            hotwords,
            threshold=threshold,
            length_thresholds=length_thresholds,
            default_threshold=default_threshold,
            similar_threshold=similar_threshold,
            allow_aliases=True,
            term_bonuses=term_bonuses,
        )

    @classmethod
    def from_file(cls, path: str | Path, **kwargs) -> EntityResolver:
        return cls(load_lexicon(path).terms, **kwargs)

    @staticmethod
    def _is_candidate_source(source: str, *, exact: bool) -> bool:
        if exact:
            return True
        value = source.strip()
        # Single-character fuzzy entity inputs need an ASCII letter or digit.
        return len(value) >= 2 or any(ch.isascii() and ch.isalnum() for ch in value)

    def _match_key(self, text: str) -> str:
        if self._match_normalizer is not None:
            text = self._match_normalizer(text)
        if self._ignore_spaces:
            text = text.replace(" ", "").replace("\u3000", "")
        return text

    def _exact_candidates(self, text: str) -> list[Candidate]:
        # Plain str.find avoids recompiling thousands of patterns per request:
        # a large lexicon exceeds the re cache, and re.finditer costs ~100 ms
        # per call at 4k entities while str.find stays below 1 ms.
        positions: list[int] | None = None
        if self._normalized_entries is None:
            search_text = text
            entities: Iterable[tuple[str, str]] = ((name, name) for name in self.entries)
        else:
            search_text = self._match_normalizer(text) if self._match_normalizer else text
            if len(search_text) != len(text):
                raise ValueError("match_normalizer must preserve character count")
            if self._ignore_spaces:
                positions = [
                    index for index, char in enumerate(search_text) if char not in " \u3000"
                ]
                search_text = "".join(search_text[index] for index in positions)
            entities = self._normalized_entries.items()
        candidates = []
        for key, target in entities:
            kind = "entity" if target in self.entities else "term"
            position = search_text.find(key)
            while position >= 0:
                end = position + len(key)
                if positions is None:
                    start, source_end = position, end
                else:
                    start = positions[position]
                    source_end = positions[end - 1] + 1
                candidates.append(
                    Candidate(
                        source=text[start:source_end],
                        target=target,
                        score=1.0,
                        start=start,
                        end=source_end,
                        exact=True,
                        kind=kind,
                    )
                )
                position = search_text.find(key, position + 1)
        return candidates

    def correct(
        self,
        text: str,
        candidate_filter: Callable[[str, EntityMatch], bool] | None = None,
        *,
        apply: bool = True,
    ) -> CorrectionResult:
        """Analyze every entry once; apply replacements when *apply* is true."""
        phonetic, similars = self._corrector.candidates(text)
        candidates = [
            replace(c, kind="entity" if c.target in self.entities else "term") for c in phonetic
        ]
        candidates.extend(self._exact_candidates(text))
        if candidate_filter is not None:
            candidates = list(dict.fromkeys(candidates))
        candidates = [
            c
            for c in candidates
            if c.kind != "entity"
            or (
                self._is_candidate_source(c.source, exact=c.exact)
                and (candidate_filter is None or candidate_filter(text, c.entity_match()))
            )
        ]
        similars = tuple(
            replace(c, kind="entity" if c.target in self.entities else "term") for c in similars
        )
        return analyze(text, candidates, similars, apply=apply)

    def resolve(
        self,
        text: str,
        candidate_filter: Callable[[str, EntityMatch], bool] | None = None,
    ) -> list[EntityMatch]:
        """Return canonical entities without rewriting the text."""
        if not text or not self.entities:
            return []
        return list(self.correct(text, candidate_filter=candidate_filter, apply=False).entities)

    def resolve_exact(self, text: str) -> list[EntityMatch]:
        """Return exact canonical entities only, without the phonetic pass."""
        if not text or not self.entities:
            return []
        return [
            c.entity_match()
            for c in select_matches([c for c in self._exact_candidates(text) if c.kind == "entity"])
        ]

    def resolve_dicts(
        self,
        text: str,
        candidate_filter: Callable[[str, EntityMatch], bool] | None = None,
    ) -> list[dict[str, object]]:
        return [asdict(match) for match in self.resolve(text, candidate_filter)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="ASR transcript")
    source.add_argument("--input", type=Path, help="UTF-8 transcript file")
    parser.add_argument("--lexicon", type=Path, required=True)
    parser.add_argument(
        "--additional-lexicon",
        type=Path,
        action="append",
        default=[],
        help="Additional hotwords that may compete during matching but are never returned",
    )
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--length-thresholds", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize full-width forms and Roman numerals Ⅰ-Ⅸ before matching",
    )
    parser.add_argument(
        "--ignore-spaces",
        action="store_true",
        help="Ignore spaces in entities and input while matching",
    )
    parser.add_argument(
        "--with-metadata",
        action="store_true",
        help="Attach the lexicon value for each matched entity",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    text = args.text if args.text is not None else args.input.read_text(encoding="utf-8")
    additional_hotwords = [
        word
        for path in args.additional_lexicon
        for word in path.read_text(encoding="utf-8").splitlines()
    ]
    threshold_options = (
        {
            "length_thresholds": LENGTH_THRESHOLDS,
            "default_threshold": LENGTH_FALLBACK_THRESHOLD,
        }
        if args.length_thresholds
        else {}
    )
    lexicon = load_lexicon(args.lexicon)
    resolver = EntityResolver(
        lexicon.terms,
        additional_hotwords=additional_hotwords,
        threshold=args.threshold,
        match_normalizer=normalize_for_match if args.normalize else None,
        ignore_spaces=args.ignore_spaces,
        **threshold_options,
    )
    matches = resolver.resolve_dicts(text)
    if args.with_metadata:
        for match in matches:
            match["metadata"] = lexicon.metadata.get(str(match["entity"]))
    payload = {"text": text, "entities": matches}
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()

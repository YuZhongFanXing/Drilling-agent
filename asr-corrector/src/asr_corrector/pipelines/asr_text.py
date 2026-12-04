"""End-to-end ASR correction with one lexicon and one matcher."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from asr_corrector.api import load_lexicon
from asr_corrector.cli.common import length_options
from asr_corrector.core.analysis import map_stage_changes, output_spans, source_map
from asr_corrector.core.entity_resolver import EntityResolver
from asr_corrector.core.indexed_corrector import IndexedCorrector
from asr_corrector.core.term_list import parse_terms
from asr_corrector.core.text_normalization import normalize_for_match
from asr_corrector.models import Change, CorrectionResult, EntityMatch


class AsrTextPipeline:
    """Correct every lexicon entry in one pass, then optionally run C6."""

    def __init__(
        self,
        entity_resolver: EntityResolver,
        metadata: Mapping[str, Any] | None = None,
        second_stage: IndexedCorrector | None = None,
    ) -> None:
        self.entity_resolver = entity_resolver
        self.metadata = dict(metadata or {})
        self.second_stage = second_stage

    @staticmethod
    def _resolver_options(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
        options: dict[str, Any] = {
            "match_normalizer": normalize_for_match,
            "ignore_spaces": True,
        }
        options.update(dict(overrides or {}))
        return options

    @staticmethod
    def _strict_stage(terms, enabled: bool) -> IndexedCorrector | None:
        return IndexedCorrector.from_terms(terms) if enabled and terms else None

    @classmethod
    def from_terms(
        cls,
        term_lexicon: str | Path,
        *,
        resolver_options: Mapping[str, Any] | None = None,
        use_second_stage: bool = True,
    ) -> AsrTextPipeline:
        terms = parse_terms(Path(term_lexicon).read_text(encoding="utf-8"))
        resolver = EntityResolver(
            [],
            additional_hotwords=terms,
            **cls._resolver_options(resolver_options),
        )
        return cls(resolver, {}, cls._strict_stage(terms, use_second_stage))

    @classmethod
    def from_files(
        cls,
        entity_lexicon: str | Path,
        term_lexicon: str | Path,
        *,
        aliases: Mapping[str, list[str]] | None = None,
        resolver_options: Mapping[str, Any] | None = None,
        use_second_stage: bool = True,
    ) -> AsrTextPipeline:
        lexicon = load_lexicon(entity_lexicon)
        terms = parse_terms(Path(term_lexicon).read_text(encoding="utf-8"))
        resolver = EntityResolver(
            lexicon.terms,
            additional_hotwords=terms,
            aliases=aliases,
            **cls._resolver_options(resolver_options),
        )
        return cls(resolver, lexicon.metadata, cls._strict_stage(terms, use_second_stage))

    def entity_dict(self, match: EntityMatch) -> dict[str, object]:
        return {
            "source": match.source,
            "entity": match.entity,
            "metadata": self.metadata.get(match.entity),
            "score": match.score,
            "start": match.start,
            "end": match.end,
            "exact": match.exact,
        }

    def process(
        self,
        text: str,
        *,
        candidate_filter: Callable[[str, EntityMatch], bool] | None = None,
    ) -> CorrectionResult:
        correction = self.entity_resolver.correct(text, candidate_filter=candidate_filter)
        correction = replace(
            correction,
            entities=tuple(
                replace(m, metadata=self.metadata.get(m.entity)) for m in correction.entities
            ),
        )
        if self.second_stage is None:
            return correction
        strict = self.second_stage.correct_result(
            correction.text,
            protected_ranges=output_spans(correction.entities, correction.changes),
        )
        stage_changes = map_stage_changes(strict.changes, source_map(text, correction.changes))
        return CorrectionResult(
            text=strict.text,
            changes=correction.changes + stage_changes,
            similars=correction.similars,
            entities=correction.entities,
            indexed=stage_changes,
        )


def _change_dict(change: Change) -> dict[str, object]:
    payload = asdict(change)
    if payload["margin"] is None:
        payload.pop("margin")
    return payload


def _payload(pipeline: AsrTextPipeline, raw: str, result: CorrectionResult) -> dict[str, object]:
    payload: dict[str, object] = {
        "raw": raw,
        "corrected": result.text,
        "entities": [pipeline.entity_dict(match) for match in result.entities],
        "changes": [_change_dict(change) for change in result.changes],
        "similars": [_change_dict(change) for change in result.similars],
    }
    if result.indexed is not None:
        payload["indexed"] = [_change_dict(change) for change in result.indexed]
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Raw ASR transcript")
    source.add_argument("--input", type=Path, help="UTF-8 transcript file")
    parser.add_argument("--entity-lexicon", type=Path)
    parser.add_argument(
        "--lexicon", "--term-lexicon", dest="term_lexicon", type=Path, required=True
    )
    parser.add_argument("--aliases", type=Path, help="Optional JSON mapping entity to aliases")
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--length-thresholds", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--second-stage",
        choices=["none", "indexed"],
        default="indexed",
        help="Strict homophone stage (C6) outside entity spans",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    text = args.text if args.text is not None else args.input.read_text(encoding="utf-8")
    aliases = json.loads(args.aliases.read_text(encoding="utf-8")) if args.aliases else None
    options: dict[str, Any] = {
        "threshold": args.threshold,
        **length_options(args.threshold, args.length_thresholds),
    }
    if args.entity_lexicon is None:
        pipeline = AsrTextPipeline.from_terms(
            args.term_lexicon,
            resolver_options=options,
            use_second_stage=args.second_stage == "indexed",
        )
    else:
        pipeline = AsrTextPipeline.from_files(
            args.entity_lexicon,
            args.term_lexicon,
            aliases=aliases,
            resolver_options=options,
            use_second_stage=args.second_stage == "indexed",
        )
    payload = _payload(pipeline, text, pipeline.process(text))
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()

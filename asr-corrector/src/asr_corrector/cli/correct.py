"""Correct an ASR transcript with phonetic hotwords."""

import argparse
import json
from pathlib import Path

from asr_corrector.adapters.phoneme_hotword import PhonemeHotwordCorrector
from asr_corrector.cli.common import length_options
from asr_corrector.core.term_list import parse_terms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Original ASR transcript")
    source.add_argument("--input", type=Path, help="UTF-8 transcript file")
    parser.add_argument("--lexicon", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Optional JSON output file")
    parser.add_argument(
        "--backend",
        choices=["phoneme-hotword", "funasr-hotword", "indexed"],
        default="phoneme-hotword",
        help="Correction backend",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.85,
        help="Phonetic replacement threshold (default: 0.85)",
    )
    parser.add_argument(
        "--length-thresholds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use 2-char 0.90 / 3-char 0.86 / 4+-char 0.83 thresholds",
    )
    parser.add_argument(
        "--second-stage",
        choices=["none", "indexed"],
        default="indexed",
        help="Strict homophone stage (C6 / indexed) after the first backend; default indexed",
    )
    parser.add_argument(
        "--funasr-original", action="store_true", help="Use the unmodified FunASR matcher"
    )
    args = parser.parse_args()
    raw = args.text if args.text is not None else args.input.read_text(encoding="utf-8")
    corrector_options = length_options(args.threshold, args.length_thresholds)
    terms = args.lexicon.read_text(encoding="utf-8").splitlines()
    if args.backend == "indexed":
        from asr_corrector.core.indexed_corrector import IndexedCorrector

        corrector = IndexedCorrector.from_terms(parse_terms(terms))
    elif args.backend == "funasr-hotword":
        from asr_corrector.adapters.funasr_hotword import FunAsrHotwordCorrector

        corrector = FunAsrHotwordCorrector(
            terms, threshold=args.threshold, optimized=not args.funasr_original
        )
    else:
        corrector = PhonemeHotwordCorrector(terms, threshold=args.threshold, **corrector_options)
    if args.backend == "indexed":
        corrected, indexed_changes = corrector.correct(raw)
        changes = {"indexed": indexed_changes}
    else:
        corrected, hotword_changes, similars = corrector.correct(raw)
        changes = {"hotword": hotword_changes, "similars": similars}
    if args.second_stage == "indexed" and args.backend != "indexed":
        from asr_corrector.core.indexed_corrector import IndexedCorrector

        strict = IndexedCorrector.from_terms(parse_terms(terms))
        corrected, indexed_changes = strict.correct(corrected)
        changes["indexed"] = indexed_changes
    payload = json.dumps(
        {"raw": raw, "corrected": corrected, "changes": changes}, ensure_ascii=False, indent=2
    )
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()

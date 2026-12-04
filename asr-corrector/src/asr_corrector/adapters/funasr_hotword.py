"""Adapter for FunASR's post-decoding hotword matcher."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from asr_corrector.backends.funasr_matcher import OptimizedFunAsrMatcher
from asr_corrector.core.term_list import parse_terms
from asr_corrector.models import Change, CorrectionResult
from asr_corrector.vendor.funasr.postprocess_hotwords import (
    PostprocessHotwordMatcher,
)


@dataclass(frozen=True)
class FunAsrHotwordChange:
    source: str
    target: str
    score: float


class FunAsrHotwordCorrector:
    """Run FunASR's model-independent text postprocessor on a transcript."""

    def __init__(
        self, hotwords: str | Iterable[str], *, threshold: float = 0.94, optimized: bool = True
    ):
        text = parse_terms(hotwords)
        matcher = OptimizedFunAsrMatcher if optimized else PostprocessHotwordMatcher
        self._matcher = matcher(fuzzy_targets=text, threshold=threshold, enable_fuzzy=True)

    @classmethod
    def from_file(cls, path: str | Path, **kwargs):
        return cls(Path(path).read_text(encoding="utf-8").splitlines(), **kwargs)

    def correct(self, text: str):
        corrected, matches = self._matcher.apply_text(text)
        changes = [
            asdict(FunAsrHotwordChange(m.original, m.replacement, float(m.score))) for m in matches
        ]
        return corrected, changes, []

    def correct_result(self, text: str) -> CorrectionResult:
        corrected, matches = self._matcher.apply_text(text)
        changes = tuple(
            Change(
                source=m.original,
                target=m.replacement,
                score=m.score,
                start=m.start,
                end=m.end,
                stage="funasr",
                original_start=m.start,
                original_end=m.end,
            )
            for m in matches
        )
        return CorrectionResult(text=corrected, changes=changes)

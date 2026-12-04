"""Adapter for pycorrector's dictionary-only ProperCorrector."""

import sys
from pathlib import Path

_VENDOR = Path(__file__).parents[1] / "vendor"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

from pycorrector.proper_corrector import ProperCorrector
from pycorrector.utils.text_utils import is_chinese_string

# The phoneme matcher supplies candidates. Only the upstream pinyin cache is needed here.
_pinyin_scorer = ProperCorrector(proper_name_path=None, stroke_path=None)
_MIN_CHAR_PINYIN_SCORE = 0.5


def supports_pinyin_changes(source: str, target: str) -> bool:
    """Check changed characters in aligned Chinese terms of three or more characters."""
    if len(source) < 3 or len(source) != len(target):
        return True
    if not (is_chinese_string(source) and is_chinese_string(target)):
        return True
    return all(
        _pinyin_scorer.get_char_pinyin_similarity_score(a, b) >= _MIN_CHAR_PINYIN_SCORE
        for a, b in zip(source, target)
        if a != b
    )


class ProperCorrectorAdapter:
    def __init__(self, lexicon: Path, threshold=0.85):
        terms = lexicon.read_text(encoding="utf-8").splitlines()
        terms = [term.strip() for term in terms if term.strip()]
        if not terms:
            raise ValueError("Lexicon must contain at least one term")
        self.max_length = max(map(len, terms))
        self.threshold = threshold
        self.engine = ProperCorrector(proper_name_path=str(lexicon))

    def correct(self, text):
        result = self.engine.correct(
            text,
            min_word_length=2,
            max_word_length=self.max_length,
            sim_threshold=self.threshold,
        )
        changes = [
            {"source": source, "target": target, "start": start, "end": start + len(source)}
            for source, target, start in result["errors"]
        ]
        return result["target"], sorted(changes, key=lambda change: change["start"])

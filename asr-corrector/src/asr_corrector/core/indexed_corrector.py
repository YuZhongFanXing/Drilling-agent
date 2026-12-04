"""C6: literal-filtered protection index and native Top-2 candidate ranking."""

import re
from collections import defaultdict
from itertools import accumulate

from pypinyin.constants import PHRASES_DICT, RE_HANS
from pypinyin.seg import mmseg
from rapidfuzz import fuzz, process

from asr_corrector.core.analysis import apply_changes
from asr_corrector.core.segmented_pinyin import SegmentedPinyinIndex
from asr_corrector.core.spans import normalize_ranges, overlaps_any
from asr_corrector.core.word_boundaries import WordBoundaries
from asr_corrector.models import Change, CorrectionResult


class IndexedCorrector(SegmentedPinyinIndex):
    @classmethod
    def from_terms(cls, terms):
        """Build the C6 stage with its fixed strict-homophone options."""
        return cls(terms, threshold=1.0, margin=0.08, min_chars=2)

    def __init__(self, terms, **kwargs):
        super().__init__(terms, **kwargs)
        self.patterns_by_first = defaultdict(list)
        for term, pattern in zip(self.terms, self.patterns, strict=True):
            self.patterns_by_first[term[0]].append((term, pattern))

        # Native extraction resolves equal scores by insertion order.
        # Reverse each bucket to preserve the baseline's descending term order.
        self.choices = {
            length: {term: self.pinyin[term] for term in reversed(bucket)}
            for length, bucket in self.by_length.items()
        }

    def key(self, text):
        # pypinyin 0.55.0: all-Han fragments need no Han/non-Han splitting.
        # Keep the original phrase segmenter and conversion for polyphones.
        if not RE_HANS.fullmatch(text):
            return super().key(text)
        words = mmseg.seg.cut(text) if PHRASES_DICT else (text,)
        values = []
        for word in words:
            values.extend(self.segment_keys(word))
        return " ".join(values)

    def _rank(self, length, key):
        ranked = process.extract(key, self.choices[length], scorer=fuzz.ratio, limit=2)
        _, score, target = ranked[0]
        second = ranked[1][1] / 100 if len(ranked) > 1 else 0
        return score / 100, target, second

    def _patterns_for(self, text):
        for character in sorted(set(text)):
            for term, pattern in self.patterns_by_first.get(character, ()):
                # Exact literal rejection avoids creating regex iterators for misses.
                # Retain per-term non-overlapping finditer semantics.
                if term in text:
                    yield pattern

    def correct_result(self, text, protected_ranges=()):
        corrected, changes = self.correct(text, protected_ranges)
        return CorrectionResult(
            text=corrected,
            changes=tuple(
                Change(
                    source=item["source"],
                    target=item["target"],
                    score=float(item["score"]),
                    start=item.get("start"),
                    end=item.get("end"),
                    kind="term",
                    margin=item.get("margin"),
                    stage="c6",
                    original_start=item["start"],
                    original_end=item["end"],
                )
                for item in changes
            ),
        )

    def correct(self, text, protected_ranges=()):
        if not re.search(r"[\u4e00-\u9fff]", text):
            return text, []
        ranges = normalize_ranges(protected_ranges)
        boundaries = WordBoundaries(text)
        protected = set()
        protected_spans = []
        for pattern in self._patterns_for(text):
            for m in pattern.finditer(text):
                protected.update(range(m.start(), m.end()))
                protected_spans.append(m.span())
        candidates = []
        lengths = [length for length in self.lengths if length >= self.min_chars]
        for run in re.finditer(r"[\u4e00-\u9fff]+", text):
            run_start, run_end = run.start(), run.end()
            protected_prefix = list(
                accumulate((pos in protected for pos in range(run_start, run_end)), initial=0)
            )
            for start in range(run_start, run_end):
                for length in lengths:
                    end = start + length
                    if end > run_end:
                        break
                    if (
                        protected_prefix[end - run_start] - protected_prefix[start - run_start]
                        == length
                    ):
                        continue
                    # A candidate must contain every protected term it touches.
                    # Partial overlaps can join unrelated words across a boundary.
                    if overlaps_any(start, end, ranges):
                        continue
                    if any(
                        left < end and start < right and not (start <= left and right <= end)
                        for left, right in protected_spans
                    ):
                        continue
                    source = text[start:end]
                    key = self.key(source)
                    if self.threshold == 1.0 and (length, key) not in self.exact:
                        continue
                    score, target, second = self.rank(length, key)
                    # Existing terms keep every character at its original position,
                    # including when a longer candidate contains them.
                    if any(
                        pos in protected and text[pos] != target[pos - start]
                        for pos in range(start, end)
                    ):
                        continue
                    if score >= self.threshold and score - second >= self.margin:
                        if boundaries.blocks(start, end, target):
                            continue
                        candidates.append(
                            {
                                "start": start,
                                "end": end,
                                "source": source,
                                "target": target,
                                "score": score,
                                "margin": score - second,
                            }
                        )
        selected = []
        occupied = set()
        for c in sorted(candidates, key=lambda c: (c["score"], len(c["target"])), reverse=True):
            if any(i in occupied for i in range(c["start"], c["end"])):
                continue
            selected.append(c)
            occupied.update(range(c["start"], c["end"]))
        result = apply_changes(
            text,
            tuple(
                Change(c["source"], c["target"], c["score"], c["start"], c["end"]) for c in selected
            ),
        )
        return result, sorted(selected, key=lambda c: c["start"])

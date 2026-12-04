"""Baseline correction with shared segmented pinyin utilities."""

import re
from itertools import accumulate

from asr_corrector.core.segmented_pinyin import SegmentedPinyinIndex


class StreamlinedCorrector(SegmentedPinyinIndex):
    def correct(self, text):
        if not re.search(r"[\u4e00-\u9fff]", text):
            return text, []
        protected = set()
        for pattern in self.patterns:
            for m in pattern.finditer(text):
                protected.update(range(m.start(), m.end()))
        candidates = []
        for run in re.finditer(r"[\u4e00-\u9fff]+", text):
            run_start = run.start()
            protected_prefix = list(
                accumulate((pos in protected for pos in range(run_start, run.end())), initial=0)
            )
            for start in range(run.start(), run.end()):
                for length in self.lengths:
                    end = start + length
                    if (
                        length < self.min_chars
                        or end > run.end()
                        or protected_prefix[end - run_start] != protected_prefix[start - run_start]
                    ):
                        continue
                    source = text[start:end]
                    key = self.key(source)
                    if self.threshold == 1.0 and (length, key) not in self.exact:
                        continue
                    score, target, second = self.rank(length, key)
                    if score >= self.threshold and score - second >= self.margin:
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
        result = text
        for c in sorted(selected, key=lambda c: c["start"], reverse=True):
            result = result[: c["start"]] + c["target"] + result[c["end"] :]
        return result, sorted(selected, key=lambda c: c["start"])

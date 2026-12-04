"""Baseline correction using shared pinyin indexes."""

import re

from asr_corrector.core.pinyin_index import PinyinIndex


class OptimizedDomainCorrector(PinyinIndex):
    def correct(self, text):
        protected = set()
        for pattern in self.patterns:
            for m in pattern.finditer(text):
                protected.update(range(m.start(), m.end()))
        candidates = []
        for run in re.finditer(r"[\u4e00-\u9fff]+", text):
            for start in range(run.start(), run.end()):
                for length in self.lengths:
                    end = start + length
                    if (
                        length < self.min_chars
                        or end > run.end()
                        or any(i in protected for i in range(start, end))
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

"""FunASR matcher with native batch scoring; upstream remains the reference.

Derived from the MIT-licensed FunASR implementation in vendor/.
"""

from rapidfuzz.process import extract_iter

from asr_corrector.vendor.funasr.postprocess_hotwords import (
    _ASCII_ALNUM,
    _HAN_PATTERN,
    _LATIN_PATTERN,
    _TOKEN_PATTERN,
    HotwordMatch,
    PostprocessHotwordMatcher,
    _select_non_overlapping,
    _to_pinyin_key,
)


class OptimizedFunAsrMatcher(PostprocessHotwordMatcher):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._score_buckets = {}
        if self._length_buckets:
            for window in range(
                max(1, min(self._length_buckets) - 1), max(self._length_buckets) + 2
            ):
                bucket = [
                    entry
                    for length in (window - 1, window, window + 1)
                    for entry in self._length_buckets.get(length, ())
                ]
                groups = {}
                for han in (False, True):
                    for latin in (False, True):
                        eligible = [
                            (t, key)
                            for t, key, th, tl in bucket
                            if not ((latin and not tl) or (han and not th))
                        ]
                        groups[han, latin] = (
                            tuple(t for t, _ in eligible),
                            tuple(key for _, key in eligible),
                        )
                self._score_buckets[window] = groups

    def _apply_fuzzy(self, text: str) -> tuple[str, list[HotwordMatch]]:
        assert self._fuzz is not None
        candidates: list[HotwordMatch] = []

        if not self._length_buckets:
            return text, []

        text_len = len(text)
        for win_len, groups in self._score_buckets.items():
            for start in range(text_len - win_len + 1):
                end = start + win_len
                segment = text[start:end]
                if not segment or not _TOKEN_PATTERN.search(segment):
                    continue
                # Do not split a Latin word or a number: with target "Win11",
                # the window "Win1" inside "Win10" would become "Win110".
                if start > 0 and text[start - 1] in _ASCII_ALNUM and text[start] in _ASCII_ALNUM:
                    continue
                if end < text_len and text[end - 1] in _ASCII_ALNUM and text[end] in _ASCII_ALNUM:
                    continue
                segment_han = bool(_HAN_PATTERN.search(segment))
                segment_latin = bool(_LATIN_PATTERN.search(segment))

                targets, keys = groups[segment_han, segment_latin]
                if not keys:
                    continue
                segment_py = _to_pinyin_key(segment)
                # extract_iter preserves lexicon order, including score ties.
                for target_py, raw_score, idx in extract_iter(
                    segment_py,
                    keys,
                    scorer=self._fuzz.ratio,
                    score_cutoff=max(0.0, self.threshold * 100.0 - 1e-10),
                ):
                    target = targets[idx]
                    if (
                        not segment_latin
                        and segment_py != target_py
                        and _LATIN_PATTERN.search(target)
                    ):
                        continue
                    score = raw_score / 100.0
                    if segment != target and score >= self.threshold:
                        candidates.append(
                            HotwordMatch(
                                original=segment,
                                replacement=target,
                                score=round(score, 4),
                                start=start,
                                end=end,
                            )
                        )

        if not candidates:
            return text, []

        # A target already spelled correctly must not be rewritten into itself
        # by a neighbouring window that only resembles it. Only candidates for
        # the same target are dropped, so a short target found inside a longer
        # one does not block the longer one.
        exact_spans: dict[str, list[tuple[int, int]]] = {}
        for target in {c.replacement for c in candidates}:
            spans = exact_spans.setdefault(target, [])
            idx = text.find(target)
            while idx >= 0:
                spans.append((idx, idx + len(target)))
                idx = text.find(target, idx + 1)
        candidates = [
            c
            for c in candidates
            if not any(c.start < end and start < c.end for start, end in exact_spans[c.replacement])
        ]
        if not candidates:
            return text, []

        selected = _select_non_overlapping(candidates)
        updated = text
        applied: list[HotwordMatch] = []
        for match in sorted(selected, key=lambda m: m.start, reverse=True):
            updated = updated[: match.start] + match.replacement + updated[match.end :]
            applied.append(match)
        applied.sort(key=lambda m: m.start)
        return updated, applied

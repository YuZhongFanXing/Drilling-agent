"""Adapter for the vendored phoneme-hotword phoneme post-corrector."""

from collections.abc import Iterable, Mapping
from contextvars import ContextVar
from pathlib import Path

from asr_corrector.core.analysis import analyze
from asr_corrector.core.spans import normalize_ranges, overlaps_any
from asr_corrector.core.term_list import parse_terms
from asr_corrector.core.word_boundaries import WordBoundaries
from asr_corrector.models import Candidate, Change
from asr_corrector.vendor.asr_hotword import PhonemeCorrector
from asr_corrector.vendor.asr_hotword.algo_calc import fuzzy_substring_search_constrained
from asr_corrector.vendor.asr_hotword.hot_phoneme import MatchResult

LENGTH_THRESHOLDS = {2: 0.90, 3: 0.86}
LENGTH_FALLBACK_THRESHOLD = 0.83

_CAPTURED_MATCHES: ContextVar[tuple[object, ...]] = ContextVar(
    "phoneme_captured_matches", default=()
)


class _CandidatePhonemeCorrector(PhonemeCorrector):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.priority_pronunciations = []

    def _find_matches(self, text, fast_results, input_processed):
        matches, similars = super()._find_matches(text, fast_results, input_processed)
        # FastRAG can omit an infrequent spelling from its hits. The upstream aligner
        # supplies the same character offsets for the caller's small weighted lexicon.
        for term, phones, cutoff in self.priority_pronunciations:
            for score, left, right in fuzzy_substring_search_constrained(
                phones, input_processed, cutoff
            ):
                if right > left:
                    start, end = input_processed[left][5], input_processed[right - 1][6]
                    if end - start == len(term):
                        matches.append(MatchResult(start, end, score, term))
        return matches, similars

    def _resolve_and_replace(self, text, matches, window):
        tokens = self._tokenize_semantic_words(text)
        _CAPTURED_MATCHES.set(
            tuple(m for m in matches if not self._is_blacklisted(text, m, tokens, window))
        )
        return text, [], []


class PhonemeHotwordCorrector:
    def __init__(
        self,
        hotwords: str | Iterable[str],
        *,
        threshold: float = 0.85,
        similar_threshold: float | None = None,
        length_thresholds: dict[int, float] | None = None,
        default_threshold: float | None = None,
        allow_aliases: bool = False,
        term_bonuses: Mapping[str, float] | None = None,
    ):
        self.length_thresholds = dict(length_thresholds or {})
        self.default_threshold = threshold if default_threshold is None else default_threshold
        values = [self.default_threshold, *self.length_thresholds.values()]
        if any(not 0 <= value <= 1 for value in values):
            raise ValueError("thresholds must be between 0 and 1")
        if any(not isinstance(length, int) or length < 1 for length in self.length_thresholds):
            raise ValueError("length threshold keys must be positive integers")
        if term_bonuses is not None and not isinstance(term_bonuses, Mapping):
            raise ValueError("term_bonuses must map canonical terms to numeric bonuses")
        self._term_bonuses = dict(term_bonuses or {})
        if any(
            type(bonus) not in (float, int) or not 0 < bonus < 1
            for bonus in self._term_bonuses.values()
        ):
            raise ValueError("Term bonuses must be positive and less than one")
        self._corrector = _CandidatePhonemeCorrector(
            threshold=min(values), similar_threshold=similar_threshold
        )
        if allow_aliases:
            text = (
                hotwords
                if isinstance(hotwords, str)
                else "\n".join(str(item).strip() for item in hotwords if str(item).strip())
            )
        else:
            text = "\n".join(parse_terms(hotwords))
        self._corrector.update_hotwords(text)
        missing = self._term_bonuses.keys() - self._corrector.hotwords.keys()
        if missing:
            raise ValueError(f"Bonus terms absent from hotwords: {missing!r}")
        self._candidate_tokenizer = None
        if self._term_bonuses:
            import jieba

            jieba.initialize()
            self._candidate_tokenizer = jieba.Tokenizer()
            for term, bonus in sorted(self._term_bonuses.items()):
                self._candidate_tokenizer.add_word(term)
                threshold = self.length_thresholds.get(len(term), self.default_threshold)
                for pronunciation in self._corrector.hotwords[term]:
                    phones = [phone.info[:5] for phone in pronunciation]
                    self._corrector.priority_pronunciations.append(
                        (term, phones, max(0.0, threshold - bonus))
                    )
        # Load pycorrector during matcher initialization, outside the request path.
        from asr_corrector.adapters.proper_corrector import supports_pinyin_changes

        self._supports_pinyin_changes = supports_pinyin_changes

    @classmethod
    def from_file(cls, path: str | Path, **kwargs):
        return cls(Path(path).read_text(encoding="utf-8"), **kwargs)

    def candidates(self, text: str, protected_ranges=()):
        """Return unselected candidates with original spans and diagnostic suggestions."""
        ranges = normalize_ranges(protected_ranges)
        token = _CAPTURED_MATCHES.set(())
        try:
            result = self._corrector.correct(text)
            captured = _CAPTURED_MATCHES.get()
        finally:
            _CAPTURED_MATCHES.reset(token)
        candidates = []
        boundaries = WordBoundaries(text)
        for match in dict.fromkeys(captured):
            source = text[match.start : match.end]
            term = match.hotword
            score = match.score
            if overlaps_any(match.start, match.end, ranges):
                continue
            bonus = self._term_bonuses.get(term, 0.0)
            if bonus and source != term and len(source) == len(term):
                import jieba

                if source not in self._corrector.hotwords and not jieba.get_FREQ(source, 0):
                    score = min(1.0, score + bonus)
            threshold = self.length_thresholds.get(match.end - match.start, self.default_threshold)
            if score < threshold:
                continue
            tokenizer = self._candidate_tokenizer if score > match.score else None
            if boundaries.blocks(match.start, match.end, term, candidate_tokenizer=tokenizer):
                continue
            # Upstream reports the canonical target for caller-supplied aliases.
            if (
                match.score == 1.0
                or len(self._corrector.hotwords[term]) > 1
                or self._supports_pinyin_changes(source, term)
            ):
                candidates.append(
                    Candidate(source, term, score, match.start, match.end, source == term)
                )
        similars = []
        for source, target, score in result.similars:
            start = text.find(source)
            while source and start >= 0:
                end = start + len(source)
                if not overlaps_any(start, end, ranges):
                    similars.append(Change(source, target, float(score), start, end))
                start = text.find(source, start + 1)
        return candidates, tuple(dict.fromkeys(similars))

    def correct_result(self, text: str, protected_ranges=()):
        candidates, similars = self.candidates(text, protected_ranges)
        return analyze(text, candidates, similars)

    def correct(self, text: str, protected_ranges: Iterable[tuple[int, int]] = ()):
        result = self.correct_result(text, protected_ranges)

        def payload(change):
            return {
                key: getattr(change, key) for key in ("source", "target", "score", "start", "end")
            }

        return (
            result.text,
            [payload(c) for c in result.changes],
            [payload(c) for c in result.similars],
        )

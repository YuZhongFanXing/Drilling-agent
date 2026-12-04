"""Indexed baseline with bounded caches; preserves full-fragment pinyin and margins.

Inspired by ProperCorrector's length indexes and pronunciation cache.
Configuration and lexicon are fixed per instance; rebuild after changing them.
"""

import re
from collections import defaultdict
from functools import lru_cache
from heapq import nlargest

from pypinyin import Style, lazy_pinyin
from rapidfuzz.fuzz import ratio


class PinyinIndex:
    def __init__(self, terms, threshold=1.0, margin=0.08, min_chars=3):
        self.terms = sorted({t.strip() for t in terms if t.strip()}, key=lambda t: (-len(t), t))
        self.threshold = threshold
        self.margin = margin
        self.min_chars = min_chars
        self.key = lru_cache(maxsize=8192)(self.key)
        self.pinyin = {t: self.key(t) for t in self.terms}
        self.by_length = defaultdict(list)
        self.exact = set()
        for term in self.terms:
            self.by_length[len(term)].append(term)
            self.exact.add((len(term), self.pinyin[term]))
        self.lengths = sorted(self.by_length)
        self.patterns = [re.compile(re.escape(term)) for term in self.terms]
        self.rank = lru_cache(maxsize=8192)(self._rank)

    def _rank(self, length, key):
        # Preserve the original tie-break and runner-up, even for exact matches.
        ranked = nlargest(
            2, ((ratio(key, self.pinyin[t]) / 100, t) for t in self.by_length[length])
        )
        score, target = ranked[0]
        second = ranked[1][0] if len(ranked) > 1 else 0
        return score, target, second

    def clear_caches(self):
        self.key.cache_clear()
        self.rank.cache_clear()

    @staticmethod
    def key(s):
        return " ".join(lazy_pinyin(s, style=Style.NORMAL))

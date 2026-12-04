"""Context-sensitive pypinyin conversion and bounded segment caches."""

from functools import lru_cache

from pypinyin import Style
from pypinyin.converter import UltimateConverter
from pypinyin.core import Pinyin

from asr_corrector.core.pinyin_index import PinyinIndex


class _SegmentConverter(UltimateConverter):
    def __init__(self):
        super().__init__(v_to_u=False, neutral_tone_with_five=False, tone_sandhi=False)
        self.cached_convert = lru_cache(maxsize=8192)(self._convert_segment)

    def _convert_segment(self, words, style, heteronym, errors, strict):
        return tuple(
            tuple(readings) for readings in super().convert(words, style, heteronym, errors, strict)
        )

    def convert(self, words, style, heteronym, errors, strict, **kwargs):
        return self.cached_convert(words, style, heteronym, errors, strict)


class SegmentedPinyinIndex(PinyinIndex):
    def __init__(self, terms, **kwargs):
        self.converter = _SegmentConverter()
        self.pinyin_engine = Pinyin(self.converter)
        self.segment_keys = lru_cache(maxsize=8192)(self._segment_key)
        super().__init__(terms, **kwargs)

    def _segment_key(self, word):
        # Segmentation is still pypinyin's original, context-sensitive algorithm.
        readings = UltimateConverter.convert(
            self.converter, word, Style.NORMAL, False, "default", True
        )
        return tuple(value for group in readings for value in group)

    def key(self, text):
        return " ".join(
            value for word in self.pinyin_engine.seg(text) for value in self.segment_keys(word)
        )

    def clear_caches(self):
        super().clear_caches()
        self.converter.cached_convert.cache_clear()
        self.segment_keys.cache_clear()

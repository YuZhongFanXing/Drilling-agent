"""C4: cache conversion results after pypinyin's context-sensitive segmentation.

Uses pypinyin 0.55.0 with its default converter options. Recreate the instance
if pronunciation dictionaries or style registrations change at runtime.
"""

from pypinyin import Style
from pypinyin.core import Pinyin

from asr_corrector.core.optimized_corrector import OptimizedDomainCorrector
from asr_corrector.core.segmented_pinyin import _SegmentConverter


class CachedPinyinCorrector(OptimizedDomainCorrector):
    def __init__(self, terms, threshold=1.0, margin=0.08, min_chars=3):
        self.converter = _SegmentConverter()
        self.pinyin_engine = Pinyin(self.converter)
        super().__init__(terms, threshold=threshold, margin=margin, min_chars=min_chars)

    def key(self, text):
        return " ".join(self.pinyin_engine.lazy_pinyin(text, style=Style.NORMAL))

    def clear_caches(self):
        super().clear_caches()
        self.converter.cached_convert.cache_clear()

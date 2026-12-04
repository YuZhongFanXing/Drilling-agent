"""Algorithms and generic lexicon tools for Chinese ASR correction."""

from asr_corrector.adapters.phoneme_hotword import PhonemeHotwordCorrector
from asr_corrector.api import Change, CorrectionResult, EntityMatch, Lexicon, load_lexicon
from asr_corrector.core.entity_resolver import EntityResolver
from asr_corrector.core.indexed_corrector import IndexedCorrector
from asr_corrector.core.text_normalization import normalize_for_match
from asr_corrector.pipelines.asr_text import AsrTextPipeline

__version__ = "0.10.0"

__all__ = [
    "AsrTextPipeline",
    "Change",
    "CorrectionResult",
    "EntityMatch",
    "EntityResolver",
    "IndexedCorrector",
    "Lexicon",
    "PhonemeHotwordCorrector",
    "load_lexicon",
    "normalize_for_match",
]

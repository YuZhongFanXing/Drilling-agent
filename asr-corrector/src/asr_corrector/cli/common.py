"""Shared CLI option builders."""

from __future__ import annotations

from asr_corrector.adapters.phoneme_hotword import (
    LENGTH_FALLBACK_THRESHOLD,
    LENGTH_THRESHOLDS,
)


def length_options(threshold: float, enabled: bool) -> dict[str, object]:
    """Return the length-tier options shared by both correction commands."""
    if not enabled:
        return {}
    return {
        "similar_threshold": threshold - 0.2,
        "length_thresholds": LENGTH_THRESHOLDS,
        "default_threshold": LENGTH_FALLBACK_THRESHOLD,
    }

"""Half-open span helpers shared by matchers and adapters."""

from __future__ import annotations

from collections.abc import Iterable

Range = tuple[int, int]


def normalize_ranges(ranges: Iterable[Range]) -> tuple[Range, ...]:
    """Drop empty ranges and normalize their integer bounds."""
    return tuple((int(start), int(end)) for start, end in ranges if int(end) > int(start))


def spans_overlap(start: int, end: int, left: int, right: int) -> bool:
    """Return whether two half-open spans overlap."""
    return start < right and left < end


def overlaps_any(start: int, end: int, ranges: Iterable[Range]) -> bool:
    """Return whether a span overlaps at least one protected range."""
    return any(spans_overlap(start, end, left, right) for left, right in ranges)

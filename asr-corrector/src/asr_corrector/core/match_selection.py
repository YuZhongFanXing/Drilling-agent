"""Deterministic containment-first selection of already eligible candidates."""

from asr_corrector.core.spans import spans_overlap
from asr_corrector.models import Candidate


def _select_group(candidates: list[Candidate]) -> list[Candidate]:
    # Only longer targets with noncontracting spans gain containment priority.
    # Expanded DP windows for the same target compete on accuracy, not coverage.
    # This containment relation is a partial order;
    # crossing candidates compete by exactness, score, length and stable target.
    pending = list(set(candidates))
    selected = []
    while pending:
        outer = [
            c
            for c in pending
            if not any(
                other.start <= c.start
                and c.end <= other.end
                and (other.start, other.end) != (c.start, c.end)
                and len(other.target) > len(c.target)
                and other.end - other.start <= len(other.target)
                for other in pending
            )
        ]
        winner = min(
            outer,
            key=lambda c: (not c.exact, -c.score, -(c.end - c.start), c.start, c.target, c.kind),
        )
        selected.append(winner)
        pending = [
            c for c in pending if not spans_overlap(c.start, c.end, winner.start, winner.end)
        ]
    return sorted(selected, key=lambda c: (c.start, c.end))


def select_matches(candidates: list[Candidate]) -> list[Candidate]:
    """Resolve connected overlap groups independently."""
    selected = []
    group = []
    end = -1
    for candidate in sorted(set(candidates), key=lambda c: (c.start, c.end)):
        if group and candidate.start >= end:
            selected.extend(_select_group(group))
            group = []
        group.append(candidate)
        end = max(end, candidate.end)
    selected.extend(_select_group(group))
    return selected

"""One selection and rewrite flow for every lexicon entry."""

from dataclasses import replace

from asr_corrector.core.match_selection import select_matches
from asr_corrector.models import Candidate, CorrectionResult


def apply_changes(text, changes):
    for change in sorted(changes, key=lambda c: c.start, reverse=True):
        if change.start is None or change.end is None:
            raise ValueError("applied changes require source spans")
        if text[change.start : change.end] != change.source:
            raise ValueError("change source does not match its span")
        text = text[: change.start] + change.target + text[change.end :]
    return text


def analyze(text: str, candidates: list[Candidate], similars=(), *, apply=True):
    selected = select_matches(candidates)
    changes = (
        tuple(
            replace(c.change(), original_start=c.start, original_end=c.end)
            for c in selected
            if c.source != c.target
        )
        if apply
        else ()
    )
    return CorrectionResult(
        text=apply_changes(text, changes) if apply else text,
        changes=changes,
        similars=tuple(similars),
        entities=tuple(c.entity_match() for c in selected if c.kind == "entity"),
    )


def output_spans(matches, changes):
    """Project selected input spans into the text produced by nonoverlapping edits."""
    result = []
    for match in matches:
        shift = sum(len(c.target) - (c.end - c.start) for c in changes if c.end <= match.start)
        own = next((c for c in changes if (c.start, c.end) == (match.start, match.end)), None)
        start = match.start + shift
        result.append((start, start + (len(own.target) if own else match.end - match.start)))
    return result


def source_map(text, changes):
    """Each output character carries the original interval that produced it."""
    positions = [(i, i + 1) for i in range(len(text))]
    for change in sorted(changes, key=lambda c: c.start, reverse=True):
        positions[change.start : change.end] = [(change.start, change.end)] * len(change.target)
    return positions


def map_stage_changes(changes, positions):
    return tuple(
        replace(
            c,
            stage="c6",
            original_start=positions[c.start][0],
            original_end=positions[c.end - 1][1],
        )
        for c in changes
    )

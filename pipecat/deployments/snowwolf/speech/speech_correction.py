"""Pronunciation-aware term and well-name correction with explicit resources."""

from __future__ import annotations

import json
import re
import string
import sys
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping
from dataclasses import replace
from functools import cache, lru_cache, partial
from itertools import chain, product
from pathlib import Path
from typing import TYPE_CHECKING

from turns.well_registry import (
    WELL_DIGIT_READINGS,
    WELL_NAME_SEPARATORS,
    WELL_OMITTABLE_SEPARATORS,
    WELL_SEPARATOR_READINGS,
    WELL_SUBJECT_SUFFIX,
    WellRegistry,
    numeric_well_code,
    well_separator_spelling,
    well_subject_start,
    well_text,
)

from speech.speech_models import RECORD_CATALOG, correction_settings

if TYPE_CHECKING:
    from asr_corrector import CorrectionResult
    from asr_corrector.models import Candidate, Change, EntityMatch


# The CJK Unified Ideographs block covers the prefixes used by the phonetic matcher.
_NUMBERED_WELL = re.compile(r"[\u4e00-\u9fff]{2,}[0-9]+")
_SINGLE_HAN_CODE = re.compile(r"[\u4e00-\u9fff][0-9]+")
_WELL_WITH_LETTER_CODE = re.compile(r"[\u4e00-\u9fff]+([A-Z][0-9][0-9_-]*)")
_WRITTEN_NUMBER = re.compile(r"[0-9]+")
_LATIN_CODE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_CHINESE_DIGITS = "零一二三四五六七八九"
_SPOKEN_DIGITS = str.maketrans(string.digits, _CHINESE_DIGITS)
_DIGIT_READINGS = WELL_DIGIT_READINGS
_SEPARATOR_READINGS = {
    spoken: symbol for spoken, symbol in WELL_SEPARATOR_READINGS.items() if len(spoken) == 1
}
_WRITTEN_SEPARATORS = {symbol: spoken for spoken, symbol in _SEPARATOR_READINGS.items()}
_WELL_SEPARATORS = set(WELL_NAME_SEPARATORS) | _SEPARATOR_READINGS.keys()
_NUMBER_READING_CHAR = re.compile(f"[A-Z{''.join(_DIGIT_READINGS | _SEPARATOR_READINGS)}]")
_NUMBER_READINGS = str.maketrans(
    _DIGIT_READINGS
    | dict(zip(string.ascii_lowercase, string.ascii_uppercase, strict=True))
    | _WRITTEN_SEPARATORS
)
_UPPER_ROMAN = str.maketrans("ⅰⅱⅲⅳⅴⅵⅶⅷⅸ", "ⅠⅡⅢⅣⅤⅥⅦⅧⅨ")


def _well_pronunciation(name: str, *, tones: bool = False) -> tuple[str, ...]:
    from pypinyin import Style, lazy_pinyin

    style = Style.TONE3 if tones else Style.NORMAL
    return tuple(lazy_pinyin(name.translate(_SPOKEN_DIGITS), style=style))


def _word_boundaries(text: str) -> set[int]:
    from jieba import tokenize

    return {offset for _, start, end in tokenize(text, HMM=False) for offset in (start, end)}


def _continues_well_number(text: str) -> bool:
    char = text[:1]
    return (
        char.isnumeric()
        or char in _DIGIT_READINGS
        or char.isascii()
        and char.isalpha()
        or char in _WELL_SEPARATORS
        and (text[1:2].isascii() and text[1:2].isalnum() or text[1:2] in _DIGIT_READINGS)
    )


def _well_number_before(text: str, start: int) -> str:
    prefix = text[:start]
    before = prefix.rstrip(" ")[-1:]
    return before if not prefix.endswith(" ") or before in _WELL_SEPARATORS else ""


def _well_number_after(text: str, end: int) -> str:
    suffix = text[end:]
    following = suffix.lstrip(" ")
    if suffix.startswith(" ") and following[:1] not in _WELL_SEPARATORS:
        return ""
    return following[:1] + following[1:].lstrip(" ")[:1]


def _matches_number_reading(source: str, written: str) -> bool:
    return all(
        char == expected
        or _DIGIT_READINGS.get(char) == expected
        or char.isascii()
        and char.isalpha()
        and char.swapcase() == expected
        or _WRITTEN_SEPARATORS.get(expected) == char
        for char, expected in zip(source, written, strict=True)
    )


def _separator_positions(text: str) -> tuple[tuple[int, str], ...]:
    """Keep the position and identity of each written or spoken separator."""
    return tuple(
        (index, char)
        for index, char in enumerate(well_separator_spelling(text))
        if char in WELL_NAME_SEPARATORS
    )


def _add_reading(index: dict[str, str | tuple[str, ...]], key: str, spelling: str) -> None:
    existing = index.setdefault(key, spelling)
    if existing != spelling:
        index[key] = (*existing, spelling) if isinstance(existing, tuple) else (existing, spelling)


def _reading_spellings(index: Mapping[str, str | tuple[str, ...]], key: str) -> tuple[str, ...]:
    entry = index.get(key, ())
    return (entry,) if isinstance(entry, str) else entry


@lru_cache(maxsize=4096)
def _input_readings(char: str) -> frozenset[str]:
    """Return complete syllables, including alternative tones, for one transcript character."""
    from pypinyin import Style, pinyin

    char = char.translate(_SPOKEN_DIGITS)
    return frozenset(pinyin(char, style=Style.TONE3, heteronym=True)[0])


@lru_cache(maxsize=4096)
def _toneless_readings(char: str) -> frozenset[str]:
    char = _WRITTEN_SEPARATORS.get(char, char)
    return frozenset(reading.rstrip("12345") for reading in _input_readings(char))


@lru_cache(maxsize=8192)
def _spelling_readings(spelling: str) -> tuple[str, ...]:
    from pypinyin import Style, lazy_pinyin

    return tuple(lazy_pinyin(spelling.translate(_SPOKEN_DIGITS), style=Style.TONE3, errors=list))


def _reading_rank(
    source: str, primary: list[str], key: str, phones: tuple[str, ...], *, well_suffix: bool
) -> int:
    """Rank contextual, alternative and tone-only readings of a complete spelling."""
    # An intact numbered code identifies the scope of a one-character prefix.
    # Keep all registered prefixes with the audible syllable, including alternate readings.
    code = source[1:]
    if (
        code == key[1:]
        and _LATIN_CODE.fullmatch(code)
        and _WRITTEN_NUMBER.search(code)
        and primary[0].rstrip("12345") in _toneless_readings(key[0])
    ):
        return 3

    rank = 3
    number = _WRITTEN_NUMBER.search(key)
    if number and _NUMBERED_WELL.fullmatch(key):
        prefix_end = number.start()
        # ASR can render a numeral in a Han prefix as an Arabic digit.
        if (
            source[prefix_end:] == key[prefix_end:]
            and source[:prefix_end].translate(_SPOKEN_DIGITS) == key[:prefix_end]
        ):
            return 3
    for i, (char, preferred, expected, phone) in enumerate(
        zip(source, primary, key, phones, strict=True)
    ):
        if char == expected or _DIGIT_READINGS.get(char) == expected:
            continue
        if char.isascii() or expected.isascii() and expected.isalpha():
            return 0
        if expected in _WRITTEN_SEPARATORS:
            phone = _well_pronunciation(_WRITTEN_SEPARATORS[expected], tones=True)[0]
        if preferred == phone:
            continue
        readings = _input_readings(char)
        if phone in readings:
            rank = min(rank, 2)
        elif any(p.rstrip("12345") == phone.rstrip("12345") for p in readings):
            # Preserve the tone of a digit. A neutral prefix syllable or a tone
            # following a literal numbered prefix can identify a complete name.
            anchored = (
                number
                and not expected.isascii()
                and (
                    i < number.start()
                    and (
                        preferred == phone.rstrip("12345")
                        or well_suffix
                        or source[0] == key[0]
                        and source[number.start() : number.end()] == number.group()
                    )
                    or i >= number.end()
                    and source[:i] == key[:i]
                )
            )
            rank = min(rank, 2 if anchored else 1)
        elif (
            rank > 0
            and number
            and source[number.start() : number.end()] == number.group()
            and not expected.isascii()
        ):
            # One unmatched Han syllable can suggest a complete, explicitly numbered name.
            rank = -1
        else:
            return 0
    return rank


class _SubjectReadings:
    """Find full spoken identifiers among the registry's reviewed spellings."""

    def __init__(
        self,
        registry: WellRegistry,
        numbers: _WellNumberReadings,
        parent: _SubjectReadings | None = None,
    ):
        from asr_corrector import PhonemeHotwordCorrector, normalize_for_match

        self.registry = parent.registry if parent else registry
        self.numbers = numbers
        self.literal_matches = (
            parent.literal_matches if parent else lru_cache(maxsize=1)(self._literal_matches)
        )
        self.record_matcher = (
            parent.record_matcher if parent else PhonemeHotwordCorrector(registry.records)
        )
        self.record_evidence = lru_cache(maxsize=1)(self._record_evidence)
        self.index = defaultdict(list)
        self.forms = defaultdict(set)
        self.spellings = defaultdict(set)
        self.current_spellings = None
        forms = chain(((name, name) for name in registry.wells), registry.aliases.items())
        if parent:
            forms = {
                form: name
                for form, name in forms
                if not (parent.registry.resolve(form) or parent.registry.is_ambiguous(form))
            }
            self.current_spellings = _WellNumberReadings(registry.wells, (), forms)
            forms = forms.items()
        for form, name in forms:
            key = normalize_for_match(form.translate(_UPPER_ROMAN)).replace(" ", "").lower()
            if not _WRITTEN_NUMBER.search(key):
                continue
            if form != name:
                self.forms[name].add(key)
            if _LATIN_CODE.fullmatch(key):
                self.spellings[key].add(name)
            # Numeric-only wells use the literal digit matcher.
            if not any("\u4e00" <= c <= "\u9fff" for c in key) and not any(c in "-_" for c in key):
                continue
            for first, last in product(_toneless_readings(key[0]), _toneless_readings(key[-1])):
                self.index[len(key), first, last].append((key, name))
        if parent:
            self.forms = parent.forms | self.forms
            self.spellings = parent.spellings | {
                k: v | parent.spellings.get(k, set()) for k, v in self.spellings.items()
            }
            self.index = parent.index | {
                k: [*parent.index.get(k, ()), *v] for k, v in self.index.items()
            }
        self.lengths = {length for length, _, _ in self.index}
        self.max_length = max(self.lengths, default=0)
        self.matches = lru_cache(maxsize=1)(self._matches)
        self.for_current_well = lru_cache(maxsize=1)(self._for_current_well)

    def _for_current_well(self, name: str) -> _SubjectReadings:
        if not name or self.registry.resolve(name) or self.registry.is_ambiguous(name):
            return self
        return _SubjectReadings(
            WellRegistry((name,)),
            self.numbers,
            self,
        )

    def _literal_matches(self, text: str) -> tuple[tuple[int, int, str], ...]:
        """Find registered spellings and spoken digit equivalents with their source offsets."""
        spelling = self.numbers.normalize(text)
        return tuple(
            (start, end, well.name)
            for start in range(len(spelling))
            for end in self.registry.prefix_ends(spelling, start, variants=True)
            if (well := self.registry.resolve(spelling[start:end]))
        )

    def accepts_separator_reading(self, source: str, name: str) -> bool:
        """Respect explicit separators and allow only configured omissions."""
        heard = _separator_positions(source)
        registered = _separator_positions(name)
        heard_symbols = tuple(char for _, char in heard)
        next_symbol = 0
        for _, char in registered:
            if heard_symbols[next_symbol : next_symbol + 1] == (char,):
                next_symbol += 1
            elif char not in WELL_OMITTABLE_SEPARATORS:
                return False
        return next_symbol == len(heard_symbols)

    def continues_number_after_space(
        self, text: str, normalized: str, end: int, word_boundaries: Callable[[], set[int]]
    ) -> bool:
        """Distinguish a spaced continuation from a separate registered number or word."""
        suffix = normalized[end:]
        following = suffix.lstrip(" ")
        if suffix == following or not (
            following[:1].isnumeric() or following[:1] in _DIGIT_READINGS
        ):
            return False
        start = len(normalized) - len(following)
        token_end = min(boundary for boundary in word_boundaries() if boundary > start)
        if not all(_continues_well_number(char) for char in normalized[start:token_end]):
            return False
        return not any(
            next_start == start
            and not _continues_well_number(_well_number_after(normalized, next_end))
            for next_start, next_end, _ in self.literal_matches(text)
        )

    def _record_evidence(self, text: str) -> tuple[bool, bool]:
        """Compare record types following 的 without rewriting the requested field."""
        field = text.lstrip()
        if not field.startswith("的"):
            return False, False
        strong, similar = self.record_matcher.candidates(field[1:].lstrip())
        return tuple(
            any(c.start == 0 and len(c.source) == len(c.target) for c in group)
            for group in (strong, similar)
        )

    def _code_matches(self, source: str) -> tuple[set[str], set[str]]:
        """Compare a complete code against every spelling one edit away."""
        from rapidfuzz import process
        from rapidfuzz.distance import Levenshtein

        nearby, supported, plausible = set(), set(), set()
        for key, _, _ in process.extract_iter(
            source, self.spellings.keys(), scorer=Levenshtein.distance, score_cutoff=1
        ):
            names = self.spellings[key]
            if not self.accepts_separator_reading(source, key):
                continue
            nearby.update(names)
            edits = Levenshtein.editops(source, key)
            if not edits:
                continue
            operation, i, j = edits[0]
            if operation == "replace":
                if {source[i], key[j]} == {"e", "1"}:
                    supported.update(names)
                elif source[i].isalpha() and key[j] in string.ascii_lowercase:
                    plausible.update(names)
            elif operation == "insert" and key[: j + 1].isascii() and key[: j + 1].isalpha():
                supported.update(names)
            elif (
                operation == "delete"
                and source[i].isalpha()
                and (source[i] == source[i + 1 : i + 2] or i > 0 and source[i] == source[i - 1])
            ):
                supported.update(names)
        if supported:
            return (nearby, set()) if len(nearby) == 1 else (set(), nearby)
        return set(), plausible

    def _matches(self, text: str) -> dict[tuple[int, int], tuple[set[str], set[str]]]:
        from asr_corrector import normalize_for_match

        normalized = normalize_for_match(text).lower()
        boundaries = sorted(_word_boundaries(text))
        result = {}
        for code in _LATIN_CODE.finditer(normalized):
            start, end = code.span()
            source = code.group()
            if (
                not source[0].isalpha()
                or not _WRITTEN_NUMBER.search(source)
                or self.registry.resolve(source)
                or _continues_well_number(_well_number_after(normalized, end))
                or (start and normalized[start - 1] in "/._-")
                or not (
                    well_subject_start(text, start)
                    or self.registry.adjacent_well(text, start, before=True)
                )
                or not (
                    self.registry.subject_context(text, start, end)
                    or self.registry.adjacent_well(text, end, before=False)
                )
            ):
                continue
            strong, possible = self._code_matches(source)
            if strong or possible:
                result[start, end] = strong, possible
            elif self.registry.owns_well_record(text, end):
                result[start, end] = set(), {""}
        ends = {end: end for end in boundaries}
        for left, right in zip(boundaries, boundaries[1:]):
            if text[right:].lstrip().startswith("的") and text[left:right].isalpha():
                ends.update((i, right) for i in range(left + 1, right))
        ordered_ends = sorted(ends)
        for start in boundaries:
            if normalized[start : start + 1] in ("", " "):
                continue
            for end in ordered_ends:
                if end <= start:
                    continue
                whole_end = ends[end]
                source = normalized[start:end].replace(" ", "")
                length = len(source)
                if length > self.max_length:
                    break
                if length not in self.lengths or normalized[end - 1] == " " or source.isascii():
                    continue
                if end != whole_end and not _WRITTEN_NUMBER.search(source):
                    continue
                if not (
                    self.registry.subject_context(text, start, whole_end, candidate=True)
                    or well_subject_start(text, start)
                    and self.record_evidence(text[whole_end:])[0]
                ):
                    continue
                if not any(c.isnumeric() or c in _DIGIT_READINGS for c in source) and not (
                    text[end:].lstrip().startswith(("井", "的")) or text[end:] == ""
                ):
                    continue
                if self.registry.resolve(text[start:end]):
                    continue
                primary = _spelling_readings(source)
                if len(primary) != length:
                    continue
                ranked = defaultdict(set)
                initials = _toneless_readings(source[0]) | {primary[0].rstrip("12345")}
                finals = _toneless_readings(source[-1]) | {primary[-1].rstrip("12345")}
                for initial, final in product(initials, finals):
                    for key, name in self.index.get((length, initial, final), ()):
                        if not self.accepts_separator_reading(source, key):
                            continue
                        phones = _spelling_readings(key)
                        if len(phones) != length:
                            continue
                        if rank := _reading_rank(
                            source,
                            primary,
                            key,
                            phones,
                            well_suffix=text[end:].lstrip().startswith("井"),
                        ):
                            ranked[rank].add(name)
                if ranked:
                    best = max(ranked)
                    names = ranked[best]
                    if end == whole_end:
                        result[start, end] = (names, set()) if best > 1 else (set(), names)
                    else:
                        result.setdefault((start, whole_end), (set(), set()))[1].update(names)
        if self.current_spellings:
            for candidate in self.current_spellings.alias_candidates(text):
                if not self.registry.resolve(candidate.source):
                    result[candidate.start, candidate.end] = {candidate.target}, set()
        self._add_separator_confirmations(text, boundaries, result)
        return result

    def _add_separator_confirmations(
        self,
        text: str,
        boundaries: list[int],
        matches: dict[tuple[int, int], tuple[set[str], set[str]]],
    ) -> None:
        """Offer complete registered names when a query subject omits a separator."""
        normalized = well_separator_spelling(text, keep_offsets=True)
        ends = sorted(
            set(boundaries) | {suffix.start() for suffix in WELL_SUBJECT_SUFFIX.finditer(text)}
        )
        for start in boundaries[:-1]:
            if text[start].isspace() or not well_subject_start(text, start):
                continue
            for end in ends:
                if end <= start:
                    continue
                if len(normalized[start:end].replace(" ", "")) > self.registry.max_name_length:
                    break
                source = text[start:end]
                if not source[-1].isalnum() or not any(
                    char.isnumeric() or char in _DIGIT_READINGS for char in source
                ):
                    continue
                if _continues_well_number(_well_number_after(normalized, end)):
                    continue
                right = text[end:].lstrip()
                if not (
                    self.registry.subject_context(text, start, end, candidate=True)
                    or (
                        any(char.isalpha() for char in source)
                        and (right.startswith("的") or not any(char.isalnum() for char in right))
                    )
                ):
                    continue
                candidates = self.registry.separator_candidates(source)
                if len(candidates) > 1:
                    matches[start, end] = set(), set(candidates)

    def missing_number(self, source: str, name: str) -> bool:
        """Recognize a well prefix whose required terminal number is absent."""
        prefix = name.rstrip(string.digits)
        return (
            prefix != name
            and len(source) == len(prefix)
            and _well_pronunciation(source) == _well_pronunciation(prefix)
        )

    def number_aligned(self, source: str, name: str) -> bool:
        """Require each explicit digit, code letter and separator in its registered position."""
        from asr_corrector import normalize_for_match

        canonical = normalize_for_match(name.translate(_UPPER_ROMAN)).replace(" ", "").lower()
        for key in (canonical, *self.forms.get(name, ())):
            if len(key) != len(source):
                continue
            if all(
                c == k
                or _DIGIT_READINGS.get(c) == k
                or k in _WRITTEN_SEPARATORS
                and c == _WRITTEN_SEPARATORS[k]
                or not c.isascii()
                and not k.isascii()
                for c, k in zip(source.lower(), key, strict=True)
            ):
                return True
        return False

    def confirmation(
        self, text: str, normalized: str, match: Change, boundaries: set[int]
    ) -> EntityMatch | None:
        """Confirm the whole subject when generic retrieval has only partial evidence."""
        from asr_corrector.models import EntityMatch

        start, end = match.start, match.end
        if start not in boundaries or not self.accepts_separator_reading(
            match.source, match.target
        ):
            return None
        source = normalized[start:end].replace(" ", "")
        aligned = bool(_WRITTEN_NUMBER.search(source)) and self.number_aligned(source, match.target)
        if end not in boundaries:
            return None
        prefix_matches = source.isalpha() and _well_pronunciation(
            source[:-1]
        ) == _well_pronunciation(match.target.rstrip(string.digits))
        if not (
            self.registry.subject_context(text, start, end, candidate=True)
            or prefix_matches
            and self.record_evidence(text[end:])[1]
        ):
            return None
        if aligned:
            target = match.target
        elif self.missing_number(source, match.target):
            target = ""
        elif (
            _WRITTEN_NUMBER.search(match.target)
            and text[end:].lstrip().startswith("的")
            and source.isalpha()
            and not source.isascii()
            and not self.registry.resolve(source)
            and _well_pronunciation(source) != _well_pronunciation(match.target)
            and (well_subject_start(text, start) or prefix_matches)
        ):
            # The retriever found a numbered name but the transcript cannot identify its number.
            target = ""
        else:
            return None
        return EntityMatch(text[start:end], target, match.score, start, end)


class _WellNumberReadings:
    """Index complete registered well numbers by their spoken digits and separators."""

    def __init__(
        self,
        names: Collection[str],
        terms: Collection[str],
        aliases: Mapping[str, str],
    ):
        from asr_corrector import normalize_for_match

        self._literal = frozenset(well_text(name).replace(" ", "") for name in (*names, *terms))
        self._readings: dict[str, str | tuple[str, ...]] = {}
        for name in names:
            spoken = normalize_for_match(well_text(name)).replace(" ", "")
            if _WRITTEN_NUMBER.search(spoken):
                _add_reading(self._readings, spoken.translate(_NUMBER_READINGS), name)
        self._lengths = sorted({len(key) for key in self._readings}, reverse=True)
        self._alias_names = aliases
        self._aliases: dict[str, str | tuple[str, ...]] = {}
        for alias in aliases:
            key = well_text(alias).replace(" ", "")
            _add_reading(self._aliases, key.translate(_NUMBER_READINGS), alias)
        self._alias_lengths = sorted({len(key) for key in self._aliases}, reverse=True)

    def targets(self, source: str) -> tuple[tuple[str, str], ...]:
        """Return registered keys and names consistent with the full source spelling."""
        from asr_corrector import normalize_for_match

        source = well_text(source)
        if source in self._literal or not _NUMBER_READING_CHAR.search(source):
            return ()
        spoken = normalize_for_match(source)
        return tuple(
            (key, name)
            for name in _reading_spellings(self._readings, spoken.translate(_NUMBER_READINGS))
            if _matches_number_reading(
                spoken,
                normalize_for_match(key := well_text(name).replace(" ", "")),
            )
        )

    def alias_candidates(self, text: str) -> list[Candidate]:
        """Find complete registry aliases at their original input offsets."""
        from asr_corrector.models import Candidate

        if not self._aliases:
            return []
        normalized = well_separator_spelling(text, keep_offsets=True)
        compact = normalized.replace(" ", "")
        folded = compact.translate(_NUMBER_READINGS)
        positions = [index for index, char in enumerate(normalized) if char != " "]
        candidates = []
        boundaries = None
        for start, source_start in enumerate(positions):
            for length in self._alias_lengths:
                end = start + length
                aliases = _reading_spellings(self._aliases, folded[start:end])
                if end > len(positions) or not aliases:
                    continue
                before = _well_number_before(normalized, source_start)
                if (
                    before
                    and compact[start].isascii()
                    and _continues_well_number(before + compact[start])
                ):
                    continue
                source_end = positions[end - 1] + 1
                if boundaries is None:
                    boundaries = _word_boundaries(text)
                if source_start not in boundaries or (
                    source_end not in boundaries and not WELL_SUBJECT_SUFFIX.match(text, source_end)
                ):
                    continue
                spelling = compact[start:end]
                for alias in aliases:
                    if not _matches_number_reading(
                        spelling,
                        well_text(alias).replace(" ", ""),
                    ):
                        continue
                    candidates.append(
                        Candidate(
                            text[source_start:source_end],
                            self._alias_names[alias],
                            1.0,
                            source_start,
                            source_end,
                            exact=True,
                            kind="entity",
                        )
                    )
        return candidates

    def normalize(self, text: str) -> str:
        """Place well keys at their original offsets for the entity resolver."""
        from asr_corrector import normalize_for_match

        normalized = well_separator_spelling(text, keep_offsets=True)
        compact = normalized.replace(" ", "")
        if compact in self._literal or not _NUMBER_READING_CHAR.search(compact):
            return normalized

        folded = normalize_for_match(compact).translate(_NUMBER_READINGS)
        positions = [index for index, char in enumerate(normalized) if char != " "]
        output = list(normalized)
        boundaries = None
        previous_end = 0
        for start in range(len(compact)):
            if start < previous_end:
                continue
            for length in self._lengths:
                end = start + length
                if end > len(compact) or folded[start:end] not in self._readings:
                    continue
                source = compact[start:end]
                if not (targets := self.targets(source)):
                    continue
                source_start, source_end = positions[start], positions[end - 1] + 1
                if _continues_well_number(_well_number_after(normalized, source_end)):
                    continue
                key = targets[0][0]
                before = _well_number_before(normalized, source_start)
                if before and key[0].isascii() and _continues_well_number(before + compact[start]):
                    continue
                if boundaries is None:
                    boundaries = _word_boundaries(text)
                if source_start not in boundaries or (
                    source_end not in boundaries and not WELL_SUBJECT_SUFFIX.match(text, source_end)
                ):
                    continue
                # Supply one key for lookup. The candidate filter keeps all tied names.
                for position, char in zip(positions[start:end], key, strict=True):
                    output[position] = char
                previous_end = end
                break
        return "".join(output)


class SpeechCorrector:
    """Correct domain terms and well names in one pronunciation-aware pass."""

    def __init__(
        self,
        lexicon: Path,
        well_lexicon: Path | None = None,
        *,
        term_bonuses: Mapping[str, float] | None = None,
        term_exclusions: Mapping[str, tuple[str, ...]] | None = None,
    ):
        """Build the unified correction pipeline.

        Args:
            lexicon: File containing one canonical term per line.
            well_lexicon: Optional JSON mapping well names to business IDs.
            term_bonuses: Product-selected bonuses for canonical terms in lexicon.
            term_exclusions: Exact source phrases to preserve against a given bonus term.
        """
        if sys.version_info[:2] != (3, 12):
            raise RuntimeError("Speech correction requires Python 3.12")
        from asr_corrector import AsrTextPipeline, PhonemeHotwordCorrector
        from asr_corrector.adapters.phoneme_hotword import (
            LENGTH_FALLBACK_THRESHOLD,
            LENGTH_THRESHOLDS,
        )
        from asr_corrector.core.term_list import parse_terms
        from asr_corrector.core.word_boundaries import WordBoundaries

        terms = parse_terms(lexicon.read_text(encoding="utf-8"))
        if not any(len(term) >= 2 for term in terms):
            raise ValueError("Speech correction lexicon requires at least one multi-character term")
        options = {
            "similar_threshold": 0.65,
            "length_thresholds": LENGTH_THRESHOLDS,
            "default_threshold": LENGTH_FALLBACK_THRESHOLD,
        }
        if term_bonuses is not None:
            if not isinstance(term_bonuses, Mapping) or not term_bonuses.keys() <= set(terms):
                raise ValueError("Term bonuses must map canonical terms from the term lexicon")
            options["term_bonuses"] = term_bonuses
        self._terms = frozenset(terms)
        self._max_term_length = max(map(len, terms))
        self._term_exclusions = dict(term_exclusions or {})
        self._spoken_wells: dict[str, tuple[str, ...]] = {}
        self._ambiguous_well_readings: frozenset[tuple[str, ...]] = frozenset()
        self._well_numbers: _WellNumberReadings | None = None
        self._subjects: _SubjectReadings | None = None
        self._well_suffix_matcher = None
        if well_lexicon is None:
            self._pipeline = AsrTextPipeline.from_terms(lexicon, resolver_options=options)
        else:
            from asr_corrector import EntityResolver, IndexedCorrector

            wells = WellRegistry.load(well_lexicon, terms=terms, record_catalog=RECORD_CATALOG)
            names = wells.wells
            self._spoken_wells = {
                name: _well_pronunciation(name) for name in names if _NUMBERED_WELL.fullmatch(name)
            }
            counts = Counter(self._spoken_wells.values())
            self._ambiguous_well_readings = frozenset(
                reading for reading in self._spoken_wells.values() if counts[reading] > 1
            )
            well_numbers = _WellNumberReadings(names, terms, wells.aliases)
            self._well_numbers = well_numbers
            self._subjects = self._static_subjects = _SubjectReadings(wells, well_numbers)
            owner = self

            class WellEntityResolver(EntityResolver):
                def _exact_candidates(self, text: str) -> list[Candidate]:
                    # A registry alias and its canonical name can have different lengths.
                    from asr_corrector.models import Candidate

                    candidates = super()._exact_candidates(text) + well_numbers.alias_candidates(
                        text
                    )
                    candidates.extend(
                        Candidate(text[start:end], name, 1.0, start, end, True, "entity")
                        for start, end, name in owner._subjects.literal_matches(text)
                    )
                    for (start, end), (exact, _) in owner._subjects.matches(text).items():
                        candidates.extend(
                            Candidate(
                                text[start:end], name, 1.0, start, end, exact=False, kind="entity"
                            )
                            for name in exact
                        )
                    return candidates

            # Other numbered codes participate through whole-name matches and subject evidence.
            fuzzy_names = tuple(
                name
                for name in names
                if name in self._spoken_wells
                or not _WRITTEN_NUMBER.search(name)
                or _WELL_WITH_LETTER_CODE.fullmatch(well_text(name))
            )
            resolver = WellEntityResolver(
                fuzzy_names,
                additional_hotwords=terms,
                aliases={name: [name.translate(_SPOKEN_DIGITS)] for name in self._spoken_wells},
                match_normalizer=well_numbers.normalize,
                ignore_spaces=True,
                **options,
            )
            self._pipeline = AsrTextPipeline(
                resolver, second_stage=IndexedCorrector.from_terms(terms)
            )
            self._well_suffix_matcher = PhonemeHotwordCorrector(
                ["井"], default_threshold=LENGTH_FALLBACK_THRESHOLD
            )
        # Prime pronunciation and index caches before the first transcript.
        warmup = next((term for term in terms if len(term) >= 2 and not term.isascii()), terms[0])
        self._pipeline.process(warmup)
        # Exact terms bypass the tokenizer used for two-character substitutions.
        # Exercise that public check before a live transcript starts its deadline.
        WordBoundaries("分词").blocks(0, len("分词"), "分次")
        self._lock = threading.Lock()

    def correct(self, text: str) -> str:
        """Return corrected text; callers serialize access to the instance caches."""
        return self.correct_result(text).text

    def correct_result(
        self, text: str, *, confirmations: list[EntityMatch] | None = None, current_well: str = ""
    ) -> CorrectionResult:
        """Return corrected text, term/entity changes, and well-name matches."""

        @cache
        def word_boundaries() -> set[int]:
            return _word_boundaries(text)

        @cache
        def normalized_text() -> str:
            from asr_corrector import normalize_for_match

            return normalize_for_match(text)

        with self._lock:
            if self._subjects is not None:
                self._subjects = self._static_subjects.for_current_well(current_well)
            record_owners = self._subjects.registry.record_owners(text) if self._subjects else ()
            result = self._pipeline.process(
                text,
                candidate_filter=partial(
                    self._accept_well,
                    normalized_text=normalized_text,
                    record_owners=record_owners,
                    word_boundaries=word_boundaries,
                    confirmations=confirmations,
                ),
            )
            if confirmations is not None and self._subjects is not None:
                from asr_corrector.models import EntityMatch

                for (start, end), (exact, possible) in self._subjects.matches(text).items():
                    if not exact:
                        confirmations.extend(
                            EntityMatch(text[start:end], name, 1.0, start, end)
                            for name in sorted(possible)
                        )
                for change in result.similars:
                    if (
                        change.kind != "entity"
                        or change.source in self._terms
                        or (change.start, change.end) in self._subjects.matches(text)
                    ):
                        continue
                    if possible := self._subjects.confirmation(
                        text, normalized_text(), change, word_boundaries()
                    ):
                        confirmations.append(possible)
            well_starts = {match.start for match in result.entities}
            well_suffixes = {
                match.end: score
                for match in result.entities
                if match.end not in well_starts
                and (score := self._well_suffix_score(text, match, word_boundaries)) is not None
            }
        from asr_corrector.core.analysis import apply_changes
        from asr_corrector.models import Change

        changes = []
        excluded_spans = []
        for change in result.changes:
            if self._term_excluded(text, change):
                if change.stage == "phoneme":
                    excluded_spans.append((change.start, change.end))
                continue
            if change.stage == "c6" and any(
                start < change.original_end and change.original_start < end
                for start, end in excluded_spans
            ):
                continue
            if change.stage == "c6" and any(
                change.original_start <= start < change.original_end for start in well_suffixes
            ):
                continue
            if change.stage == "phoneme" and change.start in well_suffixes:
                # Keep the indexed pass's offsets for edits elsewhere in the transcript.
                if len(change.source) == len(change.target):
                    excluded_spans.append((change.start, change.end))
                    continue
                well_suffixes.pop(change.start)
            changes.append(change)
        changes.extend(
            Change(
                source=text[start],
                target="井",
                score=score,
                start=start,
                end=start + 1,
                original_start=start,
                original_end=start + 1,
            )
            for start, score in well_suffixes.items()
            if text[start] != "井"
        )
        if tuple(changes) == result.changes:
            return result
        changes.sort(key=lambda change: (change.stage == "c6", change.start))
        first_pass = apply_changes(text, [c for c in changes if c.stage == "phoneme"])
        indexed = tuple(c for c in changes if c.stage == "c6")
        return replace(
            result,
            text=apply_changes(first_pass, indexed),
            changes=tuple(changes),
            indexed=indexed if result.indexed is not None else None,
        )

    def correct_with_candidates(
        self, text: str, *, current_well: str = ""
    ) -> tuple[str, tuple[tuple[str, str], ...]]:
        """Return the corrected transcript and unresolved well names for this turn."""
        confirmations: list[EntityMatch] = []
        result = self.correct_result(text, confirmations=confirmations, current_well=current_well)
        accepted = sorted(result.entities, key=lambda match: match.start)
        candidates = {}
        for match in sorted(confirmations, key=lambda item: -item.score):
            if any(match.start < entity.end and entity.start < match.end for entity in accepted):
                continue
            if match.source in result.text:
                candidates.setdefault((match.start, match.end), match.score)
        return result.text, tuple(
            dict.fromkeys(
                (match.source, match.entity)
                for match in confirmations
                if candidates.get((match.start, match.end)) == match.score
                and match.source in result.text
            )
        )

    def _term_excluded(self, text: str, change: Change) -> bool:
        start, end = change.original_start, change.original_end
        if (
            change.kind != "term"
            or start is None
            or end is None
            or len(change.source) != len(change.target)
        ):
            return False
        # Bound the search so every occurrence in this window overlaps the edit.
        return any(
            phrase in text[max(0, start - len(phrase) + 1) : end + len(phrase) - 1]
            for phrase in self._term_exclusions.get(change.target, ())
        )

    def _accept_well(
        self,
        text: str,
        match: EntityMatch,
        *,
        normalized_text: Callable[[], str],
        record_owners: tuple[tuple[int, int], ...],
        word_boundaries: Callable[[], set[int]],
        confirmations: list[EntityMatch] | None,
    ) -> bool:
        from asr_corrector.core.text_normalization import normalize_for_match

        registered = normalize_for_match(match.entity)
        registered_numbers = _WRITTEN_NUMBER.findall(registered)
        source = normalize_for_match(match.source)
        if self._subjects is not None and not self._subjects.accepts_separator_reading(
            match.source, match.entity
        ):
            return False
        following = _well_number_after(normalized_text(), match.end)
        for start, end in record_owners:
            if (
                start < match.start
                and match.end < end
                and registered_numbers
                and any(c in _DIGIT_READINGS for c in source)
                and not self._subjects.registry.resolve(match.source)
                and not self._subjects.registry.adjacent_well(text, match.start, before=True)
            ):
                if confirmations is not None:
                    from asr_corrector.models import EntityMatch

                    confirmations.append(EntityMatch(text[start:end], "", match.score, start, end))
                return False
        if numeric_well_code(registered):
            if self._subjects is None or not self._subjects.registry.subject_context(
                text, match.start, match.end
            ):
                return False
        if (
            registered_numbers
            and match.start
            and text[match.start - 1 : match.start].isalpha()
            and not text[match.start : match.start + 1].isascii()
            and (_SINGLE_HAN_CODE.fullmatch(registered) or match.start not in word_boundaries())
            and self._subjects is not None
            and not self._subjects.registry.subject_context(text, match.start, match.end)
        ):
            # A registered code can start inside an ordinary word followed by a quantity.
            return False
        if (
            registered_numbers
            and (registered[0].isascii() or source[:1] in _DIGIT_READINGS)
            and match.start
        ):
            before = _well_number_before(normalized_text(), match.start)
            if before and _continues_well_number(before + source[:1]):
                return False
        if registered_numbers and _continues_well_number(following):
            if (
                not _WRITTEN_NUMBER.fullmatch(source[-1:])
                or following[0].isascii()
                or following[0] in _SEPARATOR_READINGS
            ):
                return False
            # A written number can end immediately before a separate word such as 一共.
            boundaries = word_boundaries()
            if match.end not in boundaries:
                return False
            token_end = min(boundary for boundary in boundaries if boundary > match.end)
            if all(_continues_well_number(char) for char in text[match.end : token_end]):
                return False
        if (
            registered_numbers
            and self._subjects is not None
            and self._subjects.continues_number_after_space(
                text, normalized_text(), match.end, word_boundaries
            )
        ):
            return False
        subject_matches = self._subjects.matches(text) if self._subjects is not None else {}
        exact, possible = subject_matches.get((match.start, match.end), ((), ()))
        if possible:
            return False
        if registered_numbers and any(
            start <= match.start
            and match.end <= end
            and (start, end) != (match.start, match.end)
            and (possible or len(exact) > 1)
            and match.entity not in exact
            and match.entity not in possible
            for (start, end), (exact, possible) in subject_matches.items()
        ):
            # A complete unresolved well subject takes precedence over a registered substring.
            return False
        if registered_numbers and self._well_numbers is not None:
            targets = self._well_numbers.targets(
                match.source.replace(" ", "").replace("\u3000", "")
            )
            if targets:
                if not match.exact or all(name != match.entity for _, name in targets):
                    return False
                if len(targets) > 1:
                    if confirmations is not None:
                        confirmations.extend(replace(match, entity=name) for _, name in targets)
                    return False
                return True
        if self._subjects is not None:
            if exact:
                if len(exact) > 1:
                    if confirmations is not None:
                        confirmations.extend(
                            replace(match, entity=name, score=1.0) for name in sorted(exact)
                        )
                    return False
                if match.entity not in exact:
                    return False
                if self._spoken_wells.get(match.entity) in self._ambiguous_well_readings:
                    if confirmations is not None:
                        confirmations.append(match)
                    return False
                return True
        if match.exact:
            return True
        if registered.isascii() and source.isascii() and _LATIN_CODE.fullmatch(source.lower()):
            return False
        if code := _WELL_WITH_LETTER_CODE.fullmatch(well_text(registered)):
            return well_text(source).endswith(code[1]) and self._subjects.registry.subject_context(
                text, match.start, match.end
            )
        written_numbers = _WRITTEN_NUMBER.findall(source)
        if written_numbers and written_numbers != registered_numbers:
            return False
        if (
            written_numbers
            and registered.endswith(registered_numbers[-1])
            and not source.endswith(written_numbers[-1])
        ):
            # Matching the number must not erase a following code or number fragment.
            return False

        reading = self._spoken_wells.get(match.entity)
        source_reading = _well_pronunciation(source)
        if source_reading in self._ambiguous_well_readings:
            if confirmations is not None and source_reading == reading:
                confirmations.append(match)
            return False
        if reading in self._ambiguous_well_readings:
            return False
        if reading is None or written_numbers:
            return True

        if source_reading == reading and (
            text.startswith("井", match.end)
            or self._well_suffix_score(text, match, word_boundaries) is not None
        ):
            return True

        if len(source) != len(match.entity):
            return False
        prefix = match.entity.rstrip("0123456789")
        prefix_end = len(prefix)
        spoken_number = source[prefix_end:]
        registered_number = match.entity[prefix_end:]
        boundaries = word_boundaries()
        if match.start not in boundaries or match.end not in boundaries:
            return False
        if spoken_number == registered_number.translate(_SPOKEN_DIGITS) and _well_pronunciation(
            source[:prefix_end]
        ) == _well_pronunciation(prefix):
            return True
        if _well_pronunciation(spoken_number, tones=True) != _well_pronunciation(
            registered_number, tones=True
        ):
            return False
        if source.startswith(prefix):
            return True
        if confirmations is not None and (
            self._subjects.registry.subject_context(text, match.start, match.end)
            or well_subject_start(text, match.start)
            and (
                text.startswith("的", match.end)
                and _well_pronunciation(source, tones=True)
                == _well_pronunciation(match.entity, tones=True)
                or following
                and self._well_suffix_matcher.candidates(following[0])[0]
            )
        ):
            confirmations.append(match)
        return False

    def _well_suffix_score(
        self, text: str, match: EntityMatch, word_boundaries: Callable[[], set[int]]
    ) -> float | None:
        from asr_corrector import normalize_for_match

        start = match.end
        suffix = text[start : start + 1]
        if not suffix:
            return None

        score = 1.0
        if _well_pronunciation(suffix, tones=True) != _well_pronunciation("井", tones=True):
            reading = self._spoken_wells.get(match.entity)
            source = normalize_for_match(match.source)
            if (
                self._well_suffix_matcher is None
                or source == match.entity
                or reading is None
                or reading in self._ambiguous_well_readings
                or _well_pronunciation(source) != reading
            ):
                return None
            candidates, _ = self._well_suffix_matcher.candidates(suffix)
            if not candidates or any(
                text[start:end] in self._terms
                for end in range(start + 2, min(start + self._max_term_length, len(text)) + 1)
            ):
                return None
            score = candidates[0].score

        boundaries = word_boundaries()
        return score if start in boundaries and start + 1 in boundaries else None

    def well_records(self, result: CorrectionResult) -> list[dict[str, object]]:
        """Return names, source spans, and scores of recognized wells."""
        return [
            {
                "source": match.source,
                "well_name": match.entity,
                "score": match.score,
                "start": match.start,
                "end": match.end,
                "exact": match.exact,
            }
            for match in result.entities
        ]


@lru_cache(maxsize=1)
def _load_corrector(
    lexicon: Path, well_lexicon: Path | None, bonuses_path: Path | None
) -> SpeechCorrector:
    if bonuses_path is None:
        return SpeechCorrector(lexicon, well_lexicon)
    entries = json.loads(bonuses_path.read_text(encoding="utf-8"))
    if not isinstance(entries, dict):
        raise ValueError(f"{bonuses_path}: expected a term-to-bonus mapping")
    bonuses = {}
    exclusions = {}
    for term, entry in entries.items():
        if not isinstance(entry, dict):
            bonuses[term] = entry
            continue
        phrases = entry.get("excluded_phrases")
        if not isinstance(phrases, list) or any(
            not isinstance(phrase, str) or not phrase.strip() for phrase in phrases
        ):
            raise ValueError(f"{bonuses_path}: expected excluded phrases for {term}")
        bonuses[term] = entry.get("score")
        exclusions[term] = tuple(phrases)
    return SpeechCorrector(lexicon, well_lexicon, term_bonuses=bonuses, term_exclusions=exclusions)


def _resolve_lexicon(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[3] / path
    return path.resolve()


def create_correction(env: Mapping[str, str]) -> SpeechCorrector | None:
    """Load the explicitly enabled correction resource once per process."""
    settings = correction_settings(env)
    if settings["STT_CORRECTION_ENABLED"] == "false":
        return None
    lexicon = _resolve_lexicon(settings["STT_CORRECTION_LEXICON"])
    well = settings.get("STT_CORRECTION_WELL_LEXICON")
    bonuses = settings.get("STT_CORRECTION_TERM_BONUSES")
    return _load_corrector(
        lexicon,
        _resolve_lexicon(well) if well else None,
        _resolve_lexicon(bonuses) if bonuses else None,
    )

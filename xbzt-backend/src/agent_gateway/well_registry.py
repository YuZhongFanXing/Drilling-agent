"""Resolve reviewed well spellings to their registered names."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property
from itertools import chain, product
from pathlib import Path

ROMAN_READINGS = {
    "Ⅰ": ("一", "幺"),
    "Ⅱ": ("二", "两"),
    "Ⅲ": ("三",),
    "Ⅳ": ("四",),
}
_CHAR_READINGS = {
    **ROMAN_READINGS,
    "X": ("叉",),
    "x": ("叉",),
}


# Preserve character offsets in question text while folding full-width ASCII.
_WELL_CHARACTERS = {
    **{code + 0xFEE0: chr(code).upper() for code in range(ord("!"), ord("~") + 1)},
    **{ord(char): char.upper() for char in "abcdefghijklmnopqrstuvwxyz"},
    0x3000: " ",
}


def well_text(text: str) -> str:
    """Normalize width and ASCII case without expanding Roman numerals."""
    return text.translate(_WELL_CHARACTERS)


def spelling_key(text: str) -> str:
    """Fold written differences used only for matching well names."""
    return well_text(text.strip()).lower().replace(" ", "")


# A bare number can be the object of a lookup, or the owner of a well attribute.
_LOOKUP_END = re.compile(r"(?:查询|查|对比|比较|看看|请问|告诉我)(?:一下)?\s*$")
_RECORD_SUBJECT = re.compile(r"(?:(?:井号|井名)\s*(?:为|是)?|显示|记载)\s*[:：]?\s*$")
_NUMERIC_CODE = re.compile(r"[0-9]+(?:[-_][0-9]+)*")

_TIME_QUALIFIER = re.compile(r"^(?:当前|实时|最新)")
_SUBJECT_END = re.compile(r"[，。！？、,!?；;]|$")


def numeric_well_code(name: str) -> bool:
    """Identify well codes made entirely of digits and separators."""
    return _NUMERIC_CODE.fullmatch(name) is not None


def well_subject_start(text: str, start: int) -> bool:
    """Identify a well following a query verb, record label or clause boundary."""
    left = text[:start].rstrip()
    return bool(
        not left
        or not left[-1].isalnum()
        or _LOOKUP_END.search(left)
        or _RECORD_SUBJECT.search(left)
    )


@dataclass(frozen=True, slots=True)
class Well:
    """A case-preserving registered well name."""

    name: str


class WellRegistry:
    """Index complete well identifiers and only the permitted separator omissions."""

    def __init__(
        self,
        wells: Iterable[str],
        *,
        terms: Iterable[str] = (),
        records: Iterable[str] = (),
    ):
        """Index canonical identifiers by spelling and by their numbered components."""
        self.records = tuple(dict.fromkeys(records))
        self._subject_terms = (*self.records, *(t for t in terms if t and not t.startswith("#")))
        self.wells = tuple(wells)
        self._exact = {spelling_key(name): name for name in self.wells}
        if len(self._exact) != len(self.wells):
            raise ValueError("runtime well names must be unique after normalization")

    @classmethod
    def load(
        cls, path: Path, *, terms: Iterable[str] = (), record_catalog: Path | None = None
    ) -> WellRegistry:
        """Read reviewed identities and, for question matching, the EISC record catalog."""
        with path.open(encoding="utf-8-sig") as source:
            wells = [name for line in source if (name := line.strip())]
        if not wells:
            raise ValueError(f"{path}: expected registered well names")
        records = set()
        terms = tuple(terms)
        if record_catalog is not None:
            tools = json.loads(record_catalog.read_text(encoding="utf-8"))["tools"]
            for tool in tools.values():
                if label := tool.get("record_name"):
                    records.add(label)
            # An unqualified record type is shared by both customer categories.
            records.update(
                [
                    label[2:]
                    for label in records
                    if label.startswith("实际") and "设计" + label[2:] in records
                ]
            )
            fields = {f["description"] for tool in tools.values() for f in tool["fields"].values()}
            terms += tuple(field for field in fields if field.isalpha() and field.endswith(terms))
        return cls(wells, terms=terms, records=sorted(records))

    def owns_well_record(self, text: str, end: int) -> bool:
        """Match a complete customer record name after the possessive."""
        right = text[end:].lstrip()
        return right.startswith("的") and right[1:].lstrip().startswith(self.records)

    @cached_property
    def _longest_written_key(self) -> int:
        return max(map(len, self._exact), default=0)

    def written_prefix_ends(self, text: str, start: int) -> Iterator[int]:
        """Yield exclusive ends of registered names in order of increasing length."""
        return self.prefix_ends(text, start)

    def prefix_ends(
        self, text: str, start: int, *, variants: bool = False, extra: Collection[str] = ()
    ) -> Iterator[int]:
        """Yield matching prefixes with optional aliases and normalized source names."""
        if start == len(text) or text[start].isspace():
            return
        key = ""
        limit = max(self._longest_written_key, max(map(len, extra), default=0))
        # The variants only substitute characters or remove separators.
        aliases = self.aliases if variants else ()
        for end in range(start, len(text)):
            if text[end].isspace():
                continue
            key += well_text(text[end]).lower()
            if key in self._exact or key in aliases or key in extra:
                yield end + 1
            if len(key) >= limit:
                break

    def adjacent_well(
        self, text: str, offset: int, *, before: bool, aliases: Iterable[str] = ()
    ) -> bool:
        """Require a complete neighboring registered identity across a coordinating word."""
        side = text[:offset].rstrip() if before else text[offset:].lstrip()
        connector = side[-1:] if before else side[:1]
        if not connector or connector not in "和与及跟同、":
            return False
        other = side[:-1].rstrip().removesuffix("井").rstrip() if before else side[1:].lstrip()
        for length in range(
            1,
            min(len(other), max(self._longest_written_key, max(map(len, aliases), default=0))) + 1,
        ):
            name = other[-length:] if before else other[:length]
            if not self.resolve(name) and well_text(name) not in aliases:
                continue
            outside = other[-length - 1 : -length] if before else other[length : length + 1]
            if not outside or not (
                outside.isascii() and outside.isalnum() or outside in ("-", "_", ".")
            ):
                return True
        return False

    def subject_context(self, text: str, start: int, end: int, *, candidate: bool = False) -> bool:
        """Recognize a well suffix or a complete subject of a well-data question."""
        right = text[end:].lstrip()
        if re.match(r"(?:的\s*)?(?:号\s*)?井", right):
            return True
        left = text[:start].rstrip()
        lookup = _LOOKUP_END.search(left)
        if candidate and right.startswith("的"):
            # A numbered name between a lookup verb and 的 survives a mistranscribed field.
            subject = well_text(text[start:end])
            if lookup and re.search(r"[0-9]", subject) and any(c.isalpha() for c in subject):
                return True
        if _RECORD_SUBJECT.search(left) and _SUBJECT_END.match(right):
            return True
        if candidate and lookup and self.adjacent_well(text, end, before=False):
            return True
        if not (well_subject_start(text, start) or self.adjacent_well(text, start, before=True)):
            return False
        if right.startswith("的"):
            right = right[1:].lstrip()
        right = _TIME_QUALIFIER.sub("", right, count=1)
        return right.startswith(self._subject_terms) or bool(lookup and _SUBJECT_END.match(right))

    def resolve(self, spelling: str) -> Well | None:
        """Return the registered name or its unambiguous spoken or written alias."""
        key = spelling_key(spelling)
        name = self._exact.get(key) or self.aliases.get(key)
        return Well(name) if name else None

    def is_ambiguous(self, spelling: str) -> bool:
        """Identify an omitted separator or spoken variant shared by multiple wells."""
        return spelling_key(spelling) in self._ambiguous

    def matches_record(self, expected: str, reported: str) -> bool:
        """Check whether the requested and returned names identify the same well."""
        target = self.resolve(expected)
        record = self.resolve(reported)
        if target and record:
            return target == record
        if self.is_ambiguous(expected) or self.is_ambiguous(reported):
            return False
        return spelling_key(expected) == spelling_key(reported)

    @cached_property
    def _variant_names(self) -> tuple[dict[str, str], frozenset[str]]:
        """Index omitted separators and spoken variants by normalized spelling."""
        variants: dict[str, str | None] = {}

        def add(form: str, name: str) -> None:
            if form not in self._exact and variants.setdefault(form, name) != name:
                variants[form] = None

        for key, name in self._exact.items():
            if not any(char in key for char in "-_") or not re.search("[0-9]", key):
                continue
            forms = [""]
            for char in key:
                kept = [prefix + char for prefix in forms]
                forms = [*forms, *kept] if char in "-_" else kept
            for form in forms:
                if form and form != key:
                    add(form, name)

        spoken = {}
        for form, name in chain(self._exact.items(), variants.items()):
            if name is None or not any(char.upper() in _CHAR_READINGS for char in form):
                continue
            options = [(char, *_CHAR_READINGS.get(char.upper(), ())) for char in form]
            for chars in product(*options):
                reading = "".join(chars)
                if (
                    reading != form
                    and reading not in self._exact
                    and reading not in variants
                    and spoken.setdefault(reading, name) != name
                ):
                    spoken[reading] = None
        variants.update(spoken)
        return (
            {key: name for key, name in variants.items() if name is not None},
            frozenset(key for key, name in variants.items() if name is None),
        )

    @property
    def _ambiguous(self) -> frozenset[str]:
        return self._variant_names[1]

    @property
    def aliases(self) -> dict[str, str]:
        """Supply unique variants to the speech and document span matchers."""
        return self._variant_names[0]

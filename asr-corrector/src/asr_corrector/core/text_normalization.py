"""Length-preserving text normalization for entity matching."""

from __future__ import annotations

# Full-width ASCII U+FF01..U+FF5E maps one-to-one to ASCII U+0021..U+007E.
_HALFWIDTH_TABLE = str.maketrans({chr(code): chr(code - 0xFEE0) for code in range(0xFF01, 0xFF5F)})
_HALFWIDTH_TABLE[0x3000] = " "

# Only Ⅰ-Ⅸ are mapped: Ⅹ and above would expand to two digits and break
# character positions. Both tables keep one character per character, so match
# spans remain valid in the original text.
_ROMAN_TABLE = str.maketrans(
    {
        "Ⅰ": "1",
        "Ⅱ": "2",
        "Ⅲ": "3",
        "Ⅳ": "4",
        "Ⅴ": "5",
        "Ⅵ": "6",
        "Ⅶ": "7",
        "Ⅷ": "8",
        "Ⅸ": "9",
    }
)


def to_halfwidth(text: str) -> str:
    """Map full-width ASCII and the ideographic space to half-width forms."""
    return text.translate(_HALFWIDTH_TABLE)


def map_roman_numerals(text: str) -> str:
    """Map Roman numerals Ⅰ-Ⅸ to 1-9; other characters are unchanged."""
    return text.translate(_ROMAN_TABLE)


def normalize_for_match(text: str) -> str:
    """Apply sound-independent, length-preserving match normalizations."""
    return map_roman_numerals(to_halfwidth(text))

"""Plain term-list input shared by the correction adapters."""

import json
from collections.abc import Iterable, Mapping
from importlib.resources import files

_UNSUPPORTED_MARKERS = tuple(
    json.loads(files(__package__).joinpath("term_list_markers.json").read_text(encoding="utf-8"))
)


def parse_terms(terms: str | Iterable[str]) -> list[str]:
    if isinstance(terms, Mapping):
        raise TypeError("词表必须是一行一个标准术语，不能使用映射。")
    lines = terms.splitlines() if isinstance(terms, str) else terms
    result = []
    for line in lines:
        if not isinstance(line, str):
            raise TypeError("术语必须是字符串。")
        term = line.strip()
        if not term or term.startswith("#"):
            continue
        if any(marker in term for marker in _UNSUPPORTED_MARKERS):
            raise ValueError(f"词表只支持一行一个标准术语，不支持别名或黑名单：{term!r}")
        result.append(term)
    return result

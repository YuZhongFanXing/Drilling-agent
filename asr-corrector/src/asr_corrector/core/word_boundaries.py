"""Check two-character edits against dictionary word boundaries."""

import re
from functools import cached_property

_HAN_PAIR = re.compile(r"[\u4e00-\u9fff]{2}")


class WordBoundaries:
    def __init__(self, text: str):
        self.text = text

    @cached_property
    def _doc(self):
        import jieba
        from spacy.tokens import Doc
        from spacy.vocab import Vocab

        words = []
        for word in jieba.cut(self.text, HMM=False):
            if len(word) > 1 and jieba.get_FREQ(word, 0):
                words.append(word)
            else:
                words.extend(word)
        # Jieba includes input whitespace in its tokens. Keep those character offsets.
        return Doc(Vocab(), words=words, spaces=[False] * len(words))

    def blocks(self, start: int, end: int, target: str, *, candidate_tokenizer=None) -> bool:
        source = self.text[start:end]
        if (
            end - start != 2
            or source == target
            or not _HAN_PAIR.fullmatch(source)
            or not _HAN_PAIR.fullmatch(target)
        ):
            return False
        doc = self._doc
        if doc.char_span(start, end, alignment_mode="strict") is not None:
            return False
        splits_word = any(
            before != after and doc.char_span(i, i + 1, alignment_mode="strict") is None
            for i, (before, after) in enumerate(zip(source, target, strict=True), start)
        )
        if not splits_word or candidate_tokenizer is None:
            return splits_word
        hypothesis = self.text[:start] + target + self.text[end:]
        return not any(
            left == start and right == end and word == target
            for word, left, right in candidate_tokenizer.tokenize(hypothesis, HMM=False)
        )

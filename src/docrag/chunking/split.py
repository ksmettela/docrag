"""Split a ParsedSection into smaller pieces, paragraph-aware.

Pieces returned here may be smaller than `target_tokens` — the merge step
(merge.py) decides whether to combine adjacent small pieces.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

from docrag.chunking.tokenize import count_tokens
from docrag.parsers.base import ParsedSection


def split_section(
    section: ParsedSection,
    *,
    target_tokens: int = 512,
    max_tokens: int = 1024,
) -> Iterator[ParsedSection]:
    if count_tokens(section.text) <= max_tokens:
        yield section
        return

    paragraphs = [p for p in section.text.split("\n\n") if p.strip()]
    buf: list[str] = []
    buf_tokens = 0

    def flush() -> ParsedSection | None:
        if not buf:
            return None
        return replace(section, text="\n\n".join(buf))

    for para in paragraphs:
        para_tokens = count_tokens(para)
        if para_tokens > max_tokens:
            # Hard-split oversized paragraph by sentences (naive).
            yield from _hard_split(section, para, max_tokens)
            continue
        if buf_tokens + para_tokens > target_tokens and buf:
            piece = flush()
            if piece is not None:
                yield piece
            buf = [para]
            buf_tokens = para_tokens
        else:
            buf.append(para)
            buf_tokens += para_tokens

    piece = flush()
    if piece is not None:
        yield piece


def _hard_split(
    section: ParsedSection, para: str, max_tokens: int
) -> Iterator[ParsedSection]:
    sentences = para.replace("\n", " ").split(". ")
    buf: list[str] = []
    buf_tokens = 0
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if not sent.endswith("."):
            sent += "."
        st = count_tokens(sent)
        if buf_tokens + st > max_tokens and buf:
            yield replace(section, text=" ".join(buf))
            buf = [sent]
            buf_tokens = st
        else:
            buf.append(sent)
            buf_tokens += st
    if buf:
        yield replace(section, text=" ".join(buf))

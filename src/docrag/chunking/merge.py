"""Merge undersized adjacent chunks up to a target token count.

LEARNING-MODE CONTRIBUTION POINT

The function below has the signature and docstring laid out. The body is
yours to write. See the design spec section 13 for context, and the
"Background" notes in the implementation plan for the policy trade-offs.

Reasonable starting heuristics to consider:
  - Always merge when adjacent pieces share heading_path AND page.
  - Optionally merge across heading_path if combined size is well under target.
  - Never merge across `page` boundaries (PDFs).
  - Stop merging at hard-cap `max_tokens`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import replace

from docrag.chunking.tokenize import count_tokens
from docrag.parsers.base import ParsedSection


def merge_small_chunks(
    pieces: Iterable[ParsedSection],
    *,
    target_tokens: int = 512,
    max_tokens: int = 1024,
) -> Iterator[ParsedSection]:
    """Combine adjacent ``ParsedSection``s under this policy:

    - Never cross ``page`` boundaries (a chunk always belongs to one page).
    - Same page + same ``heading_path``: merge greedily up to ``max_tokens``.
    - Same page + different ``heading_path``: merge only if the combined
      size stays under 50% of ``target_tokens`` (precision-preserving cap).

    Merged chunks anchor metadata to the *first* piece in the group, so
    a citation points to the heading where the chunk's signal began.
    """
    cross_heading_cap = target_tokens // 2

    buf: list[ParsedSection] = []
    buf_tokens = 0

    def flush() -> ParsedSection | None:
        if not buf:
            return None
        first = buf[0]
        if len(buf) == 1:
            return first
        merged_text = "\n\n".join(p.text for p in buf)
        return replace(first, text=merged_text)

    for piece in pieces:
        piece_tokens = count_tokens(piece.text)
        if not buf:
            buf = [piece]
            buf_tokens = piece_tokens
            continue

        anchor = buf[0]
        combined = buf_tokens + piece_tokens
        same_page = anchor.page == piece.page
        same_heading = anchor.heading_path == piece.heading_path

        can_merge = (
            same_page
            and combined <= max_tokens
            and (same_heading or combined < cross_heading_cap)
        )

        if can_merge:
            buf.append(piece)
            buf_tokens = combined
        else:
            out = flush()
            if out is not None:
                yield out
            buf = [piece]
            buf_tokens = piece_tokens

    out = flush()
    if out is not None:
        yield out

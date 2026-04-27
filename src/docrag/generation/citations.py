"""Resolve [N] markers in an LLM response back to source metadata."""

from __future__ import annotations

import re

_MARKER_RE = re.compile(r"\[(\d+)\]")


def resolve_citations(answer: str, hits: list[dict]) -> list[dict]:
    seen: set[int] = set()
    out: list[dict] = []
    for match in _MARKER_RE.finditer(answer):
        n = int(match.group(1))
        if n in seen:
            continue
        if not (1 <= n <= len(hits)):
            continue
        seen.add(n)
        h = hits[n - 1]
        snippet = h["text"][:240].replace("\n", " ")
        out.append(
            {
                "marker": n,
                "chunk_id": h.get("chunk_id"),
                "source": h["source"],
                "page": h.get("page"),
                "heading_path": h.get("heading_path"),
                "snippet": snippet,
            }
        )
    return out

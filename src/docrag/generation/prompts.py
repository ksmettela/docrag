"""LEARNING-MODE CONTRIBUTION POINT — system prompt + context format.

The defaults below are workable but generic. Iterate on them as you actually
use the system. Things worth experimenting with:

- Tone (formal vs. terse vs. conversational)
- Citation behaviour (require [N], or weave naturally into prose)
- How to handle missing information ("say so plainly" vs. "give your best guess")
- Length expectations (one paragraph default vs. exhaustive)
- How to treat conflicting excerpts
"""

from __future__ import annotations


SYSTEM_PROMPT = """You are a careful research assistant for the user's
personal document corpus. Answer using only the supplied excerpts. Cite
each claim with the bracketed marker that introduced its source, e.g. [1].
If the excerpts do not contain the answer, say so plainly rather than
guessing. Be concise — one tight paragraph by default; expand only when
the question demands it."""


def format_context(hits: list[dict]) -> str:
    """Render retrieved hits into the prompt-friendly context block."""
    lines: list[str] = []
    for i, h in enumerate(hits, start=1):
        meta_parts = [f"source: {h['source']}"]
        if h.get("page"):
            meta_parts.append(f"page: {h['page']}")
        if h.get("heading_path"):
            meta_parts.append(f"section: {h['heading_path']}")
        meta = ", ".join(meta_parts)
        lines.append(f"[{i}] {meta}\n{h['text'].strip()}\n")
    return "\n".join(lines)


def build_user_message(question: str, hits: list[dict]) -> str:
    return (
        "You have been given the following retrieved excerpts from the "
        "user's personal document corpus.\n\n"
        f"{format_context(hits)}\n"
        f"User question: {question}"
    )

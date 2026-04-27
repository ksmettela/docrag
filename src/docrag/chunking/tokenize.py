"""Token counting via tiktoken cl100k_base.

Not the embedding model's true tokenizer, but a fine proxy for chunk sizing.
"""

from __future__ import annotations

import functools

import tiktoken


@functools.lru_cache(maxsize=1)
def _enc():
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_enc().encode(text))

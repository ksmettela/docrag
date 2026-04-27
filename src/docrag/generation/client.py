"""Streaming Anthropic client for question answering."""

from __future__ import annotations

from collections.abc import Iterator

import anthropic

from docrag.config import Config
from docrag.generation.prompts import SYSTEM_PROMPT, build_user_message


def generate_answer(
    question: str,
    hits: list[dict],
    cfg: Config,
    *,
    max_tokens: int = 1024,
) -> Iterator[str]:
    """Yield response text tokens as they arrive."""
    client = anthropic.Anthropic(api_key=cfg.anthropic_api_key)
    user_msg = build_user_message(question, hits)
    with client.messages.stream(
        model=cfg.generation_model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    ) as stream:
        for text in stream.text_stream:
            yield text

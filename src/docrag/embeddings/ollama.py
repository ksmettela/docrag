"""Batched embeddings via the official Ollama Python SDK."""

from __future__ import annotations

from collections.abc import Sequence

import ollama

from docrag.config import Config

_BATCH = 32


def embed_texts(texts: Sequence[str], cfg: Config) -> list[list[float]]:
    """Return one embedding vector per input text. Order preserved."""
    if not texts:
        return []
    client = ollama.Client(host=cfg.ollama_host)
    out: list[list[float]] = []
    for i in range(0, len(texts), _BATCH):
        batch = list(texts[i : i + _BATCH])
        resp = client.embed(model=cfg.embedding_model, input=batch)
        out.extend(resp["embeddings"])
    return out


def embed_query(text: str, cfg: Config) -> list[float]:
    return embed_texts([text], cfg)[0]

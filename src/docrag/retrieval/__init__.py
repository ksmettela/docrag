"""Hybrid search: vector + FTS, fused via RRF."""

from __future__ import annotations

import sqlite3

from docrag.config import Config
from docrag.retrieval.fts import fts_search
from docrag.retrieval.fuse import reciprocal_rank_fusion
from docrag.retrieval.vector import vector_search


def hybrid_search(
    question: str,
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    top_k: int = 20,
) -> list[dict]:
    vec_hits = vector_search(question, conn, cfg, top_k=top_k)
    fts_hits = fts_search(question, conn, top_k=top_k)
    fused = reciprocal_rank_fusion([vec_hits, fts_hits], k=60)
    return fused[:top_k]


__all__ = ["hybrid_search"]

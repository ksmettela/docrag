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
    top_k: int = 5,
    candidate_k: int = 20,
) -> list[dict]:
    """Hybrid retrieval: vector + FTS5 fused via Reciprocal Rank Fusion.

    The two-stage shape matters: each retriever returns ``candidate_k``
    candidates, RRF fuses them, then we slice the top ``top_k``. RRF derives
    its value from items appearing in *both* lists, so the candidate pool
    must be large enough to capture mid-rank hits that get promoted by
    fusion. Collapsing both knobs to a single small value (e.g. 5) destroys
    the fusion benefit because rank-2-on-each-ranker hits can never surface
    above rank-1-on-only-one-ranker hits.
    """
    if candidate_k < top_k:
        candidate_k = top_k
    vec_hits = vector_search(question, conn, cfg, top_k=candidate_k)
    fts_hits = fts_search(question, conn, top_k=candidate_k)
    fused = reciprocal_rank_fusion([vec_hits, fts_hits], k=60)
    return fused[:top_k]


__all__ = ["hybrid_search"]

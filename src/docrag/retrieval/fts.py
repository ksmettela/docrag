"""BM25 keyword search via FTS5."""

from __future__ import annotations

import re
import sqlite3


def _safe_query(question: str) -> str:
    """Strip FTS5 punctuation that would change query semantics."""
    cleaned = re.sub(r"[^\w\s]", " ", question)
    tokens = [t for t in cleaned.split() if t]
    return " OR ".join(tokens) if tokens else ""


def fts_search(
    question: str,
    conn: sqlite3.Connection,
    *,
    top_k: int = 20,
) -> list[dict]:
    query = _safe_query(question)
    if not query:
        return []
    rows = conn.execute(
        """
        SELECT
            f.rowid AS chunk_id,
            bm25(chunks_fts) AS bm25_score,
            c.text AS text,
            c.page AS page,
            c.heading_path AS heading_path,
            d.source AS source,
            d.title AS title
        FROM chunks_fts f
        JOIN chunks c ON c.id = f.rowid
        JOIN documents d ON d.id = c.document_id
        WHERE chunks_fts MATCH ?
        ORDER BY bm25(chunks_fts)
        LIMIT ?
        """,
        (query, top_k),
    ).fetchall()
    return [
        {
            "chunk_id": r["chunk_id"],
            "score": -float(r["bm25_score"]),  # FTS5 bm25 is "lower=better"; flip
            "text": r["text"],
            "page": r["page"],
            "heading_path": r["heading_path"],
            "source": r["source"],
            "title": r["title"],
        }
        for r in rows
    ]

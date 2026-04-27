"""Vector similarity search via sqlite-vec."""

from __future__ import annotations

import sqlite3
import struct

from docrag.config import Config
from docrag.embeddings.ollama import embed_query


def _serialize_vec(v: list[float]) -> bytes:
    return struct.pack(f"{len(v)}f", *v)


def vector_search(
    question: str,
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    top_k: int = 20,
) -> list[dict]:
    qvec = embed_query(question, cfg)
    rows = conn.execute(
        """
        WITH knn AS (
            SELECT rowid AS chunk_id, distance
            FROM vec_chunks
            WHERE embedding MATCH ?
              AND k = ?
        )
        SELECT
            knn.chunk_id AS chunk_id,
            knn.distance AS distance,
            c.text AS text,
            c.page AS page,
            c.heading_path AS heading_path,
            d.source AS source,
            d.title AS title
        FROM knn
        JOIN chunks c ON c.id = knn.chunk_id
        JOIN documents d ON d.id = c.document_id
        ORDER BY knn.distance
        """,
        (_serialize_vec(qvec), top_k),
    ).fetchall()
    return [
        {
            "chunk_id": r["chunk_id"],
            "score": -float(r["distance"]),  # higher = better
            "text": r["text"],
            "page": r["page"],
            "heading_path": r["heading_path"],
            "source": r["source"],
            "title": r["title"],
        }
        for r in rows
    ]

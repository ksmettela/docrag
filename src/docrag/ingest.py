"""Orchestrates parse → chunk → embed → store for a single file or URL."""

from __future__ import annotations

import datetime as dt
import hashlib
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path

from docrag.chunking.merge import merge_small_chunks
from docrag.chunking.split import split_section
from docrag.chunking.tokenize import count_tokens
from docrag.config import Config
from docrag.db import transaction
from docrag.embeddings.ollama import embed_texts
from docrag.parsers import parse, source_type
from docrag.parsers.base import ParsedSection


@dataclass
class IngestResult:
    source: str
    chunks_inserted: int = 0
    skipped: bool = False


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _serialize_vec(v: list[float]) -> bytes:
    return struct.pack(f"{len(v)}f", *v)


def ingest_file(
    path: str | Path,
    conn: sqlite3.Connection,
    cfg: Config,
) -> IngestResult:
    path = Path(path).resolve()
    abs_str = str(path)
    mtime = path.stat().st_mtime

    # Cheap pre-check by mtime
    row = conn.execute(
        "SELECT mtime, content_hash FROM documents WHERE source = ?", (abs_str,)
    ).fetchone()
    if row and row["mtime"] == mtime:
        return IngestResult(source=abs_str, skipped=True)

    digest = _hash_file(path)
    if row and row["content_hash"] == digest:
        # Update mtime, but skip re-embedding
        conn.execute(
            "UPDATE documents SET mtime = ? WHERE source = ?", (mtime, abs_str)
        )
        conn.commit()
        return IngestResult(source=abs_str, skipped=True)

    parsed = parse(path)
    pieces: list[ParsedSection] = []
    for section in parsed.sections:
        pieces.extend(
            split_section(
                section,
                target_tokens=512,
                max_tokens=1024,
            )
        )
    pieces = list(
        merge_small_chunks(pieces, target_tokens=512, max_tokens=1024)
    )

    if not pieces:
        return IngestResult(source=abs_str, chunks_inserted=0)

    texts = [p.text for p in pieces]
    embeddings = embed_texts(texts, cfg)
    if len(embeddings) != len(pieces):
        raise RuntimeError(
            f"Embedding count mismatch: {len(embeddings)} vs {len(pieces)}"
        )

    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    src_type = source_type(path)

    with transaction(conn):
        if row:
            doc_id = conn.execute(
                "SELECT id FROM documents WHERE source = ?", (abs_str,)
            ).fetchone()[0]
            # Order matters: vec_chunks delete reads chunks via subquery, so
            # it must run BEFORE the chunks delete. The chunks delete then
            # fires the FTS sync trigger.
            conn.execute(
                "DELETE FROM vec_chunks WHERE rowid IN (SELECT id FROM chunks WHERE document_id = ?)",
                (doc_id,),
            )
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
            conn.execute(
                "UPDATE documents SET content_hash = ?, mtime = ?, title = ?, ingested_at = ? WHERE id = ?",
                (digest, mtime, parsed.title, now, doc_id),
            )
        else:
            cur = conn.execute(
                "INSERT INTO documents(source, source_type, content_hash, mtime, title, ingested_at) "
                "VALUES (?,?,?,?,?,?)",
                (abs_str, src_type, digest, mtime, parsed.title, now),
            )
            doc_id = cur.lastrowid

        inserted = 0
        for ordinal, (piece, vec) in enumerate(zip(pieces, embeddings, strict=True)):
            cur = conn.execute(
                "INSERT INTO chunks(document_id, ordinal, text, page, heading_path, token_count) "
                "VALUES (?,?,?,?,?,?)",
                (
                    doc_id,
                    ordinal,
                    piece.text,
                    piece.page,
                    piece.heading_path,
                    count_tokens(piece.text),
                ),
            )
            chunk_id = cur.lastrowid
            conn.execute(
                "INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
                (chunk_id, _serialize_vec(vec)),
            )
            inserted += 1

    return IngestResult(source=abs_str, chunks_inserted=inserted)

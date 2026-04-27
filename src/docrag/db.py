"""SQLite connection management and schema bootstrap."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import sqlite_vec

from docrag.config import Config

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def open_db(cfg: Config) -> sqlite3.Connection:
    """Open or create the SQLite database, load sqlite-vec, and enable FKs."""
    cfg.home.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(cfg.db_path)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_schema(conn: sqlite3.Connection, *, embedding_dim: int) -> None:
    """Apply the schema. Idempotent."""
    sql = _SCHEMA_PATH.read_text()
    conn.executescript(sql)
    conn.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks "
        f"USING vec0(embedding float[{embedding_dim}])"
    )
    conn.commit()


@contextmanager
def transaction(conn: sqlite3.Connection):
    """Atomic transaction context manager."""
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise

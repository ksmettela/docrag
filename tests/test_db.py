from docrag.config import Config
from docrag.db import open_db, init_schema


def test_init_schema_creates_tables(docrag_home):
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)

    tables = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table','virtual')"
    )}
    assert "documents" in tables
    assert "chunks" in tables
    assert "chunks_fts" in tables
    assert "vec_chunks" in tables


def test_init_schema_is_idempotent(docrag_home):
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)
    init_schema(conn, embedding_dim=cfg.embedding_dim)
    # No exception = pass


def test_fts_trigger_inserts_on_chunk_insert(docrag_home):
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)

    conn.execute(
        "INSERT INTO documents(source, source_type, content_hash, ingested_at) "
        "VALUES (?, ?, ?, ?)",
        ("/x.md", "md", "abc", "2026-04-27T00:00:00"),
    )
    doc_id = conn.execute("SELECT id FROM documents").fetchone()[0]
    conn.execute(
        "INSERT INTO chunks(document_id, ordinal, text, token_count) VALUES (?,?,?,?)",
        (doc_id, 0, "hello world", 2),
    )
    rows = list(conn.execute("SELECT text FROM chunks_fts"))
    assert [r["text"] for r in rows] == ["hello world"]

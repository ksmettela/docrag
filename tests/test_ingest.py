import pytest

from docrag.config import Config
from docrag.db import init_schema, open_db
from docrag.ingest import ingest_file


FIXTURES = __file__.replace("test_ingest.py", "fixtures")


@pytest.mark.integration
def test_ingest_text_file_creates_document_and_chunks(docrag_home):
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)

    result = ingest_file(f"{FIXTURES}/sample.txt", conn, cfg)

    assert result.chunks_inserted >= 1
    docs = list(conn.execute("SELECT source, source_type FROM documents"))
    assert len(docs) == 1
    assert docs[0]["source_type"] == "txt"
    chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    fts_count = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
    vec_count = conn.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0]
    assert chunk_count == fts_count == vec_count


@pytest.mark.integration
def test_ingest_unchanged_file_is_skipped(docrag_home):
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)

    r1 = ingest_file(f"{FIXTURES}/sample.txt", conn, cfg)
    r2 = ingest_file(f"{FIXTURES}/sample.txt", conn, cfg)

    assert r1.chunks_inserted >= 1
    assert r2.skipped is True


@pytest.mark.integration
def test_ingest_pdf_preserves_page_numbers(docrag_home):
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)

    ingest_file(f"{FIXTURES}/sample.pdf", conn, cfg)
    pages = sorted(
        row[0] for row in conn.execute("SELECT page FROM chunks WHERE page IS NOT NULL")
    )
    assert pages[0] == 1
    assert pages[-1] == 2


@pytest.mark.integration
def test_reingest_changed_file_does_not_leak_vec_chunks(docrag_home, tmp_path):
    """Regression: re-ingesting a *changed* file must purge old vec_chunks.

    The bug was that ingest deleted from `chunks` first and then ran
    `DELETE FROM vec_chunks WHERE rowid IN (SELECT id FROM chunks ...)`,
    but by then `chunks` was empty so 0 vec rows were deleted. This test
    asserts the count invariant `chunks == fts == vec_chunks` survives a
    content-changing re-ingest.
    """
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)

    p = tmp_path / "doc.txt"
    p.write_text("First version content. " * 50)
    r1 = ingest_file(p, conn, cfg)
    assert r1.chunks_inserted >= 1

    # Modify content so the hash changes; re-ingest.
    p.write_text("Completely different second version. " * 80)
    r2 = ingest_file(p, conn, cfg)
    assert r2.skipped is False
    assert r2.chunks_inserted >= 1

    # Single document, and the three indexes must agree.
    doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    fts_count = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
    vec_count = conn.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0]
    assert doc_count == 1
    assert chunk_count == fts_count == vec_count

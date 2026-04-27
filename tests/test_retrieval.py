from pathlib import Path
import pytest

from docrag.config import Config
from docrag.db import init_schema, open_db
from docrag.ingest import ingest_file
from docrag.retrieval.fts import fts_search
from docrag.retrieval.vector import vector_search

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def seeded_conn(docrag_home):
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)
    ingest_file(FIXTURES / "sample.md", conn, cfg)
    ingest_file(FIXTURES / "sample.pdf", conn, cfg)
    return conn, cfg


@pytest.mark.integration
def test_vector_search_returns_chunk_ids(seeded_conn):
    conn, cfg = seeded_conn
    hits = vector_search("apples", conn, cfg, top_k=5)
    assert len(hits) > 0
    assert all("chunk_id" in h and "score" in h and "text" in h for h in hits)


@pytest.mark.integration
def test_vector_search_apples_ranks_pdf_page1_high(seeded_conn):
    conn, cfg = seeded_conn
    hits = vector_search("apples", conn, cfg, top_k=3)
    top_text = hits[0]["text"]
    assert "apples" in top_text.lower()


@pytest.mark.integration
def test_fts_search_finds_keyword_match(seeded_conn):
    conn, _ = seeded_conn
    hits = fts_search("Homebrew", conn, top_k=5)
    assert any("Homebrew" in h["text"] for h in hits)


@pytest.mark.integration
def test_fts_search_returns_score(seeded_conn):
    conn, _ = seeded_conn
    hits = fts_search("apples", conn, top_k=5)
    assert all("chunk_id" in h and "score" in h for h in hits)


from docrag.retrieval import hybrid_search


@pytest.mark.integration
def test_hybrid_search_returns_top_k(seeded_conn):
    conn, cfg = seeded_conn
    hits = hybrid_search("apples", conn, cfg, top_k=5)
    assert 1 <= len(hits) <= 5
    # Result must include text content for the LLM
    assert all("text" in h and "source" in h for h in hits)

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


@pytest.mark.integration
def test_hybrid_search_candidate_k_widens_pool(seeded_conn, monkeypatch):
    """`candidate_k` must control the per-retriever fan-out separately
    from `top_k`. Spy on the calls into vector_search/fts_search to confirm
    both receive `candidate_k`, not `top_k`."""
    conn, cfg = seeded_conn
    seen: list[tuple[str, int]] = []

    from docrag.retrieval import vector as vec_mod
    from docrag.retrieval import fts as fts_mod
    import docrag.retrieval as retrieval_pkg

    real_vec = vec_mod.vector_search
    real_fts = fts_mod.fts_search

    def spy_vec(q, c, cf, *, top_k):
        seen.append(("vec", top_k))
        return real_vec(q, c, cf, top_k=top_k)

    def spy_fts(q, c, *, top_k):
        seen.append(("fts", top_k))
        return real_fts(q, c, top_k=top_k)

    monkeypatch.setattr(retrieval_pkg, "vector_search", spy_vec)
    monkeypatch.setattr(retrieval_pkg, "fts_search", spy_fts)

    hits = hybrid_search("apples", conn, cfg, top_k=2, candidate_k=15)
    assert len(hits) <= 2
    assert ("vec", 15) in seen
    assert ("fts", 15) in seen


def test_hybrid_search_candidate_k_floor_documented():
    """The floor logic (`candidate_k < top_k → candidate_k = top_k`) is
    intentional documentation that fusion can't return more than it sees.
    Pinned via source-inspection so a future refactor doesn't silently
    drop it."""
    import inspect
    from docrag.retrieval import hybrid_search as _hs

    src = inspect.getsource(_hs)
    assert "candidate_k < top_k" in src
    assert "candidate_k = top_k" in src

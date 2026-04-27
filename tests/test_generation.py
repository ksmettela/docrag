from docrag.generation.citations import resolve_citations


def test_resolve_citations_finds_markers():
    answer = "The setup uses Homebrew [1] and config files [2]."
    hits = [
        {"chunk_id": 11, "source": "/x.md", "page": None, "text": "Use Homebrew."},
        {"chunk_id": 22, "source": "/y.md", "page": 3, "text": "Edit config."},
        {"chunk_id": 33, "source": "/z.md", "page": None, "text": "Unrelated."},
    ]
    cites = resolve_citations(answer, hits)
    assert len(cites) == 2
    assert cites[0]["marker"] == 1
    assert cites[0]["source"] == "/x.md"
    assert cites[1]["marker"] == 2
    assert cites[1]["page"] == 3


def test_resolve_citations_handles_missing_markers():
    answer = "No citation in this answer."
    hits = [{"chunk_id": 1, "source": "/x.md", "page": None, "text": "x"}]
    assert resolve_citations(answer, hits) == []


def test_resolve_citations_dedupes_repeated_marker():
    answer = "First [1]. Then [1] again."
    hits = [{"chunk_id": 1, "source": "/x.md", "page": None, "text": "x"}]
    cites = resolve_citations(answer, hits)
    assert len(cites) == 1
    assert cites[0]["marker"] == 1


def test_resolve_citations_ignores_out_of_range():
    answer = "Bad ref [9]."
    hits = [{"chunk_id": 1, "source": "/x.md", "page": None, "text": "x"}]
    assert resolve_citations(answer, hits) == []

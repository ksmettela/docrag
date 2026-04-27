import pytest

from docrag.config import Config
from docrag.embeddings.ollama import embed_texts


@pytest.mark.integration
def test_embed_texts_returns_correct_dim(docrag_home):
    cfg = Config.load()
    vecs = embed_texts(["hello world", "another text"], cfg)
    assert len(vecs) == 2
    assert len(vecs[0]) == cfg.embedding_dim
    assert all(isinstance(x, float) for x in vecs[0])


@pytest.mark.integration
def test_embed_texts_empty_input(docrag_home):
    cfg = Config.load()
    assert embed_texts([], cfg) == []

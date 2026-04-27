from pathlib import Path
import os

import pytest

from docrag.config import Config


def test_default_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCRAG_HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    cfg = Config.load()
    assert cfg.home == tmp_path
    assert cfg.db_path == tmp_path / "store.db"
    assert cfg.anthropic_api_key == "test-key"
    assert cfg.embedding_model == "nomic-embed-text"
    assert cfg.embedding_dim == 768
    assert cfg.generation_model.startswith("claude-")


def test_missing_anthropic_key_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCRAG_HOME", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        Config.load()

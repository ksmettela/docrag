import os
from pathlib import Path

import pytest


@pytest.fixture
def docrag_home(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCRAG_HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    return tmp_path

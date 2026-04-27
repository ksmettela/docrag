"""Runtime configuration loaded from env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    home: Path
    db_path: Path
    anthropic_api_key: str
    embedding_model: str
    embedding_dim: int
    generation_model: str
    ollama_host: str

    @classmethod
    def load(cls) -> "Config":
        load_dotenv()
        home = Path(os.environ.get("DOCRAG_HOME", Path.home() / ".docrag")).expanduser()
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Add it to .env or export it."
            )
        return cls(
            home=home,
            db_path=home / "store.db",
            anthropic_api_key=api_key,
            embedding_model=os.environ.get("DOCRAG_EMBED_MODEL", "nomic-embed-text"),
            embedding_dim=int(os.environ.get("DOCRAG_EMBED_DIM", "768")),
            generation_model=os.environ.get("DOCRAG_GEN_MODEL", "claude-sonnet-4-6"),
            ollama_host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        )

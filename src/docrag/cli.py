"""docrag CLI entry point."""

from __future__ import annotations

import typer

from docrag.config import Config
from docrag.db import init_schema, open_db

app = typer.Typer(help="Local RAG over personal documents.")


@app.callback()
def _main() -> None:
    """docrag root command group."""


@app.command()
def init() -> None:
    """Initialize the document store at $DOCRAG_HOME (default ~/.docrag)."""
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)
    typer.echo(f"Initialized {cfg.db_path}")


if __name__ == "__main__":
    app()

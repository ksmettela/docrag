"""docrag CLI entry point."""

from __future__ import annotations

from pathlib import Path

import typer

from docrag.config import Config
from docrag.db import init_schema, open_db
from docrag.ingest import ingest_file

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


@app.command()
def add(paths: list[Path]) -> None:
    """Ingest one or more files into the document store."""
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)

    for raw in paths:
        path = Path(raw)
        if not path.exists():
            typer.echo(f"skip (missing): {path}", err=True)
            continue
        result = ingest_file(path, conn, cfg)
        if result.skipped:
            typer.echo(f"skip (unchanged): {path}")
        else:
            typer.echo(f"added {path} ({result.chunks_inserted} chunks)")


if __name__ == "__main__":
    app()

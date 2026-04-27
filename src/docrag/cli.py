"""docrag CLI entry point."""

from __future__ import annotations

from pathlib import Path

import typer

from docrag.config import Config
from docrag.db import init_schema, open_db
from docrag.ingest import ingest_file
from docrag.retrieval import hybrid_search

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


@app.command()
def search(question: str, top_k: int = 5) -> None:
    """Hybrid retrieval only — useful for debugging without the LLM."""
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)
    hits = hybrid_search(question, conn, cfg, top_k=top_k)
    if not hits:
        typer.echo("no results")
        return
    for i, h in enumerate(hits, start=1):
        page = f" p.{h['page']}" if h.get("page") else ""
        head = f" [{h['heading_path']}]" if h.get("heading_path") else ""
        typer.echo(f"\n[{i}] {h['source']}{page}{head}")
        snippet = h["text"][:240].replace("\n", " ")
        typer.echo(f"    {snippet}{'…' if len(h['text']) > 240 else ''}")


if __name__ == "__main__":
    app()

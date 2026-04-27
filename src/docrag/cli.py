"""docrag CLI entry point."""

from __future__ import annotations

from pathlib import Path

import typer

from docrag.config import Config
from docrag.db import init_schema, open_db
from docrag.generation.citations import resolve_citations
from docrag.generation.client import generate_answer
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


@app.command()
def ask(question: str, top_k: int = 5) -> None:
    """Retrieve context and ask Claude — full RAG pipeline."""
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)

    hits = hybrid_search(question, conn, cfg, top_k=top_k)
    if not hits:
        typer.echo("No relevant documents found. Have you run `rag add`?")
        raise typer.Exit(code=1)

    answer_chunks: list[str] = []
    for token in generate_answer(question, hits, cfg):
        typer.echo(token, nl=False)
        answer_chunks.append(token)
    typer.echo()  # final newline

    answer = "".join(answer_chunks)
    citations = resolve_citations(answer, hits)
    if citations:
        typer.echo("\nSources:")
        for c in citations:
            page = f" p.{c['page']}" if c.get("page") else ""
            typer.echo(f"  [{c['marker']}] {c['source']}{page}")


@app.command(name="list")
def list_docs() -> None:
    """List ingested documents."""
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)
    rows = list(
        conn.execute(
            "SELECT source, source_type, ingested_at, "
            "(SELECT COUNT(*) FROM chunks c WHERE c.document_id = documents.id) AS chunks "
            "FROM documents ORDER BY ingested_at DESC"
        )
    )
    if not rows:
        typer.echo("(no documents)")
        return
    for r in rows:
        typer.echo(f"{r['source']}  ({r['source_type']}, {r['chunks']} chunks)")


@app.command()
def remove(source: str) -> None:
    """Remove a document and all its chunks. Pass an absolute path or URL."""
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)
    abs_source = str(Path(source).resolve()) if Path(source).exists() else source
    row = conn.execute(
        "SELECT id FROM documents WHERE source = ?", (abs_source,)
    ).fetchone()
    if row is None:
        typer.echo(f"not found: {abs_source}", err=True)
        raise typer.Exit(code=1)
    doc_id = row[0]
    with conn:  # transaction
        conn.execute(
            "DELETE FROM vec_chunks WHERE rowid IN (SELECT id FROM chunks WHERE document_id = ?)",
            (doc_id,),
        )
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    typer.echo(f"removed {abs_source}")


if __name__ == "__main__":
    app()

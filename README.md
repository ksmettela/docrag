# docrag

Local RAG over personal documents (PDFs, markdown, HTML, text). Single-user,
runs on your machine. Embeddings via Ollama (`nomic-embed-text`); generation
via Anthropic Claude.

See [`docs/superpowers/specs/2026-04-27-docrag-design.md`](docs/superpowers/specs/2026-04-27-docrag-design.md)
for the design spec and [`docs/superpowers/plans/2026-04-27-docrag-mvp.md`](docs/superpowers/plans/2026-04-27-docrag-mvp.md)
for the implementation plan.

## Setup

One-time:

```bash
brew install ollama uv          # if you don't have them
ollama pull nomic-embed-text    # 274 MB, 768-dim embeddings
cp .env.example .env            # then edit and add your ANTHROPIC_API_KEY
uv sync                         # installs all deps + downloads torch for the reranker
```

Initialize the document store:

```bash
uv run rag init
```

This creates `~/.docrag/store.db` (override location via `DOCRAG_HOME`).

## Usage

Ingest one or many files (mix any of: `.pdf`, `.md`, `.html`, `.txt`):

```bash
uv run rag add ~/Documents/notes/*.md
uv run rag add ~/Documents/papers/transformers.pdf
```

List what's been ingested:

```bash
uv run rag list
```

Debug retrieval without an LLM call:

```bash
uv run rag search "what is RRF"
```

Ask a question — full RAG pipeline (retrieve + Claude + citations):

```bash
uv run rag ask "what did I write about scaling laws?"
```

Remove a document and its chunks:

```bash
uv run rag remove /absolute/path/to/file.md
```

## How it works

1. **Ingestion**: parse → split into ~512-token chunks (paragraph-aware, one section
   per PDF page) → merge small adjacent chunks (within page, optionally across
   headings if combined < 50% of target) → embed via Ollama → store in SQLite.
2. **Retrieval**: hybrid search — top-20 cosine via [`sqlite-vec`](https://github.com/asg017/sqlite-vec)
   + top-20 BM25 via FTS5, fused with Reciprocal Rank Fusion (k=60) → top-5 chunks.
3. **Generation**: Claude Sonnet streams an answer using only the retrieved
   chunks, with `[N]` citation markers resolved back to file paths in the output.

## Development

```bash
uv run pytest             # full test suite
uv run pytest -m smoke    # end-to-end LLM smoke test (needs Anthropic API key)
```

## Status

MVP complete (phases 1-5 of the plan). Reranker, web UI, folder watcher, and
URL ingestion are deferred to a follow-up plan.

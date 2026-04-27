# docrag — Design Spec

- **Date:** 2026-04-27
- **Status:** Approved (brainstorming phase complete; pending implementation plan)
- **Author:** Kumar Swamy Mettela (with Claude Code, learning + explanatory mode)
- **Project location:** `/Users/kumarswamymettela/Downloads/Side-Projects/docrag/`

---

## 1. Goal

Build a local, single-user Retrieval-Augmented Generation system over a personal corpus
of mixed documents (PDFs, markdown notes, HTML/web articles, plain text), roughly
1000 documents in total. The system must be usable from both a CLI and a minimal
local web UI, with high-quality answers and citations linking back to the source.

This is also a learning project: the implementation will hand four small, consequential
files to the user (chunk merging, RRF fusion, system prompt, merge tests) so the user
shapes the parts of the system that have no canonical right answer.

## 2. Non-goals

The following are explicitly out of scope for v1:

- Multi-user, authentication, multi-tenancy.
- Conversation memory across queries (start stateless; revisit only if missed).
- Document-level summarisation or map-reduce over the whole corpus.
- LLM-based reranking (cross-encoder is sufficient and cheaper).
- A general-purpose web crawler. `rag add-url` handles a single URL at a time.
- Metadata filters in the query UI (date range, source type, folder). Easy to add
  later; not in v1.
- Cloud deployment, hosting, packaging for distribution.

## 3. Constraints and decisions

| Decision | Choice | Why |
|---|---|---|
| Deployment | Local single-user, single machine | Stated requirement |
| Storage | SQLite + `sqlite-vec` + FTS5 | Single-file, zero-server, supports hybrid search natively, scales to millions of vectors on a laptop |
| Embeddings | Local via Ollama (`nomic-embed-text`, 768-dim) | Privacy + zero per-query cost; quality gap to cloud is small |
| Generation | Anthropic API (Claude Sonnet 4.6 default; Haiku 4.5 via flag) | Best answer quality; user already lives in the Claude ecosystem |
| Reranker | Local cross-encoder (`bge-reranker-base`) | Highest single-step quality lift; toggleable via `--no-rerank` |
| Hybrid search | Vector + BM25/FTS5 merged via Reciprocal Rank Fusion (`k=60`) | RRF beats hand-tuned score normalisation; tiny implementation |
| Chunking | Format-specific parsers, then ~512-token chunks with 50-token overlap; never cross page boundaries (PDF) or top-level headers (md) | Format-blind splitters destroy retrieval quality |
| Language | Python 3.11 | Best ecosystem for embedding models, parsers, chunking |
| CLI framework | `typer` | Concise, type-driven, pairs naturally with FastAPI |
| Web framework | FastAPI + SSE for streaming | Standard, well-supported, minimal |
| Frontend | Single `index.html` with vanilla JS + CSS, ~250 lines | Full UX control, near-zero dependencies, all-in-one file |
| Ingestion model | Manual `rag add` + `rag add-url` + optional `rag watch <folder>` | Best-of-both: explicit one-offs plus drop-in folder for bulk |
| Dependency tooling | `uv` + `pyproject.toml` | Fast, modern, project-local |
| LangChain / LlamaIndex | Not used | Hides exactly the parts the user wants to learn |

## 4. Architecture

### 4.1 Layers

```
┌─────────────────────────────────────────────────────────────┐
│  CLI  (rag add / rag ask / rag watch / rag reindex)         │
│  Web  (FastAPI :8000 + index.html chat UI)                  │
└──────────────────┬───────────────────┬──────────────────────┘
                   │                   │
                   ▼                   ▼
        ┌──────────────────┐  ┌───────────────────┐
        │  Ingestion       │  │  Query            │
        │  - parse         │  │  - hybrid search  │
        │  - chunk         │  │  - rerank         │
        │  - embed         │  │  - prompt build   │
        │  - store         │  │  - LLM call       │
        └──────────┬───────┘  └─────────┬─────────┘
                   │                    │
                   └────────┬───────────┘
                            ▼
                  ┌─────────────────────┐
                  │  store/  (SQLite)   │
                  │  - documents        │
                  │  - chunks (FTS5)    │
                  │  - vec_chunks (vec) │
                  └─────────────────────┘

        Ollama (local, embedding only)    Anthropic API (generation)
```

The architecture is deliberately layered so each layer can be tested without the
layer above. In particular, retrieval is testable without an LLM, which is what
keeps RAG quality measurable instead of vibes-based.

### 4.2 Single-query data flow

1. **Question** is embedded locally via Ollama (`nomic-embed-text`).
2. **Hybrid retrieve**: top-20 from `vec_chunks` (cosine) + top-20 from `chunks_fts`
   (BM25), merged via Reciprocal Rank Fusion → top-20 unique chunks.
3. **Rerank**: cross-encoder (`bge-reranker-base`) reads (question, chunk) pairs
   and returns the top-5 most relevant.
4. **Prompt build**: system prompt + 5 chunks marked `[1]`, `[2]`, ... with `source`
   and `page` metadata + the user's question.
5. **Generate**: Claude Sonnet 4.6 streams tokens back via Anthropic SDK.
6. **Citation extraction**: response is post-processed to resolve `[N]` markers to
   `{source, page, snippet}` and returned to the UI for clickable rendering.

### 4.3 User-visible commands

```
rag init                        # idempotent; creates ~/.docrag/store.db with schema
rag add <paths>...              # ingest one or more files (globs ok)
rag add-url <url>               # fetch + parse + ingest a single web article
rag watch <folder>              # runs in foreground; auto-ingest on add/edit/delete
rag ask <question>              # answer with citations, terminal output
rag search <question>           # retrieval-only debug command (no LLM)
rag reindex                     # rebuild FTS + vec from chunks (rare; safety net)
rag serve                       # start FastAPI on localhost:8000
rag list                        # list ingested documents
rag remove <path-or-url>        # purge a document and all its chunks
```

## 5. Storage schema

One SQLite file at `~/.docrag/store.db`. Three logical tables plus two virtual
ones:

```sql
documents
  id              INTEGER PK
  source          TEXT          -- absolute file path or URL
  source_type     TEXT          -- 'pdf' | 'md' | 'html' | 'txt'
  content_hash    TEXT          -- sha256 of raw bytes; lets us skip unchanged files
  mtime           REAL          -- file mtime; cheap pre-check before hashing
  title           TEXT          -- best-effort from PDF metadata / first H1 / <title>
  ingested_at     TEXT          -- ISO timestamp
  UNIQUE(source)

chunks
  id              INTEGER PK
  document_id     INTEGER FK
  ordinal         INTEGER       -- 0,1,2... order within document
  text            TEXT          -- the chunk content
  page            INTEGER       -- nullable; PDF page if applicable
  heading_path    TEXT          -- nullable; e.g. "Setup > Install > macOS" for markdown
  token_count     INTEGER

chunks_fts        (FTS5 virtual table over chunks.text + heading_path)
vec_chunks        (sqlite-vec virtual table; rowid = chunks.id; 768-dim embedding)
```

Invariants:

- A `chunks` row never exists without a corresponding row in both `chunks_fts` and
  `vec_chunks`. Inserts and deletes happen inside a single transaction per document.
- Re-ingesting an existing `source` purges all old chunks (and their FTS + vec
  rows) before inserting new ones, in the same transaction.
- `content_hash` is computed before parse; if it matches the stored hash, the file
  is skipped entirely. `mtime` is checked first as a cheaper pre-filter.

## 6. Components

### 6.1 Parsers (`src/docrag/parsers/`)

One function per file type. Each returns the same `ParsedDocument` dataclass:

```python
@dataclass
class ParsedSection:
    text: str
    page: int | None = None          # PDF only
    heading_path: str | None = None  # markdown / html only

@dataclass
class ParsedDocument:
    title: str | None
    sections: list[ParsedSection]
```

| Type | Library | Notes |
|---|---|---|
| PDF | `pymupdf` | Fast, decent layout; one ParsedSection per page. |
| Markdown | `markdown-it-py` | AST walk; sections rooted at `##` headers; track full heading path. |
| HTML / URL | `trafilatura` → markdown | Then dispatch to markdown parser. |
| Plain text | identity | Whole document as one section. |

Dispatch by file extension in `parsers/__init__.py`. Unknown extensions raise a
descriptive error rather than silently treating as text.

### 6.2 Chunking (`src/docrag/chunking/`)

- `tokenize.py` — `tiktoken` (cl100k_base) for token counting. Not the model's true
  tokenizer, but a fine proxy for "how big is this chunk roughly".
- `split.py` — turns `ParsedSection`s into preliminary chunks, paragraph-aware,
  respecting page and top-level header boundaries.
- `merge.py` — **⭐ user-written contribution.** Merge undersized adjacent chunks
  up to a target token count. The policy decision (always-merge vs preserve-
  boundaries) is left to the user. Function signature, neighbouring code, and
  tests will be in place; user writes the body (5–15 lines).

Chunk targets: ~512 tokens, 50-token overlap, hard ceiling 1024.

### 6.3 Embeddings (`src/docrag/embeddings/`)

- `ollama.py` — HTTP client to Ollama's `/api/embeddings`, batched 32 chunks per
  call. Retries with exponential backoff on connection errors. Ollama is
  considered a hard dependency; absence raises a setup error pointing at the
  install instructions.
- `reranker.py` — cross-encoder client using `sentence-transformers` with the
  `BAAI/bge-reranker-base` model (Ollama does not currently serve cross-encoders
  natively). Loaded lazily on first use to keep startup fast. Toggleable via
  `--no-rerank` flag and an API parameter; users who want to avoid the torch
  dependency can disable globally via config.

Embedding model is `nomic-embed-text` (768-dim). Treated as a schema decision —
changing it requires reindexing the entire corpus, and the migration path is
"use a fresh `~/.docrag/` directory and re-ingest."

### 6.4 Ingestion orchestrator (`src/docrag/ingest.py`)

For each file:

1. mtime + hash check → already up-to-date? skip.
2. Parse via the right parser → `ParsedDocument`.
3. Chunk via `split.py` then `merge.py`.
4. Embed all chunks in batches.
5. In a single transaction: upsert document row, delete old chunks/fts/vec rows,
   insert new chunks/fts/vec rows.

Errors during embedding abort the transaction so the database never ends up with
chunks that have no vectors.

### 6.5 Watcher (`src/docrag/watcher.py`)

- `watchdog`-based observer on the watched folder.
- 1-second debounce per path to handle atomic-replace saves from editors.
- After debounce, falls through to the same hash-check + ingest path as `rag add`.
- On delete events, purges the corresponding document.
- The watcher is the most fragile component; it is acceptable for users to fall
  back to manual `rag add` if they hit edge cases.

### 6.6 Retrieval (`src/docrag/retrieval/`)

- `vector.py` — embed query, run sqlite-vec cosine query, return top-K with
  metadata.
- `fts.py` — run FTS5 BM25 query against `chunks_fts`.
- `fuse.py` — **⭐ user-written contribution.** Reciprocal Rank Fusion: given two
  ranked lists of chunk IDs and constant `k=60`, return a single ranked list
  using `score(c) = Σ 1/(k + rank_i(c))`. Tests provided.

Default top-K from each subsearch: 20. Default fused output: top-20. Default
post-rerank output: 5.

### 6.7 Generation (`src/docrag/generation/`)

- `client.py` — Anthropic SDK wrapper. Streaming via the SDK's streaming helpers.
  Default model `claude-sonnet-4-6`, override via `--model haiku` (resolves to
  `claude-haiku-4-5-20251001`).
- `prompts.py` — **⭐ user-written contribution.** System prompt for personal-doc
  RAG. Defaults from common libraries are too generic; user iterates.
- `citations.py` — find `[N]` markers in the response, resolve to
  `{source, page, snippet}`, return alongside the answer text.

Prompt structure:

```
[system prompt]

You have been given the following retrieved excerpts from the user's personal
document corpus.

[1] source: <path>, page: <n>
<chunk text>

[2] source: <path>
<chunk text>

...

User question: <question>

Answer the question using only the excerpts. Cite using [N] markers.
If the excerpts don't contain the answer, say so plainly.
```

### 6.8 API (`src/docrag/api/`)

- `server.py` — FastAPI app with the endpoints below. SSE for streaming via
  `sse-starlette`. Mounts `static/` for the frontend.
- `static/index.html` — single file, embedded CSS + vanilla JS using
  `EventSource` for streaming. Two views: chat (default) and library (manage
  ingested docs, drag-drop add, delete).

```
POST   /ask            { question: string, model?: string, no_rerank?: bool }
                       → SSE stream of token + final {citations: [...]}
POST   /ingest         { paths: string[] }                  → background job id
POST   /ingest-url     { url: string }                      → background job id
GET    /jobs/{id}                                            → status + log
GET    /documents                                            → list
DELETE /documents/{id}                                       → purge
GET    /                                                     → serves index.html
```

### 6.9 CLI (`src/docrag/cli.py`)

`typer`-based, one command per user-visible action above. Commands share a single
config object loaded from env (`ANTHROPIC_API_KEY`, optional `DOCRAG_HOME` for
the SQLite file location).

## 7. Project layout

```
docrag/
├── pyproject.toml              # uv-managed; deps + console_scripts
├── README.md
├── .python-version             # 3.11
├── .env.example                # ANTHROPIC_API_KEY
├── .gitignore
│
├── src/docrag/
│   ├── __init__.py
│   ├── config.py
│   ├── db.py
│   ├── schema.sql
│   │
│   ├── parsers/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── pdf.py
│   │   ├── markdown.py
│   │   ├── html.py
│   │   └── text.py
│   │
│   ├── chunking/
│   │   ├── tokenize.py
│   │   ├── split.py
│   │   └── merge.py            # ⭐ learning-mode
│   │
│   ├── embeddings/
│   │   ├── ollama.py
│   │   └── reranker.py
│   │
│   ├── ingest.py
│   ├── watcher.py
│   │
│   ├── retrieval/
│   │   ├── vector.py
│   │   ├── fts.py
│   │   └── fuse.py             # ⭐ learning-mode
│   │
│   ├── generation/
│   │   ├── client.py
│   │   ├── prompts.py          # ⭐ learning-mode
│   │   └── citations.py
│   │
│   ├── api/
│   │   ├── server.py
│   │   └── static/
│   │       └── index.html
│   │
│   └── cli.py
│
└── tests/
    ├── fixtures/
    ├── test_parsers.py
    ├── test_chunking.py        # ⭐ learning-mode (writing the merge tests)
    ├── test_db.py
    ├── test_retrieval.py
    ├── test_fuse.py            # ⭐ learning-mode
    ├── test_ingest_e2e.py
    └── test_api.py
```

## 8. Dependencies

```toml
[project]
dependencies = [
  # core
  "anthropic>=0.39",
  "ollama>=0.4",
  "sqlite-vec>=0.1.6",
  "tiktoken>=0.7",

  # parsing
  "pymupdf>=1.24",
  "markdown-it-py>=3",
  "trafilatura>=1.12",

  # reranker
  "sentence-transformers>=3.0",

  # CLI / API / watcher
  "typer>=0.12",
  "fastapi>=0.115",
  "uvicorn[standard]>=0.32",
  "sse-starlette>=2.1",
  "watchdog>=5",
  "python-dotenv>=1",
]

[project.optional-dependencies]
dev = ["pytest>=8", "pytest-asyncio>=0.24", "httpx>=0.27", "ruff>=0.7"]
```

## 9. External setup (one-time)

```
1. brew install ollama
2. ollama pull nomic-embed-text          # 274 MB
3. cp .env.example .env && edit ANTHROPIC_API_KEY
4. uv sync                                # also pulls torch via sentence-transformers
5. rag init                               # creates ~/.docrag/store.db with schema
```

The reranker model (`BAAI/bge-reranker-base`, ~290 MB) is downloaded
automatically by `sentence-transformers` on first `rag ask` invocation and
cached in `~/.cache/huggingface/`.

## 10. Testing strategy

Three tiers, structured to mirror the layered architecture.

### Tier 1 — Unit (fast, no external deps)

Run on every save.

- Parsers: each parser × fixture file → assert sections, headings, page numbers.
- Chunking `merge.py`: synthetic sections → assert merge policy (validates the
  user's contribution).
- `fuse.py`: two ranked lists with known overlap → assert fused order matches
  RRF formula.
- Citations: regex/parser-level tests on synthetic LLM outputs.

### Tier 2 — Integration (need Ollama, no LLM)

Run before each commit.

- `test_ingest_e2e.py`: parse fixture → chunk → embed via real Ollama → store in
  temp SQLite → query → assert top-K chunk IDs match expected.
- Most important test in the project. Catches regressions in the chunk →
  retrieve loop where most RAG bugs hide.

### Tier 3 — Smoke (need Ollama + Anthropic API key)

Run manually, gated via `pytest.mark.smoke`.

- Ingest 5 fixture docs, ask a question whose answer is in doc 3, assert the
  response cites doc 3.

### Mocking policy

No mocks for Ollama or Anthropic. At this scale real calls are cheap and fast,
and mocks encourage testing what the code does instead of what the system does.

## 11. Build sequence

The implementation plan will follow this order. Each phase ships something
testable end-to-end.

1. Skeleton + DB — pyproject, schema, `rag init`, `db.py`, basic tests.
2. Parsers + chunking — all four parsers + chunking + `merge.py` (user handoff).
3. Embeddings + ingest — Ollama wiring, full `rag add` working with vec + FTS storage.
4. Retrieval — vector + FTS + RRF (user handoff). `rag search` debug command (no LLM).
5. Generation — Anthropic client, prompt (user handoff), citations. `rag ask` end-to-end.
6. Reranker — bolt onto retrieval, A/B comparable via `--no-rerank` flag.
7. Web UI — FastAPI + index.html + SSE streaming.
8. Watcher — `rag watch` with debounce + hash check.
9. URL ingestion — `rag add-url` via trafilatura.
10. Smoke test pass + README.

## 12. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Ollama dependency rejection / install friction | Document clearly; provide a `--check` command that verifies Ollama + models are available. |
| `sqlite-vec` is young | Acceptable at single-user scale; schema is SQL-standard so migration off it is feasible. |
| Watcher unreliability across editors | 1s debounce + content-hash gate. `rag watch` is optional; manual `rag add` is always available. |
| Re-embedding cost on model swap | Treat embedding model as a schema decision; document as such. |
| Prompt drift / poor answers | User-owned `prompts.py`. Retrieval-only `rag search` debug command lets the user separate retrieval bugs from prompt bugs. |
| PDF parsing quality on scanned docs | Out of scope for v1. Document that OCR'd PDFs are currently treated as native; user can pre-OCR with a separate tool. |

## 13. Learning-mode contribution points

Four files where the user writes the meaningful code (5–15 lines each):

1. `src/docrag/chunking/merge.py` — chunk-merging policy.
2. `src/docrag/retrieval/fuse.py` — Reciprocal Rank Fusion.
3. `src/docrag/generation/prompts.py` — system prompt.
4. `tests/test_chunking.py` — tests that validate `merge.py` (writing the tests
   forces explicit articulation of the merge policy).

Surrounding context, signatures, and adjacent tests will be in place; the user
writes the body and any iteration on the policy.

## 14. Open questions deferred to implementation

- Exact tokens-per-chunk and overlap (start at 512/50, tune during build).
- Whether to expose `top_k` in the public API (probably yes, default 5).
- Whether `rag watch` should run as a daemon or a foreground process (lean
  foreground for simplicity in v1).
- Frontend visual design (intentionally not designed yet — keep until UI phase).

---

**End of spec.** The implementation plan will be created next via the
`writing-plans` skill, taking this spec as input.

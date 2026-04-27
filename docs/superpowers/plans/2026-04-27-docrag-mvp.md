# docrag MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a working local RAG system that can ingest PDFs, markdown, HTML, and text files, store them in SQLite with hybrid search (vector + FTS5), and answer questions via Claude with citations — all from the command line.

**Architecture:** Layered Python package. CLI (`typer`) and ingestion/retrieval/generation modules talk to a single SQLite store using `sqlite-vec` for vectors and FTS5 for keyword search. Embeddings via local Ollama (`nomic-embed-text`); generation via the Anthropic API.

**Tech Stack:** Python 3.11, uv, typer, anthropic, ollama, sqlite-vec, tiktoken, pymupdf, markdown-it-py, trafilatura, pytest.

**Scope:** This plan covers spec phases 1-5 (skeleton → DB → parsers/chunking → ingest → retrieval → `rag ask`). The reranker, web UI, folder watcher, URL ingestion, and final polish (phases 6-10) will be a follow-up plan once the MVP is working.

**Reference spec:** [`docs/superpowers/specs/2026-04-27-docrag-design.md`](../specs/2026-04-27-docrag-design.md)

---

## File Structure

Files this plan creates, grouped by responsibility:

**Project root**
- `pyproject.toml` — uv-managed package config + console script entry point
- `.python-version` — pin to 3.11
- `.env.example` — `ANTHROPIC_API_KEY` placeholder
- `README.md` — minimal usage instructions

**`src/docrag/` core**
- `__init__.py` — empty
- `config.py` — paths, model names, env loading
- `db.py` — SQLite connection, schema bootstrap, transaction helper
- `schema.sql` — DDL for `documents`, `chunks`, `chunks_fts`, `vec_chunks`
- `cli.py` — typer entry point with `init`, `add`, `search`, `ask`, `list`, `remove`
- `ingest.py` — orchestrates parse → chunk → embed → store

**`src/docrag/parsers/`**
- `__init__.py` — dispatch by file extension
- `base.py` — `ParsedDocument`, `ParsedSection` dataclasses
- `text.py` — plain-text identity parser
- `markdown.py` — markdown-it-py AST walker
- `html.py` — trafilatura HTML extractor
- `pdf.py` — pymupdf wrapper, one section per page

**`src/docrag/chunking/`**
- `tokenize.py` — tiktoken-based token counter
- `split.py` — paragraph-/header-aware section splitter
- `merge.py` — ⭐ user-written: undersized-chunk merge policy

**`src/docrag/embeddings/`**
- `ollama.py` — batched embedding HTTP client

**`src/docrag/retrieval/`**
- `vector.py` — sqlite-vec cosine query
- `fts.py` — FTS5 BM25 query
- `fuse.py` — ⭐ user-written: Reciprocal Rank Fusion

**`src/docrag/generation/`**
- `client.py` — Anthropic SDK wrapper, streaming
- `prompts.py` — ⭐ user-written: system prompt + context format
- `citations.py` — `[N]` marker resolution

**`tests/`**
- `conftest.py` — shared fixtures (temp DB, sample corpus)
- `fixtures/sample.txt`, `sample.md`, `sample.html`, `sample.pdf`
- `test_db.py`, `test_parsers.py`, `test_chunking.py` (⭐), `test_fuse.py`, `test_retrieval.py`, `test_ingest.py`, `test_generation.py`

---

## Working directory convention

All paths are relative to `/Users/kumarswamymettela/Downloads/Side-Projects/docrag/`. Run all commands from that directory unless noted.

---

## Task 1: Project skeleton (pyproject, python-version, env)

**Files:**
- Create: `pyproject.toml`
- Create: `.python-version`
- Create: `.env.example`
- Create: `README.md`
- Create: `src/docrag/__init__.py`

- [ ] **Step 1: Verify Python 3.11 and uv are installed**

```bash
python3.11 --version
uv --version
```

Expected: both print versions. If `uv` is missing, install with `brew install uv`.

- [ ] **Step 2: Create `.python-version`**

File: `.python-version`

```
3.11
```

- [ ] **Step 3: Create `pyproject.toml`**

File: `pyproject.toml`

```toml
[project]
name = "docrag"
version = "0.1.0"
description = "Local RAG over personal documents"
requires-python = ">=3.11"
dependencies = [
    "anthropic>=0.39",
    "ollama>=0.4",
    "sqlite-vec>=0.1.6",
    "tiktoken>=0.7",
    "pymupdf>=1.24",
    "markdown-it-py>=3",
    "trafilatura>=1.12",
    "sentence-transformers>=3.0",
    "typer>=0.12",
    "fastapi>=0.115",
    "uvicorn[standard]>=0.32",
    "sse-starlette>=2.1",
    "watchdog>=5",
    "python-dotenv>=1",
]

[project.optional-dependencies]
dev = [
    "pytest>=8",
    "pytest-asyncio>=0.24",
    "httpx>=0.27",
    "ruff>=0.7",
]

[project.scripts]
rag = "docrag.cli:app"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/docrag"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = ["smoke: end-to-end test requiring Anthropic API key"]
```

- [ ] **Step 4: Create `.env.example`**

File: `.env.example`

```
ANTHROPIC_API_KEY=sk-ant-...
```

- [ ] **Step 5: Create empty package files**

```bash
mkdir -p src/docrag tests/fixtures
touch src/docrag/__init__.py tests/__init__.py
```

- [ ] **Step 6: Create minimal README**

File: `README.md`

```markdown
# docrag

Local RAG over personal documents. See `docs/superpowers/specs/2026-04-27-docrag-design.md`.

## Setup

1. `brew install ollama && ollama pull nomic-embed-text`
2. `cp .env.example .env` and add your Anthropic API key
3. `uv sync`
4. `uv run rag init`

## Usage

```bash
uv run rag add ~/Documents/notes/*.md
uv run rag ask "what did I write about X?"
```
```

- [ ] **Step 7: Run `uv sync` to install dependencies**

```bash
uv sync --extra dev
```

Expected: creates `.venv/`, installs all packages, no errors.

- [ ] **Step 8: Verify the package imports**

```bash
uv run python -c "import docrag; print('ok')"
```

Expected: `ok`.

- [ ] **Step 9: Commit**

```bash
git add pyproject.toml uv.lock .python-version .env.example README.md src/docrag/__init__.py tests/__init__.py
git commit -m "chore: project skeleton with deps and uv build"
```

---

## Task 2: Config module

**Files:**
- Create: `src/docrag/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

File: `tests/test_config.py`

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_config.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'docrag.config'`.

- [ ] **Step 3: Implement config**

File: `src/docrag/config.py`

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/test_config.py -v
```

Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/docrag/config.py tests/test_config.py
git commit -m "feat(config): env-loaded Config dataclass"
```

---

## Task 3: SQLite schema and DB module

**Files:**
- Create: `src/docrag/schema.sql`
- Create: `src/docrag/db.py`
- Create: `tests/test_db.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Create the schema file**

File: `src/docrag/schema.sql`

```sql
-- Core tables
CREATE TABLE IF NOT EXISTS documents (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    source        TEXT    NOT NULL UNIQUE,
    source_type   TEXT    NOT NULL,
    content_hash  TEXT    NOT NULL,
    mtime         REAL,
    title         TEXT,
    ingested_at   TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id   INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal       INTEGER NOT NULL,
    text          TEXT    NOT NULL,
    page          INTEGER,
    heading_path  TEXT,
    token_count   INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);

-- FTS5 virtual table over chunk text + heading path
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    heading_path,
    content='chunks',
    content_rowid='id'
);

-- Triggers to keep FTS5 in sync
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text, heading_path)
    VALUES (new.id, new.text, COALESCE(new.heading_path, ''));
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text, heading_path)
    VALUES ('delete', old.id, old.text, COALESCE(old.heading_path, ''));
END;
```

Note: the `vec_chunks` virtual table is created in code (sqlite-vec needs the
extension loaded first and the dimension is parameterised).

- [ ] **Step 2: Create shared test fixtures**

File: `tests/conftest.py`

```python
import os
from pathlib import Path

import pytest


@pytest.fixture
def docrag_home(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCRAG_HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    return tmp_path
```

- [ ] **Step 3: Write the failing test**

File: `tests/test_db.py`

```python
from docrag.config import Config
from docrag.db import open_db, init_schema


def test_init_schema_creates_tables(docrag_home):
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)

    tables = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table','virtual')"
    )}
    assert "documents" in tables
    assert "chunks" in tables
    assert "chunks_fts" in tables
    assert "vec_chunks" in tables


def test_init_schema_is_idempotent(docrag_home):
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)
    init_schema(conn, embedding_dim=cfg.embedding_dim)
    # No exception = pass


def test_fts_trigger_inserts_on_chunk_insert(docrag_home):
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)

    conn.execute(
        "INSERT INTO documents(source, source_type, content_hash, ingested_at) "
        "VALUES (?, ?, ?, ?)",
        ("/x.md", "md", "abc", "2026-04-27T00:00:00"),
    )
    doc_id = conn.execute("SELECT id FROM documents").fetchone()[0]
    conn.execute(
        "INSERT INTO chunks(document_id, ordinal, text, token_count) VALUES (?,?,?,?)",
        (doc_id, 0, "hello world", 2),
    )
    rows = list(conn.execute("SELECT text FROM chunks_fts"))
    assert rows == [("hello world",)]
```

- [ ] **Step 4: Run test to verify it fails**

```bash
uv run pytest tests/test_db.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'docrag.db'`.

- [ ] **Step 5: Implement `db.py`**

File: `src/docrag/db.py`

```python
"""SQLite connection management and schema bootstrap."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import sqlite_vec

from docrag.config import Config

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def open_db(cfg: Config) -> sqlite3.Connection:
    """Open or create the SQLite database, load sqlite-vec, and enable FKs."""
    cfg.home.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(cfg.db_path)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_schema(conn: sqlite3.Connection, *, embedding_dim: int) -> None:
    """Apply the schema. Idempotent."""
    sql = _SCHEMA_PATH.read_text()
    conn.executescript(sql)
    conn.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks "
        f"USING vec0(embedding float[{embedding_dim}])"
    )
    conn.commit()


@contextmanager
def transaction(conn: sqlite3.Connection):
    """Atomic transaction context manager."""
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
```

- [ ] **Step 6: Run tests to verify they pass**

```bash
uv run pytest tests/test_db.py -v
```

Expected: 3 passed.

- [ ] **Step 7: Commit**

```bash
git add src/docrag/schema.sql src/docrag/db.py tests/conftest.py tests/test_db.py
git commit -m "feat(db): SQLite schema, sqlite-vec setup, FTS5 triggers"
```

---

## Task 4: CLI skeleton with `rag init`

**Files:**
- Create: `src/docrag/cli.py`
- Create: `tests/test_cli.py`

- [ ] **Step 1: Write the failing test**

File: `tests/test_cli.py`

```python
from typer.testing import CliRunner

from docrag.cli import app

runner = CliRunner()


def test_init_creates_db(docrag_home):
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0
    assert (docrag_home / "store.db").exists()
    assert "Initialized" in result.stdout


def test_init_idempotent(docrag_home):
    runner.invoke(app, ["init"])
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_cli.py -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement CLI**

File: `src/docrag/cli.py`

```python
"""docrag CLI entry point."""

from __future__ import annotations

import typer

from docrag.config import Config
from docrag.db import init_schema, open_db

app = typer.Typer(help="Local RAG over personal documents.")


@app.command()
def init() -> None:
    """Initialize the document store at $DOCRAG_HOME (default ~/.docrag)."""
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)
    typer.echo(f"Initialized {cfg.db_path}")


if __name__ == "__main__":
    app()
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/test_cli.py -v
```

Expected: 2 passed.

- [ ] **Step 5: Verify the console script works**

```bash
DOCRAG_HOME=/tmp/docrag-smoke ANTHROPIC_API_KEY=test uv run rag init
```

Expected: prints `Initialized /tmp/docrag-smoke/store.db`.

- [ ] **Step 6: Commit**

```bash
git add src/docrag/cli.py tests/test_cli.py
git commit -m "feat(cli): typer skeleton with rag init"
```

---

## Task 5: Parser base types

**Files:**
- Create: `src/docrag/parsers/__init__.py`
- Create: `src/docrag/parsers/base.py`

- [ ] **Step 1: Create parser package**

```bash
mkdir -p src/docrag/parsers
touch src/docrag/parsers/__init__.py
```

- [ ] **Step 2: Implement `base.py`**

File: `src/docrag/parsers/base.py`

```python
"""Common types shared by all parsers."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ParsedSection:
    text: str
    page: int | None = None
    heading_path: str | None = None


@dataclass
class ParsedDocument:
    title: str | None
    sections: list[ParsedSection] = field(default_factory=list)
```

- [ ] **Step 3: Commit**

```bash
git add src/docrag/parsers/__init__.py src/docrag/parsers/base.py
git commit -m "feat(parsers): ParsedDocument and ParsedSection dataclasses"
```

---

## Task 6: Plain-text parser

**Files:**
- Create: `src/docrag/parsers/text.py`
- Create: `tests/fixtures/sample.txt`
- Create: `tests/test_parsers.py`

- [ ] **Step 1: Create fixture**

File: `tests/fixtures/sample.txt`

```
Hello, world.

This is a test document.

It has three paragraphs.
```

- [ ] **Step 2: Write the failing test**

File: `tests/test_parsers.py`

```python
from pathlib import Path

from docrag.parsers.text import parse_text

FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_text_returns_single_section():
    doc = parse_text(FIXTURES / "sample.txt")
    assert doc.title is None
    assert len(doc.sections) == 1
    assert "Hello, world." in doc.sections[0].text
    assert "three paragraphs" in doc.sections[0].text
    assert doc.sections[0].page is None
    assert doc.sections[0].heading_path is None
```

- [ ] **Step 3: Run test to verify it fails**

```bash
uv run pytest tests/test_parsers.py -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 4: Implement text parser**

File: `src/docrag/parsers/text.py`

```python
"""Plain-text parser: whole document as one section."""

from __future__ import annotations

from pathlib import Path

from docrag.parsers.base import ParsedDocument, ParsedSection


def parse_text(path: Path) -> ParsedDocument:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return ParsedDocument(title=None, sections=[ParsedSection(text=text)])
```

- [ ] **Step 5: Run test to verify it passes**

```bash
uv run pytest tests/test_parsers.py::test_parse_text_returns_single_section -v
```

Expected: 1 passed.

- [ ] **Step 6: Commit**

```bash
git add src/docrag/parsers/text.py tests/fixtures/sample.txt tests/test_parsers.py
git commit -m "feat(parsers): plain-text parser"
```

---

## Task 7: Markdown parser

**Files:**
- Create: `src/docrag/parsers/markdown.py`
- Create: `tests/fixtures/sample.md`
- Modify: `tests/test_parsers.py`

- [ ] **Step 1: Create fixture**

File: `tests/fixtures/sample.md`

```markdown
# Setup Guide

Welcome to the setup guide.

## Install

Run the installer.

### macOS

Use Homebrew: `brew install foo`.

### Linux

Use apt: `apt install foo`.

## Configure

Edit the config file.
```

- [ ] **Step 2: Add failing test**

Append to `tests/test_parsers.py`:

```python
from docrag.parsers.markdown import parse_markdown


def test_parse_markdown_extracts_title():
    doc = parse_markdown(FIXTURES / "sample.md")
    assert doc.title == "Setup Guide"


def test_parse_markdown_creates_sections_per_h2():
    doc = parse_markdown(FIXTURES / "sample.md")
    headings = [s.heading_path for s in doc.sections if s.heading_path]
    assert "Install" in headings
    assert "Configure" in headings


def test_parse_markdown_tracks_nested_heading_path():
    doc = parse_markdown(FIXTURES / "sample.md")
    paths = [s.heading_path for s in doc.sections]
    assert "Install > macOS" in paths
    assert "Install > Linux" in paths


def test_parse_markdown_section_content_is_under_its_heading():
    doc = parse_markdown(FIXTURES / "sample.md")
    macos = next(s for s in doc.sections if s.heading_path == "Install > macOS")
    assert "Homebrew" in macos.text
    assert "apt" not in macos.text
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
uv run pytest tests/test_parsers.py -v
```

Expected: 4 fails with `ModuleNotFoundError` for `docrag.parsers.markdown`.

- [ ] **Step 4: Implement markdown parser**

File: `src/docrag/parsers/markdown.py`

```python
"""Markdown parser using markdown-it-py AST walk.

Sections are rooted at the lowest-level header that has content directly
beneath it (or any leaf header). Heading path is tracked as
"H1 > H2 > H3" for context.
"""

from __future__ import annotations

from pathlib import Path

from markdown_it import MarkdownIt

from docrag.parsers.base import ParsedDocument, ParsedSection


def parse_markdown(path: Path) -> ParsedDocument:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    md = MarkdownIt("commonmark")
    tokens = md.parse(text)

    title: str | None = None
    sections: list[ParsedSection] = []

    heading_stack: list[tuple[int, str]] = []  # (level, name)
    current_buf: list[str] = []
    current_path: str | None = None

    def flush() -> None:
        if current_buf:
            joined = "\n\n".join(current_buf).strip()
            if joined:
                sections.append(
                    ParsedSection(text=joined, heading_path=current_path)
                )
        current_buf.clear()

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.type == "heading_open":
            level = int(tok.tag[1])  # 'h2' -> 2
            inline = tokens[i + 1]
            heading_text = inline.content.strip()
            flush()
            # pop heading_stack to current level - 1
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading_text))
            if level == 1 and title is None:
                title = heading_text
                current_path = None
            else:
                # Build path from H2 onward
                current_path = " > ".join(
                    n for lv, n in heading_stack if lv >= 2
                )
            i += 3  # heading_open, inline, heading_close
            continue
        if tok.type == "paragraph_open":
            inline = tokens[i + 1]
            current_buf.append(inline.content)
            i += 3
            continue
        if tok.type == "fence":
            current_buf.append(f"```\n{tok.content.rstrip()}\n```")
            i += 1
            continue
        if tok.type in {"bullet_list_open", "ordered_list_open"}:
            # naive: dump children content as paragraphs until matching close
            depth = 1
            i += 1
            list_buf: list[str] = []
            while i < len(tokens) and depth > 0:
                t = tokens[i]
                if t.type in {"bullet_list_open", "ordered_list_open"}:
                    depth += 1
                elif t.type in {"bullet_list_close", "ordered_list_close"}:
                    depth -= 1
                elif t.type == "inline":
                    list_buf.append(f"- {t.content}")
                i += 1
            current_buf.append("\n".join(list_buf))
            continue
        i += 1

    flush()
    return ParsedDocument(title=title, sections=sections)
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
uv run pytest tests/test_parsers.py -v
```

Expected: all parser tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/docrag/parsers/markdown.py tests/fixtures/sample.md tests/test_parsers.py
git commit -m "feat(parsers): markdown parser with heading path tracking"
```

---

## Task 8: HTML parser via trafilatura

**Files:**
- Create: `src/docrag/parsers/html.py`
- Create: `tests/fixtures/sample.html`
- Modify: `tests/test_parsers.py`

- [ ] **Step 1: Create fixture**

File: `tests/fixtures/sample.html`

```html
<!DOCTYPE html>
<html>
<head><title>Test Article</title></head>
<body>
<header><nav>Skip me</nav></header>
<article>
  <h1>Why RAG Works</h1>
  <p>Retrieval helps language models cite sources.</p>
  <h2>Hybrid Search</h2>
  <p>Combining vectors with keywords improves recall.</p>
</article>
<footer>Skip me too</footer>
</body>
</html>
```

- [ ] **Step 2: Add failing test**

Append to `tests/test_parsers.py`:

```python
from docrag.parsers.html import parse_html


def test_parse_html_extracts_main_content():
    doc = parse_html(FIXTURES / "sample.html")
    full = "\n".join(s.text for s in doc.sections)
    assert "Retrieval helps" in full
    assert "Hybrid Search" in full or any(
        s.heading_path and "Hybrid Search" in s.heading_path for s in doc.sections
    )


def test_parse_html_strips_boilerplate():
    doc = parse_html(FIXTURES / "sample.html")
    full = "\n".join(s.text for s in doc.sections)
    assert "Skip me" not in full
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
uv run pytest tests/test_parsers.py -v
```

Expected: 2 new fails with `ModuleNotFoundError`.

- [ ] **Step 4: Implement HTML parser**

File: `src/docrag/parsers/html.py`

```python
"""HTML parser: trafilatura extracts main content as markdown,
then we delegate to the markdown parser."""

from __future__ import annotations

import tempfile
from pathlib import Path

import trafilatura

from docrag.parsers.base import ParsedDocument
from docrag.parsers.markdown import parse_markdown


def parse_html(path: Path) -> ParsedDocument:
    html = Path(path).read_text(encoding="utf-8", errors="replace")
    md_text = trafilatura.extract(html, output_format="markdown") or ""
    return _parse_md_string(md_text)


def parse_html_string(html: str) -> ParsedDocument:
    """Parse an in-memory HTML string (used by `rag add-url`)."""
    md_text = trafilatura.extract(html, output_format="markdown") or ""
    return _parse_md_string(md_text)


def _parse_md_string(md_text: str) -> ParsedDocument:
    with tempfile.NamedTemporaryFile(
        suffix=".md", mode="w", delete=False, encoding="utf-8"
    ) as f:
        f.write(md_text)
        tmp = Path(f.name)
    try:
        return parse_markdown(tmp)
    finally:
        tmp.unlink(missing_ok=True)
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
uv run pytest tests/test_parsers.py -v
```

Expected: all parser tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/docrag/parsers/html.py tests/fixtures/sample.html tests/test_parsers.py
git commit -m "feat(parsers): HTML parser via trafilatura → markdown"
```

---

## Task 9: PDF parser via pymupdf

**Files:**
- Create: `src/docrag/parsers/pdf.py`
- Create: `tests/fixtures/sample.pdf` (generated)
- Create: `tests/fixtures/_build_pdf.py` (helper)
- Modify: `tests/test_parsers.py`

- [ ] **Step 1: Build the test PDF**

File: `tests/fixtures/_build_pdf.py`

```python
"""One-off helper to (re)build sample.pdf. Run when the fixture changes."""

from pathlib import Path

import pymupdf  # type: ignore

OUT = Path(__file__).parent / "sample.pdf"


def main() -> None:
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Page one talks about apples.\n", fontsize=12)
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Page two talks about bananas.\n", fontsize=12)
    doc.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
```

```bash
uv run python tests/fixtures/_build_pdf.py
```

Expected: `Wrote .../sample.pdf`. Verify with `ls tests/fixtures/sample.pdf`.

- [ ] **Step 2: Add failing test**

Append to `tests/test_parsers.py`:

```python
from docrag.parsers.pdf import parse_pdf


def test_parse_pdf_returns_one_section_per_page():
    doc = parse_pdf(FIXTURES / "sample.pdf")
    assert len(doc.sections) == 2
    assert doc.sections[0].page == 1
    assert doc.sections[1].page == 2


def test_parse_pdf_extracts_page_content():
    doc = parse_pdf(FIXTURES / "sample.pdf")
    assert "apples" in doc.sections[0].text
    assert "bananas" in doc.sections[1].text
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
uv run pytest tests/test_parsers.py -v
```

Expected: 2 new fails with `ModuleNotFoundError`.

- [ ] **Step 4: Implement PDF parser**

File: `src/docrag/parsers/pdf.py`

```python
"""PDF parser: one ParsedSection per page."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from docrag.parsers.base import ParsedDocument, ParsedSection


def parse_pdf(path: Path) -> ParsedDocument:
    doc = pymupdf.open(path)
    title = doc.metadata.get("title") or None
    sections: list[ParsedSection] = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            sections.append(ParsedSection(text=text, page=i))
    doc.close()
    return ParsedDocument(title=title, sections=sections)
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
uv run pytest tests/test_parsers.py -v
```

Expected: all parser tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/docrag/parsers/pdf.py tests/fixtures/sample.pdf tests/fixtures/_build_pdf.py tests/test_parsers.py
git commit -m "feat(parsers): PDF parser, one section per page"
```

---

## Task 10: Parser dispatch

**Files:**
- Modify: `src/docrag/parsers/__init__.py`
- Modify: `tests/test_parsers.py`

- [ ] **Step 1: Add failing test**

Append to `tests/test_parsers.py`:

```python
from docrag.parsers import parse


def test_dispatch_by_extension_txt():
    doc = parse(FIXTURES / "sample.txt")
    assert "Hello, world." in doc.sections[0].text


def test_dispatch_by_extension_md():
    doc = parse(FIXTURES / "sample.md")
    assert doc.title == "Setup Guide"


def test_dispatch_by_extension_html():
    doc = parse(FIXTURES / "sample.html")
    assert any("Retrieval" in s.text for s in doc.sections)


def test_dispatch_by_extension_pdf():
    doc = parse(FIXTURES / "sample.pdf")
    assert doc.sections[0].page == 1


def test_dispatch_unknown_raises(tmp_path):
    p = tmp_path / "x.unknown"
    p.write_text("nope")
    with pytest.raises(ValueError, match="Unsupported"):
        parse(p)
```

Add `import pytest` at the top of `tests/test_parsers.py` if not already there.

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_parsers.py -v
```

Expected: 5 fails for missing `parse`.

- [ ] **Step 3: Implement dispatch**

File: `src/docrag/parsers/__init__.py`

```python
"""Dispatch a path to the right parser by extension."""

from __future__ import annotations

from pathlib import Path

from docrag.parsers.base import ParsedDocument, ParsedSection
from docrag.parsers.html import parse_html
from docrag.parsers.markdown import parse_markdown
from docrag.parsers.pdf import parse_pdf
from docrag.parsers.text import parse_text

_PARSERS = {
    ".pdf": parse_pdf,
    ".md": parse_markdown,
    ".markdown": parse_markdown,
    ".html": parse_html,
    ".htm": parse_html,
    ".txt": parse_text,
    ".text": parse_text,
}


def source_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".pdf"}:
        return "pdf"
    if suffix in {".md", ".markdown"}:
        return "md"
    if suffix in {".html", ".htm"}:
        return "html"
    if suffix in {".txt", ".text"}:
        return "txt"
    raise ValueError(f"Unsupported file extension: {suffix}")


def parse(path: Path) -> ParsedDocument:
    suffix = Path(path).suffix.lower()
    fn = _PARSERS.get(suffix)
    if fn is None:
        raise ValueError(f"Unsupported file extension: {suffix}")
    return fn(Path(path))


__all__ = ["parse", "source_type", "ParsedDocument", "ParsedSection"]
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/test_parsers.py -v
```

Expected: all parser tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/docrag/parsers/__init__.py tests/test_parsers.py
git commit -m "feat(parsers): dispatch by file extension"
```

---

## Task 11: Token counter

**Files:**
- Create: `src/docrag/chunking/__init__.py`
- Create: `src/docrag/chunking/tokenize.py`
- Create: `tests/test_chunking.py`

- [ ] **Step 1: Create chunking package**

```bash
mkdir -p src/docrag/chunking
touch src/docrag/chunking/__init__.py
```

- [ ] **Step 2: Write the failing test**

File: `tests/test_chunking.py`

```python
from docrag.chunking.tokenize import count_tokens


def test_count_tokens_empty_string():
    assert count_tokens("") == 0


def test_count_tokens_short_string():
    assert 1 <= count_tokens("hello world") <= 5


def test_count_tokens_monotonic():
    assert count_tokens("a b c d e f g h") > count_tokens("a b c")
```

- [ ] **Step 3: Run test to verify it fails**

```bash
uv run pytest tests/test_chunking.py -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 4: Implement token counter**

File: `src/docrag/chunking/tokenize.py`

```python
"""Token counting via tiktoken cl100k_base.

Not the embedding model's true tokenizer, but a fine proxy for chunk sizing.
"""

from __future__ import annotations

import functools

import tiktoken


@functools.lru_cache(maxsize=1)
def _enc():
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_enc().encode(text))
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
uv run pytest tests/test_chunking.py -v
```

Expected: 3 passed.

- [ ] **Step 6: Commit**

```bash
git add src/docrag/chunking/__init__.py src/docrag/chunking/tokenize.py tests/test_chunking.py
git commit -m "feat(chunking): tiktoken-based token counter"
```

---

## Task 12: Section splitter

**Files:**
- Create: `src/docrag/chunking/split.py`
- Modify: `tests/test_chunking.py`

- [ ] **Step 1: Add failing test**

Append to `tests/test_chunking.py`:

```python
from docrag.chunking.split import split_section
from docrag.parsers.base import ParsedSection


def test_split_short_section_returns_self():
    s = ParsedSection(text="One short paragraph.")
    out = list(split_section(s, target_tokens=512, max_tokens=1024))
    assert len(out) == 1
    assert out[0].text == "One short paragraph."


def test_split_long_section_breaks_at_paragraph():
    paragraphs = ["Paragraph " + str(i) + ". " * 80 for i in range(10)]
    s = ParsedSection(text="\n\n".join(paragraphs))
    out = list(split_section(s, target_tokens=200, max_tokens=400))
    assert len(out) > 1
    # Each piece carries the same metadata
    for piece in out:
        assert piece.page is None
        assert piece.heading_path is None


def test_split_preserves_heading_path_and_page():
    s = ParsedSection(text="x" * 5000, page=3, heading_path="A > B")
    out = list(split_section(s, target_tokens=200, max_tokens=400))
    for piece in out:
        assert piece.page == 3
        assert piece.heading_path == "A > B"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_chunking.py -v
```

Expected: 3 new fails with `ImportError`.

- [ ] **Step 3: Implement splitter**

File: `src/docrag/chunking/split.py`

```python
"""Split a ParsedSection into smaller pieces, paragraph-aware.

Pieces returned here may be smaller than `target_tokens` — the merge step
(merge.py) decides whether to combine adjacent small pieces.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

from docrag.chunking.tokenize import count_tokens
from docrag.parsers.base import ParsedSection


def split_section(
    section: ParsedSection,
    *,
    target_tokens: int = 512,
    max_tokens: int = 1024,
) -> Iterator[ParsedSection]:
    if count_tokens(section.text) <= max_tokens:
        yield section
        return

    paragraphs = [p for p in section.text.split("\n\n") if p.strip()]
    buf: list[str] = []
    buf_tokens = 0

    def flush() -> ParsedSection | None:
        if not buf:
            return None
        return replace(section, text="\n\n".join(buf))

    for para in paragraphs:
        para_tokens = count_tokens(para)
        if para_tokens > max_tokens:
            # Hard-split oversized paragraph by sentences (naive).
            yield from _hard_split(section, para, max_tokens)
            continue
        if buf_tokens + para_tokens > target_tokens and buf:
            piece = flush()
            if piece is not None:
                yield piece
            buf = [para]
            buf_tokens = para_tokens
        else:
            buf.append(para)
            buf_tokens += para_tokens

    piece = flush()
    if piece is not None:
        yield piece


def _hard_split(
    section: ParsedSection, para: str, max_tokens: int
) -> Iterator[ParsedSection]:
    sentences = para.replace("\n", " ").split(". ")
    buf: list[str] = []
    buf_tokens = 0
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if not sent.endswith("."):
            sent += "."
        st = count_tokens(sent)
        if buf_tokens + st > max_tokens and buf:
            yield replace(section, text=" ".join(buf))
            buf = [sent]
            buf_tokens = st
        else:
            buf.append(sent)
            buf_tokens += st
    if buf:
        yield replace(section, text=" ".join(buf))
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/test_chunking.py -v
```

Expected: all chunking tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/docrag/chunking/split.py tests/test_chunking.py
git commit -m "feat(chunking): paragraph-aware section splitter"
```

---

## Task 13: ⭐ LEARNING-MODE — chunk merge policy

**Files:**
- Create: `src/docrag/chunking/merge.py`
- Modify: `tests/test_chunking.py` (you'll write these tests in Task 14)

This is one of the four learning-mode contribution points. The merge policy
shapes retrieval quality in subtle ways — there is no canonical "right"
answer, and your taste matters.

- [ ] **Step 1: Read this background first**

The splitter from Task 12 may produce pieces *smaller* than the target
token count when a heading section is short, or when paragraph boundaries
fall in the wrong places. Two extreme policies for what to do:

- **Always merge.** Combine adjacent small pieces aggressively up to the
  target token count. Pros: bigger context, fewer chunks, cheaper retrieval.
  Cons: a single chunk may straddle two unrelated headings, hurting precision.
- **Preserve boundaries.** Only merge pieces that share the same `page` and
  `heading_path`. Pros: each chunk is one coherent thought. Cons: many tiny
  chunks for documents with lots of small sections.

Most personal-doc systems do something in between. Your call.

- [ ] **Step 2: Create the file with the function signature and docstring**

File: `src/docrag/chunking/merge.py`

```python
"""Merge undersized adjacent chunks up to a target token count.

⭐ LEARNING-MODE CONTRIBUTION POINT ⭐

The function below has the signature and docstring laid out. The body is
yours to write. See the design spec section 13 for context, and the
"Background" notes in the implementation plan for the policy trade-offs.

Reasonable starting heuristics to consider:
  - Always merge when adjacent pieces share heading_path AND page.
  - Optionally merge across heading_path if combined size is well under target.
  - Never merge across `page` boundaries (PDFs).
  - Stop merging at hard-cap `max_tokens`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import replace

from docrag.chunking.tokenize import count_tokens
from docrag.parsers.base import ParsedSection


def merge_small_chunks(
    pieces: Iterable[ParsedSection],
    *,
    target_tokens: int = 512,
    max_tokens: int = 1024,
) -> Iterator[ParsedSection]:
    """Combine adjacent small ``ParsedSection``s into chunks closer to
    ``target_tokens``. Never exceeds ``max_tokens``. Preserves metadata
    on the *first* piece of any merged group (or whatever policy you pick —
    document the choice in the docstring of your implementation).
    """
    # TODO(you): implement merge policy.
    #   - 5 to 15 lines is a reasonable target.
    #   - Make sure your tests in Task 14 actually express your policy.
    raise NotImplementedError("Implement chunk merge policy.")
```

- [ ] **Step 3: Write your implementation**

Replace the `raise NotImplementedError(...)` with your merge policy. Keep
it small and readable.

- [ ] **Step 4: Do not run tests yet — go write them in Task 14**

Move on to Task 14 to write tests that express your policy. After both this
file and the tests are in place, you'll run them together and commit.

---

## Task 14: ⭐ LEARNING-MODE — merge tests

**Files:**
- Modify: `tests/test_chunking.py`

This is the second learning-mode contribution point. Writing the tests
forces you to make your merge policy explicit. Aim for 3-5 tests covering
the boundary cases.

- [ ] **Step 1: Add tests for your merge policy**

Append to `tests/test_chunking.py`:

```python
from docrag.chunking.merge import merge_small_chunks
from docrag.parsers.base import ParsedSection


# ⭐ LEARNING-MODE CONTRIBUTION POINT ⭐
#
# Write tests that express the merge policy you wrote in Task 13.
# Suggested cases to cover:
#
# 1. Two adjacent small pieces with same heading_path get merged.
# 2. Two adjacent pieces with different pages do NOT get merged.
# 3. Pieces large enough on their own pass through unchanged.
# 4. Result never exceeds max_tokens.
#
# Below is one sample test to get you started — replace and add more.

def test_merge_combines_two_small_same_heading():
    a = ParsedSection(text="Short A.", heading_path="Setup")
    b = ParsedSection(text="Short B.", heading_path="Setup")
    out = list(merge_small_chunks([a, b], target_tokens=512, max_tokens=1024))
    assert len(out) == 1
    assert "Short A." in out[0].text
    assert "Short B." in out[0].text


# TODO(you): more tests.
```

- [ ] **Step 2: Run tests; iterate on Task 13 implementation until green**

```bash
uv run pytest tests/test_chunking.py -v
```

Expected: all chunking tests pass. If they don't, edit `merge.py` (Task 13)
or your tests until the policy and the tests agree.

- [ ] **Step 3: Commit Tasks 13 and 14 together**

```bash
git add src/docrag/chunking/merge.py tests/test_chunking.py
git commit -m "feat(chunking): user-written merge policy + tests

Implements chunk-merge heuristic plus tests that pin down the policy."
```

---

## Task 15: Ollama embedding client

**Files:**
- Create: `src/docrag/embeddings/__init__.py`
- Create: `src/docrag/embeddings/ollama.py`
- Create: `tests/test_embeddings.py`

This task requires Ollama to be running with `nomic-embed-text` pulled.
Skip if not — the test is a Tier-2 integration test.

- [ ] **Step 1: Verify Ollama is set up**

```bash
ollama list | grep nomic-embed-text || ollama pull nomic-embed-text
curl -s http://localhost:11434/api/tags > /dev/null && echo "ollama ok"
```

Expected: `ollama ok`. If `ollama` daemon isn't running, start it
(`ollama serve` or via the menubar app).

- [ ] **Step 2: Create embeddings package**

```bash
mkdir -p src/docrag/embeddings
touch src/docrag/embeddings/__init__.py
```

- [ ] **Step 3: Write the failing test**

File: `tests/test_embeddings.py`

```python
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
```

Register the marker. Modify `pyproject.toml` `[tool.pytest.ini_options]` markers list:

```toml
markers = [
    "smoke: end-to-end test requiring Anthropic API key",
    "integration: requires Ollama running",
]
```

- [ ] **Step 4: Run tests to verify they fail**

```bash
uv run pytest tests/test_embeddings.py -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 5: Implement the embedding client**

File: `src/docrag/embeddings/ollama.py`

```python
"""Batched embeddings via the official Ollama Python SDK."""

from __future__ import annotations

from collections.abc import Sequence

import ollama

from docrag.config import Config

_BATCH = 32


def embed_texts(texts: Sequence[str], cfg: Config) -> list[list[float]]:
    """Return one embedding vector per input text. Order preserved."""
    if not texts:
        return []
    client = ollama.Client(host=cfg.ollama_host)
    out: list[list[float]] = []
    for i in range(0, len(texts), _BATCH):
        batch = list(texts[i : i + _BATCH])
        resp = client.embed(model=cfg.embedding_model, input=batch)
        out.extend(resp["embeddings"])
    return out


def embed_query(text: str, cfg: Config) -> list[float]:
    return embed_texts([text], cfg)[0]
```

- [ ] **Step 6: Run tests to verify they pass**

```bash
uv run pytest tests/test_embeddings.py -v
```

Expected: 2 passed.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml src/docrag/embeddings/__init__.py src/docrag/embeddings/ollama.py tests/test_embeddings.py
git commit -m "feat(embeddings): batched Ollama embedding client"
```

---

## Task 16: Ingestion orchestrator

**Files:**
- Create: `src/docrag/ingest.py`
- Create: `tests/test_ingest.py`

- [ ] **Step 1: Write the failing test**

File: `tests/test_ingest.py`

```python
import pytest

from docrag.config import Config
from docrag.db import init_schema, open_db
from docrag.ingest import ingest_file


FIXTURES = __file__.replace("test_ingest.py", "fixtures")


@pytest.mark.integration
def test_ingest_text_file_creates_document_and_chunks(docrag_home):
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)

    result = ingest_file(f"{FIXTURES}/sample.txt", conn, cfg)

    assert result.chunks_inserted >= 1
    docs = list(conn.execute("SELECT source, source_type FROM documents"))
    assert len(docs) == 1
    assert docs[0]["source_type"] == "txt"
    chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    fts_count = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
    vec_count = conn.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0]
    assert chunk_count == fts_count == vec_count


@pytest.mark.integration
def test_ingest_unchanged_file_is_skipped(docrag_home):
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)

    r1 = ingest_file(f"{FIXTURES}/sample.txt", conn, cfg)
    r2 = ingest_file(f"{FIXTURES}/sample.txt", conn, cfg)

    assert r1.chunks_inserted >= 1
    assert r2.skipped is True


@pytest.mark.integration
def test_ingest_pdf_preserves_page_numbers(docrag_home):
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)

    ingest_file(f"{FIXTURES}/sample.pdf", conn, cfg)
    pages = sorted(
        row[0] for row in conn.execute("SELECT page FROM chunks WHERE page IS NOT NULL")
    )
    assert pages[0] == 1
    assert pages[-1] == 2
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_ingest.py -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement ingestion**

File: `src/docrag/ingest.py`

```python
"""Orchestrates parse → chunk → embed → store for a single file or URL."""

from __future__ import annotations

import datetime as dt
import hashlib
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path

from docrag.chunking.merge import merge_small_chunks
from docrag.chunking.split import split_section
from docrag.chunking.tokenize import count_tokens
from docrag.config import Config
from docrag.db import transaction
from docrag.embeddings.ollama import embed_texts
from docrag.parsers import parse, source_type
from docrag.parsers.base import ParsedSection


@dataclass
class IngestResult:
    source: str
    chunks_inserted: int = 0
    skipped: bool = False


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _serialize_vec(v: list[float]) -> bytes:
    return struct.pack(f"{len(v)}f", *v)


def ingest_file(
    path: str | Path,
    conn: sqlite3.Connection,
    cfg: Config,
) -> IngestResult:
    path = Path(path).resolve()
    abs_str = str(path)
    mtime = path.stat().st_mtime

    # Cheap pre-check by mtime
    row = conn.execute(
        "SELECT mtime, content_hash FROM documents WHERE source = ?", (abs_str,)
    ).fetchone()
    if row and row["mtime"] == mtime:
        return IngestResult(source=abs_str, skipped=True)

    digest = _hash_file(path)
    if row and row["content_hash"] == digest:
        # Update mtime, but skip re-embedding
        conn.execute(
            "UPDATE documents SET mtime = ? WHERE source = ?", (mtime, abs_str)
        )
        conn.commit()
        return IngestResult(source=abs_str, skipped=True)

    parsed = parse(path)
    pieces: list[ParsedSection] = []
    for section in parsed.sections:
        pieces.extend(
            split_section(
                section,
                target_tokens=512,
                max_tokens=1024,
            )
        )
    pieces = list(
        merge_small_chunks(pieces, target_tokens=512, max_tokens=1024)
    )

    if not pieces:
        return IngestResult(source=abs_str, chunks_inserted=0)

    texts = [p.text for p in pieces]
    embeddings = embed_texts(texts, cfg)
    if len(embeddings) != len(pieces):
        raise RuntimeError(
            f"Embedding count mismatch: {len(embeddings)} vs {len(pieces)}"
        )

    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    src_type = source_type(path)

    with transaction(conn):
        if row:
            doc_id = conn.execute(
                "SELECT id FROM documents WHERE source = ?", (abs_str,)
            ).fetchone()[0]
            # Cascade delete chunks (also cleans FTS via trigger)
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
            conn.execute(
                "DELETE FROM vec_chunks WHERE rowid IN (SELECT id FROM chunks WHERE document_id = ?)",
                (doc_id,),
            )
            conn.execute(
                "UPDATE documents SET content_hash = ?, mtime = ?, title = ?, ingested_at = ? WHERE id = ?",
                (digest, mtime, parsed.title, now, doc_id),
            )
        else:
            cur = conn.execute(
                "INSERT INTO documents(source, source_type, content_hash, mtime, title, ingested_at) "
                "VALUES (?,?,?,?,?,?)",
                (abs_str, src_type, digest, mtime, parsed.title, now),
            )
            doc_id = cur.lastrowid

        inserted = 0
        for ordinal, (piece, vec) in enumerate(zip(pieces, embeddings, strict=True)):
            cur = conn.execute(
                "INSERT INTO chunks(document_id, ordinal, text, page, heading_path, token_count) "
                "VALUES (?,?,?,?,?,?)",
                (
                    doc_id,
                    ordinal,
                    piece.text,
                    piece.page,
                    piece.heading_path,
                    count_tokens(piece.text),
                ),
            )
            chunk_id = cur.lastrowid
            conn.execute(
                "INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
                (chunk_id, _serialize_vec(vec)),
            )
            inserted += 1

    return IngestResult(source=abs_str, chunks_inserted=inserted)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/test_ingest.py -v
```

Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/docrag/ingest.py tests/test_ingest.py
git commit -m "feat(ingest): orchestrate parse→chunk→embed→store with hash skip"
```

---

## Task 17: `rag add` CLI command

**Files:**
- Modify: `src/docrag/cli.py`
- Modify: `tests/test_cli.py`

- [ ] **Step 1: Add failing test**

Append to `tests/test_cli.py`:

```python
from pathlib import Path
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.integration
def test_add_text_file(docrag_home):
    runner.invoke(app, ["init"])
    result = runner.invoke(app, ["add", str(FIXTURES / "sample.txt")])
    assert result.exit_code == 0
    assert "sample.txt" in result.stdout


@pytest.mark.integration
def test_add_glob(docrag_home):
    runner.invoke(app, ["init"])
    result = runner.invoke(app, ["add", str(FIXTURES / "sample.md"), str(FIXTURES / "sample.txt")])
    assert result.exit_code == 0
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_cli.py -v
```

Expected: 2 fails — `add` command does not exist.

- [ ] **Step 3: Add `add` command to CLI**

Append to `src/docrag/cli.py`:

```python
from pathlib import Path

from docrag.ingest import ingest_file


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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/test_cli.py -v
```

Expected: all CLI tests pass.

- [ ] **Step 5: Smoke-test from the shell**

```bash
DOCRAG_HOME=/tmp/docrag-smoke ANTHROPIC_API_KEY=test uv run rag init
DOCRAG_HOME=/tmp/docrag-smoke ANTHROPIC_API_KEY=test uv run rag add tests/fixtures/sample.md
```

Expected: prints `added .../sample.md (N chunks)`.

- [ ] **Step 6: Commit**

```bash
git add src/docrag/cli.py tests/test_cli.py
git commit -m "feat(cli): rag add for file ingestion"
```

---

## Task 18: Vector retrieval

**Files:**
- Create: `src/docrag/retrieval/__init__.py`
- Create: `src/docrag/retrieval/vector.py`
- Create: `tests/test_retrieval.py`

- [ ] **Step 1: Create retrieval package**

```bash
mkdir -p src/docrag/retrieval
touch src/docrag/retrieval/__init__.py
```

- [ ] **Step 2: Write the failing test**

File: `tests/test_retrieval.py`

```python
from pathlib import Path
import pytest

from docrag.config import Config
from docrag.db import init_schema, open_db
from docrag.ingest import ingest_file
from docrag.retrieval.vector import vector_search

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def seeded_conn(docrag_home):
    cfg = Config.load()
    conn = open_db(cfg)
    init_schema(conn, embedding_dim=cfg.embedding_dim)
    ingest_file(FIXTURES / "sample.md", conn, cfg)
    ingest_file(FIXTURES / "sample.pdf", conn, cfg)
    return conn, cfg


@pytest.mark.integration
def test_vector_search_returns_chunk_ids(seeded_conn):
    conn, cfg = seeded_conn
    hits = vector_search("apples", conn, cfg, top_k=5)
    assert len(hits) > 0
    assert all("chunk_id" in h and "score" in h and "text" in h for h in hits)


@pytest.mark.integration
def test_vector_search_apples_ranks_pdf_page1_high(seeded_conn):
    conn, cfg = seeded_conn
    hits = vector_search("apples", conn, cfg, top_k=3)
    top_text = hits[0]["text"]
    assert "apples" in top_text.lower()
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
uv run pytest tests/test_retrieval.py -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 4: Implement vector retrieval**

File: `src/docrag/retrieval/vector.py`

```python
"""Vector similarity search via sqlite-vec."""

from __future__ import annotations

import sqlite3
import struct

from docrag.config import Config
from docrag.embeddings.ollama import embed_query


def _serialize_vec(v: list[float]) -> bytes:
    return struct.pack(f"{len(v)}f", *v)


def vector_search(
    question: str,
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    top_k: int = 20,
) -> list[dict]:
    qvec = embed_query(question, cfg)
    rows = conn.execute(
        """
        SELECT
            v.rowid AS chunk_id,
            v.distance AS distance,
            c.text AS text,
            c.page AS page,
            c.heading_path AS heading_path,
            d.source AS source,
            d.title AS title
        FROM vec_chunks v
        JOIN chunks c ON c.id = v.rowid
        JOIN documents d ON d.id = c.document_id
        WHERE v.embedding MATCH ?
        ORDER BY v.distance
        LIMIT ?
        """,
        (_serialize_vec(qvec), top_k),
    ).fetchall()
    return [
        {
            "chunk_id": r["chunk_id"],
            "score": -float(r["distance"]),  # higher = better
            "text": r["text"],
            "page": r["page"],
            "heading_path": r["heading_path"],
            "source": r["source"],
            "title": r["title"],
        }
        for r in rows
    ]
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
uv run pytest tests/test_retrieval.py -v
```

Expected: 2 passed.

- [ ] **Step 6: Commit**

```bash
git add src/docrag/retrieval/__init__.py src/docrag/retrieval/vector.py tests/test_retrieval.py
git commit -m "feat(retrieval): sqlite-vec cosine vector search"
```

---

## Task 19: FTS5 retrieval

**Files:**
- Create: `src/docrag/retrieval/fts.py`
- Modify: `tests/test_retrieval.py`

- [ ] **Step 1: Add failing test**

Append to `tests/test_retrieval.py`:

```python
from docrag.retrieval.fts import fts_search


@pytest.mark.integration
def test_fts_search_finds_keyword_match(seeded_conn):
    conn, _ = seeded_conn
    hits = fts_search("Homebrew", conn, top_k=5)
    assert any("Homebrew" in h["text"] for h in hits)


@pytest.mark.integration
def test_fts_search_returns_score(seeded_conn):
    conn, _ = seeded_conn
    hits = fts_search("apples", conn, top_k=5)
    assert all("chunk_id" in h and "score" in h for h in hits)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_retrieval.py -v
```

Expected: 2 fails for missing module.

- [ ] **Step 3: Implement FTS retrieval**

File: `src/docrag/retrieval/fts.py`

```python
"""BM25 keyword search via FTS5."""

from __future__ import annotations

import re
import sqlite3


def _safe_query(question: str) -> str:
    """Strip FTS5 punctuation that would change query semantics."""
    cleaned = re.sub(r"[^\w\s]", " ", question)
    tokens = [t for t in cleaned.split() if t]
    return " OR ".join(tokens) if tokens else ""


def fts_search(
    question: str,
    conn: sqlite3.Connection,
    *,
    top_k: int = 20,
) -> list[dict]:
    query = _safe_query(question)
    if not query:
        return []
    rows = conn.execute(
        """
        SELECT
            f.rowid AS chunk_id,
            bm25(chunks_fts) AS bm25_score,
            c.text AS text,
            c.page AS page,
            c.heading_path AS heading_path,
            d.source AS source,
            d.title AS title
        FROM chunks_fts f
        JOIN chunks c ON c.id = f.rowid
        JOIN documents d ON d.id = c.document_id
        WHERE chunks_fts MATCH ?
        ORDER BY bm25(chunks_fts)
        LIMIT ?
        """,
        (query, top_k),
    ).fetchall()
    return [
        {
            "chunk_id": r["chunk_id"],
            "score": -float(r["bm25_score"]),  # FTS5 bm25 is "lower=better"; flip
            "text": r["text"],
            "page": r["page"],
            "heading_path": r["heading_path"],
            "source": r["source"],
            "title": r["title"],
        }
        for r in rows
    ]
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/test_retrieval.py -v
```

Expected: all retrieval tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/docrag/retrieval/fts.py tests/test_retrieval.py
git commit -m "feat(retrieval): FTS5 BM25 keyword search"
```

---

## Task 20: ⭐ LEARNING-MODE — Reciprocal Rank Fusion

**Files:**
- Create: `src/docrag/retrieval/fuse.py`
- Create: `tests/test_fuse.py`

This is the third learning-mode contribution point. RRF is a small,
elegant algorithm — about 5-10 lines once you internalise the formula.

- [ ] **Step 1: Read the formula**

Reciprocal Rank Fusion combines multiple ranked lists into one:

```
score(c) = sum over lists L of  1 / (k + rank_L(c))
```

Where `rank_L(c)` is c's 1-based position in list L (lower = better).
`k=60` is the constant from the Cormack et al. paper. Items not present
in a list contribute 0.

Worked example. Two ranked lists of chunk IDs:

```
list A: [3, 1, 4]
list B: [1, 2, 3]
k = 60
```

Expected scores:
- Chunk 1: 1/(60+2) + 1/(60+1) = 1/62 + 1/61 ≈ 0.0325
- Chunk 3: 1/(60+1) + 1/(60+3) = 1/61 + 1/63 ≈ 0.0322
- Chunk 4: 1/(60+3)            = 1/63 ≈ 0.0159
- Chunk 2: 1/(60+2)            = 1/62 ≈ 0.0161

So the fused order should be `[1, 3, 2, 4]`.

- [ ] **Step 2: Write the test first**

File: `tests/test_fuse.py`

```python
"""⭐ LEARNING-MODE CONTRIBUTION POINT — RRF tests.

The first test below is provided to verify your implementation against the
worked example. Add at least 2 more of your own that exercise edge cases:
empty lists, single-list pass-through, large `k`, ties.
"""

from docrag.retrieval.fuse import reciprocal_rank_fusion


def test_rrf_worked_example():
    # list A: [3, 1, 4], list B: [1, 2, 3]
    a = [{"chunk_id": 3}, {"chunk_id": 1}, {"chunk_id": 4}]
    b = [{"chunk_id": 1}, {"chunk_id": 2}, {"chunk_id": 3}]
    fused = reciprocal_rank_fusion([a, b], k=60)
    ids = [h["chunk_id"] for h in fused]
    assert ids[:2] == [1, 3]
    assert set(ids) == {1, 2, 3, 4}


def test_rrf_single_list_passthrough():
    a = [{"chunk_id": 7}, {"chunk_id": 5}, {"chunk_id": 9}]
    fused = reciprocal_rank_fusion([a], k=60)
    assert [h["chunk_id"] for h in fused] == [7, 5, 9]


# TODO(you): more tests — empty lists, ties, very large k.
```

- [ ] **Step 3: Run test to verify it fails**

```bash
uv run pytest tests/test_fuse.py -v
```

Expected: 2 fails for missing module.

- [ ] **Step 4: Write the implementation**

File: `src/docrag/retrieval/fuse.py`

```python
"""⭐ LEARNING-MODE CONTRIBUTION POINT — Reciprocal Rank Fusion.

Implement RRF here. About 5-10 lines is all you need.

Inputs: a list of ranked lists. Each ranked list is `list[dict]` where
each dict has at least a ``chunk_id`` key. The order of the list IS the
ranking (index 0 = best).

Output: a single ranked list of dicts, sorted by fused score, descending.
Each output dict carries through the metadata from the *first* list it
appears in (so consumers can read text, source, etc.) plus a new
`fused_score` field.
"""

from __future__ import annotations

from collections.abc import Sequence


def reciprocal_rank_fusion(
    ranked_lists: Sequence[list[dict]],
    *,
    k: int = 60,
) -> list[dict]:
    # TODO(you): implement RRF here.
    raise NotImplementedError
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
uv run pytest tests/test_fuse.py -v
```

Expected: 2 passed (plus any extra tests you wrote).

- [ ] **Step 6: Commit**

```bash
git add src/docrag/retrieval/fuse.py tests/test_fuse.py
git commit -m "feat(retrieval): user-written Reciprocal Rank Fusion"
```

---

## Task 21: Hybrid search wrapper + `rag search` CLI

**Files:**
- Modify: `src/docrag/retrieval/__init__.py`
- Modify: `src/docrag/cli.py`
- Modify: `tests/test_retrieval.py`

- [ ] **Step 1: Add failing test**

Append to `tests/test_retrieval.py`:

```python
from docrag.retrieval import hybrid_search


@pytest.mark.integration
def test_hybrid_search_returns_top_k(seeded_conn):
    conn, cfg = seeded_conn
    hits = hybrid_search("apples", conn, cfg, top_k=5)
    assert 1 <= len(hits) <= 5
    # Result must include text content for the LLM
    assert all("text" in h and "source" in h for h in hits)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_retrieval.py -v
```

Expected: 1 fail — `hybrid_search` not exported.

- [ ] **Step 3: Wire hybrid search**

File: `src/docrag/retrieval/__init__.py`

```python
"""Hybrid search: vector + FTS, fused via RRF."""

from __future__ import annotations

import sqlite3

from docrag.config import Config
from docrag.retrieval.fts import fts_search
from docrag.retrieval.fuse import reciprocal_rank_fusion
from docrag.retrieval.vector import vector_search


def hybrid_search(
    question: str,
    conn: sqlite3.Connection,
    cfg: Config,
    *,
    top_k: int = 20,
) -> list[dict]:
    vec_hits = vector_search(question, conn, cfg, top_k=top_k)
    fts_hits = fts_search(question, conn, top_k=top_k)
    fused = reciprocal_rank_fusion([vec_hits, fts_hits], k=60)
    return fused[:top_k]


__all__ = ["hybrid_search"]
```

- [ ] **Step 4: Add `rag search` command**

Append to `src/docrag/cli.py`:

```python
from docrag.retrieval import hybrid_search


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
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
uv run pytest tests/test_retrieval.py -v
```

Expected: all retrieval tests pass.

- [ ] **Step 6: Smoke-test from the shell**

```bash
DOCRAG_HOME=/tmp/docrag-smoke ANTHROPIC_API_KEY=test uv run rag add tests/fixtures/sample.md tests/fixtures/sample.pdf
DOCRAG_HOME=/tmp/docrag-smoke ANTHROPIC_API_KEY=test uv run rag search "apples"
```

Expected: at least one result containing "apples".

- [ ] **Step 7: Commit**

```bash
git add src/docrag/retrieval/__init__.py src/docrag/cli.py tests/test_retrieval.py
git commit -m "feat(retrieval): hybrid_search + rag search debug command"
```

---

## Task 22: ⭐ LEARNING-MODE — system prompt

**Files:**
- Create: `src/docrag/generation/__init__.py`
- Create: `src/docrag/generation/prompts.py`

This is the fourth learning-mode contribution point. The prompt determines
how Claude treats your documents — style of answer, citation behaviour,
how it handles "I don't know" cases.

- [ ] **Step 1: Create generation package**

```bash
mkdir -p src/docrag/generation
touch src/docrag/generation/__init__.py
```

- [ ] **Step 2: Write a starter prompt — then iterate**

File: `src/docrag/generation/prompts.py`

```python
"""⭐ LEARNING-MODE CONTRIBUTION POINT — system prompt + context format.

The defaults below are workable but generic. Iterate on them as you actually
use the system. Things worth experimenting with:

- Tone (formal vs. terse vs. conversational)
- Citation behaviour (require [N], or weave naturally into prose)
- How to handle missing information ("say so plainly" vs. "give your best guess")
- Length expectations (one paragraph default vs. exhaustive)
- How to treat conflicting excerpts
"""

from __future__ import annotations


SYSTEM_PROMPT = """You are a careful research assistant for the user's
personal document corpus. Answer using only the supplied excerpts. Cite
each claim with the bracketed marker that introduced its source, e.g. [1].
If the excerpts do not contain the answer, say so plainly rather than
guessing. Be concise — one tight paragraph by default; expand only when
the question demands it."""


def format_context(hits: list[dict]) -> str:
    """Render retrieved hits into the prompt-friendly context block."""
    lines: list[str] = []
    for i, h in enumerate(hits, start=1):
        meta_parts = [f"source: {h['source']}"]
        if h.get("page"):
            meta_parts.append(f"page: {h['page']}")
        if h.get("heading_path"):
            meta_parts.append(f"section: {h['heading_path']}")
        meta = ", ".join(meta_parts)
        lines.append(f"[{i}] {meta}\n{h['text'].strip()}\n")
    return "\n".join(lines)


def build_user_message(question: str, hits: list[dict]) -> str:
    return (
        "You have been given the following retrieved excerpts from the "
        "user's personal document corpus.\n\n"
        f"{format_context(hits)}\n"
        f"User question: {question}"
    )
```

- [ ] **Step 3: Commit**

```bash
git add src/docrag/generation/__init__.py src/docrag/generation/prompts.py
git commit -m "feat(generation): user-written system prompt + context format"
```

(Note: there are no tests here — the prompt's quality is evaluated by trying
it on real questions in Task 25's smoke test. Iterate on this file as you
use the system.)

---

## Task 23: Citation post-processor

**Files:**
- Create: `src/docrag/generation/citations.py`
- Create: `tests/test_generation.py`

- [ ] **Step 1: Write the failing test**

File: `tests/test_generation.py`

```python
from docrag.generation.citations import resolve_citations


def test_resolve_citations_finds_markers():
    answer = "The setup uses Homebrew [1] and config files [2]."
    hits = [
        {"chunk_id": 11, "source": "/x.md", "page": None, "text": "Use Homebrew."},
        {"chunk_id": 22, "source": "/y.md", "page": 3, "text": "Edit config."},
        {"chunk_id": 33, "source": "/z.md", "page": None, "text": "Unrelated."},
    ]
    cites = resolve_citations(answer, hits)
    assert len(cites) == 2
    assert cites[0]["marker"] == 1
    assert cites[0]["source"] == "/x.md"
    assert cites[1]["marker"] == 2
    assert cites[1]["page"] == 3


def test_resolve_citations_handles_missing_markers():
    answer = "No citation in this answer."
    hits = [{"chunk_id": 1, "source": "/x.md", "page": None, "text": "x"}]
    assert resolve_citations(answer, hits) == []


def test_resolve_citations_dedupes_repeated_marker():
    answer = "First [1]. Then [1] again."
    hits = [{"chunk_id": 1, "source": "/x.md", "page": None, "text": "x"}]
    cites = resolve_citations(answer, hits)
    assert len(cites) == 1
    assert cites[0]["marker"] == 1


def test_resolve_citations_ignores_out_of_range():
    answer = "Bad ref [9]."
    hits = [{"chunk_id": 1, "source": "/x.md", "page": None, "text": "x"}]
    assert resolve_citations(answer, hits) == []
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_generation.py -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement citations**

File: `src/docrag/generation/citations.py`

```python
"""Resolve [N] markers in an LLM response back to source metadata."""

from __future__ import annotations

import re

_MARKER_RE = re.compile(r"\[(\d+)\]")


def resolve_citations(answer: str, hits: list[dict]) -> list[dict]:
    seen: set[int] = set()
    out: list[dict] = []
    for match in _MARKER_RE.finditer(answer):
        n = int(match.group(1))
        if n in seen:
            continue
        if not (1 <= n <= len(hits)):
            continue
        seen.add(n)
        h = hits[n - 1]
        snippet = h["text"][:240].replace("\n", " ")
        out.append(
            {
                "marker": n,
                "chunk_id": h.get("chunk_id"),
                "source": h["source"],
                "page": h.get("page"),
                "heading_path": h.get("heading_path"),
                "snippet": snippet,
            }
        )
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/test_generation.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/docrag/generation/citations.py tests/test_generation.py
git commit -m "feat(generation): resolve [N] citation markers to source metadata"
```

---

## Task 24: Anthropic generation client

**Files:**
- Create: `src/docrag/generation/client.py`
- Modify: `tests/test_generation.py`

- [ ] **Step 1: Add a smoke test (gated)**

Append to `tests/test_generation.py`:

```python
import os
import pytest

from docrag.config import Config
from docrag.generation.client import generate_answer


@pytest.mark.smoke
def test_generate_answer_streams_text(docrag_home, monkeypatch):
    api_key = os.environ.get("REAL_ANTHROPIC_API_KEY")
    if not api_key:
        pytest.skip("REAL_ANTHROPIC_API_KEY not set")
    monkeypatch.setenv("ANTHROPIC_API_KEY", api_key)
    cfg = Config.load()

    hits = [
        {
            "chunk_id": 1,
            "source": "/test.md",
            "page": None,
            "heading_path": None,
            "text": "The capital of France is Paris.",
        }
    ]
    chunks: list[str] = []
    for token in generate_answer("What is the capital of France?", hits, cfg):
        chunks.append(token)
    full = "".join(chunks)
    assert "Paris" in full
```

- [ ] **Step 2: Implement the client**

File: `src/docrag/generation/client.py`

```python
"""Streaming Anthropic client for question answering."""

from __future__ import annotations

from collections.abc import Iterator

import anthropic

from docrag.config import Config
from docrag.generation.prompts import SYSTEM_PROMPT, build_user_message


def generate_answer(
    question: str,
    hits: list[dict],
    cfg: Config,
    *,
    max_tokens: int = 1024,
) -> Iterator[str]:
    """Yield response text tokens as they arrive."""
    client = anthropic.Anthropic(api_key=cfg.anthropic_api_key)
    user_msg = build_user_message(question, hits)
    with client.messages.stream(
        model=cfg.generation_model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    ) as stream:
        for text in stream.text_stream:
            yield text
```

- [ ] **Step 3: Run the smoke test (optional)**

```bash
REAL_ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY uv run pytest -m smoke tests/test_generation.py -v
```

Expected: pass if API key is valid, skip otherwise.

- [ ] **Step 4: Commit**

```bash
git add src/docrag/generation/client.py tests/test_generation.py
git commit -m "feat(generation): streaming Anthropic client"
```

---

## Task 25: `rag ask` CLI command — end-to-end

**Files:**
- Modify: `src/docrag/cli.py`
- Modify: `tests/test_cli.py`

- [ ] **Step 1: Add `ask` command**

Append to `src/docrag/cli.py`:

```python
from docrag.generation.citations import resolve_citations
from docrag.generation.client import generate_answer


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
```

- [ ] **Step 2: Add a CLI integration test (no LLM)**

Append to `tests/test_cli.py`:

```python
@pytest.mark.integration
def test_ask_with_no_documents(docrag_home):
    runner.invoke(app, ["init"])
    result = runner.invoke(app, ["ask", "anything"])
    assert result.exit_code != 0
    assert "rag add" in result.stdout
```

- [ ] **Step 3: Run tests**

```bash
uv run pytest tests/test_cli.py -v
```

Expected: all CLI tests pass.

- [ ] **Step 4: End-to-end smoke test from the shell (real API key required)**

```bash
DOCRAG_HOME=/tmp/docrag-smoke uv run rag init
DOCRAG_HOME=/tmp/docrag-smoke uv run rag add tests/fixtures/sample.md tests/fixtures/sample.pdf
DOCRAG_HOME=/tmp/docrag-smoke uv run rag ask "what does page two of the PDF say?"
```

Expected: a streaming answer that mentions "bananas", followed by a `Sources:` section.

- [ ] **Step 5: Commit**

```bash
git add src/docrag/cli.py tests/test_cli.py
git commit -m "feat(cli): rag ask — full RAG pipeline end-to-end"
```

---

## Task 26: `rag list` and `rag remove` commands

**Files:**
- Modify: `src/docrag/cli.py`
- Modify: `tests/test_cli.py`

- [ ] **Step 1: Add failing tests**

Append to `tests/test_cli.py`:

```python
@pytest.mark.integration
def test_list_shows_added_documents(docrag_home):
    runner.invoke(app, ["init"])
    runner.invoke(app, ["add", str(FIXTURES / "sample.txt")])
    result = runner.invoke(app, ["list"])
    assert result.exit_code == 0
    assert "sample.txt" in result.stdout


@pytest.mark.integration
def test_remove_purges_document(docrag_home):
    runner.invoke(app, ["init"])
    runner.invoke(app, ["add", str(FIXTURES / "sample.txt")])
    result = runner.invoke(app, ["remove", str(FIXTURES / "sample.txt")])
    assert result.exit_code == 0
    listed = runner.invoke(app, ["list"])
    assert "sample.txt" not in listed.stdout
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_cli.py -v
```

Expected: 2 fails — commands not defined.

- [ ] **Step 3: Implement commands**

Append to `src/docrag/cli.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
uv run pytest tests/test_cli.py -v
```

Expected: all CLI tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/docrag/cli.py tests/test_cli.py
git commit -m "feat(cli): rag list and rag remove"
```

---

## Task 27: Final MVP verification

**Files:**
- (no new files; this is a checkpoint)

- [ ] **Step 1: Run the full test suite**

```bash
uv run pytest -v
```

Expected: all tests pass (Tier 1 + Tier 2 integration tests). Smoke tests
remain skipped unless `REAL_ANTHROPIC_API_KEY` is set.

- [ ] **Step 2: End-to-end manual verification**

```bash
rm -rf /tmp/docrag-smoke
DOCRAG_HOME=/tmp/docrag-smoke uv run rag init
DOCRAG_HOME=/tmp/docrag-smoke uv run rag add tests/fixtures/*.md tests/fixtures/*.pdf tests/fixtures/*.txt
DOCRAG_HOME=/tmp/docrag-smoke uv run rag list
DOCRAG_HOME=/tmp/docrag-smoke uv run rag search "Homebrew"
DOCRAG_HOME=/tmp/docrag-smoke uv run rag ask "how do I install on macOS?"
```

Expected:
- `init` creates the DB.
- `add` ingests all three fixtures.
- `list` shows three documents.
- `search` returns at least one result with "Homebrew".
- `ask` streams a coherent answer with a `Sources:` section.

- [ ] **Step 3: Run a real-corpus smoke test**

Pick 3-5 real personal documents (a markdown note, a PDF, a saved web
article). Add and ask a question whose answer is in the corpus. Verify
the citations point to the right files.

- [ ] **Step 4: Update README with a real example**

Add to `README.md` a short worked example that someone copying-and-pasting
can actually follow.

- [ ] **Step 5: Commit**

```bash
git add README.md
git commit -m "docs: README usage example for MVP"
```

- [ ] **Step 6: Tag the MVP**

```bash
git tag v0.1.0-mvp
```

---

## Self-Review

### Spec coverage
Walk through `docs/superpowers/specs/2026-04-27-docrag-design.md` section by
section and confirm each is covered:

- §3 Constraints — Tasks 1, 3, 15, 24 (uv, schema, ollama, anthropic).
- §4 Architecture — implicit across Tasks 16, 21, 25.
- §4.3 CLI commands — `init` (Task 4), `add` (Task 17), `search` (Task 21), `ask` (Task 25), `list` + `remove` (Task 26). Out of MVP: `add-url` (phase 9), `watch` (phase 8), `reindex` (rare; deferred), `serve` (phase 7).
- §5 Schema — Task 3.
- §6.1 Parsers — Tasks 5-10.
- §6.2 Chunking — Tasks 11, 12, 13 (⭐), 14 (⭐).
- §6.3 Embeddings — Task 15 (Ollama). Reranker is phase 6, deferred.
- §6.4 Ingestion orchestrator — Task 16.
- §6.5 Watcher — phase 8, deferred.
- §6.6 Retrieval — Tasks 18, 19, 20 (⭐), 21.
- §6.7 Generation — Tasks 22 (⭐), 23, 24, 25.
- §6.8 API — phase 7, deferred.
- §6.9 CLI — covered.
- §10 Testing — Tier 1 unit (parsers, chunking, fuse, citations), Tier 2 integration (db, embeddings, ingest, retrieval, cli), Tier 3 smoke (Task 24). All covered.
- §13 Learning-mode contributions — Tasks 13, 14, 20, 22 marked ⭐.

### Placeholder scan
- No `TBD` / `TODO: implement later` outside of the four ⭐ user-handoff
  markers, which are intentional.
- All steps with code show the actual code.
- All commands show expected output where applicable.

### Type / signature consistency
- `ParsedSection`, `ParsedDocument` defined in Task 5, used in Tasks
  6-10, 12, 13, 16. Consistent.
- `Config` defined in Task 2, used in Tasks 3, 4, 15, 16, 18, 19, 24, 25, 26. Consistent.
- `embed_texts(texts, cfg)` defined in Task 15, used in Task 16. Consistent.
- `embed_query(text, cfg)` defined in Task 15, used in Task 18. Consistent.
- `vector_search` and `fts_search` return shape consistent (`chunk_id`,
  `score`, `text`, `page`, `heading_path`, `source`, `title`).
- `reciprocal_rank_fusion(ranked_lists, k=60)` signature in Task 20 used
  in Task 21.
- `hybrid_search` signature in Task 21 used in Tasks 21, 25.
- `generate_answer(question, hits, cfg)` in Task 24 used in Task 25.
- `resolve_citations(answer, hits)` in Task 23 used in Task 25.
- CLI commands `init`, `add`, `search`, `ask`, `list`, `remove` defined and consistently named.

---

## Out of MVP scope (follow-up plan)

These are the spec phases not covered by this plan; they will be a
separate plan after the MVP is working:

- **Phase 6:** Cross-encoder reranker (`embeddings/reranker.py`), bolt onto `hybrid_search` with `--no-rerank` flag.
- **Phase 7:** Web UI — FastAPI app, SSE streaming, `static/index.html`.
- **Phase 8:** Folder watcher — `watcher.py`, `rag watch` command, debounce + hash gate.
- **Phase 9:** URL ingestion — `rag add-url` via trafilatura.
- **Phase 10:** README polish, end-to-end smoke test on a real corpus.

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

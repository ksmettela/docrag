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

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

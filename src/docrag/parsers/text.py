"""Plain-text parser: whole document as one section."""

from __future__ import annotations

from pathlib import Path

from docrag.parsers.base import ParsedDocument, ParsedSection


def parse_text(path: Path) -> ParsedDocument:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return ParsedDocument(title=None, sections=[ParsedSection(text=text)])

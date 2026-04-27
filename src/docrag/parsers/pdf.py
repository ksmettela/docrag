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

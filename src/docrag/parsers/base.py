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

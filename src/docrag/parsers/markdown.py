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

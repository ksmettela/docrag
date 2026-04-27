from pathlib import Path

import pytest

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

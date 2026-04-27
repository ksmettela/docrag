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

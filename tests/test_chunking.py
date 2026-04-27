from docrag.chunking.tokenize import count_tokens


def test_count_tokens_empty_string():
    assert count_tokens("") == 0


def test_count_tokens_short_string():
    assert 1 <= count_tokens("hello world") <= 5


def test_count_tokens_monotonic():
    assert count_tokens("a b c d e f g h") > count_tokens("a b c")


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

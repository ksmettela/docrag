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


from docrag.chunking.merge import merge_small_chunks


# LEARNING-MODE CONTRIBUTION POINT
#
# Write tests that express the merge policy you wrote in merge.py.
# Suggested cases to cover:
#
# 1. Two adjacent small pieces with same heading_path get merged.
# 2. Two adjacent pieces with different pages do NOT get merged.
# 3. Pieces large enough on their own pass through unchanged.
# 4. Result never exceeds max_tokens.
#
# Below is one sample test to get you started — replace and add more.

def test_merge_combines_two_small_same_heading():
    a = ParsedSection(text="Short A.", heading_path="Setup")
    b = ParsedSection(text="Short B.", heading_path="Setup")
    out = list(merge_small_chunks([a, b], target_tokens=512, max_tokens=1024))
    assert len(out) == 1
    assert "Short A." in out[0].text
    assert "Short B." in out[0].text


def test_merge_does_not_cross_page_boundaries():
    a = ParsedSection(text="Page one short.", page=1, heading_path=None)
    b = ParsedSection(text="Page two short.", page=2, heading_path=None)
    out = list(merge_small_chunks([a, b], target_tokens=512, max_tokens=1024))
    assert len(out) == 2
    assert out[0].page == 1
    assert out[1].page == 2


def test_merge_does_not_cross_page_even_with_same_heading():
    a = ParsedSection(text="Same heading p1.", page=1, heading_path="Intro")
    b = ParsedSection(text="Same heading p2.", page=2, heading_path="Intro")
    out = list(merge_small_chunks([a, b], target_tokens=512, max_tokens=1024))
    assert len(out) == 2


def test_merge_passes_large_section_through_unchanged():
    big = ParsedSection(text="word " * 600, heading_path="Big")
    out = list(merge_small_chunks([big], target_tokens=512, max_tokens=1024))
    assert len(out) == 1
    assert out[0].text == big.text


def test_merge_never_exceeds_max_tokens():
    # 10 pieces of ~200 tokens each = ~2000 tokens total, well above max=1024.
    # Greedy merging must therefore split into multiple output chunks, and no
    # individual chunk may exceed max_tokens.
    pieces = [
        ParsedSection(text=("token " * 200), heading_path="Same") for _ in range(10)
    ]
    out = list(merge_small_chunks(pieces, target_tokens=512, max_tokens=1024))
    assert len(out) >= 2
    for piece in out:
        assert count_tokens(piece.text) <= 1024


def test_merge_crosses_heading_when_combined_is_under_half_target():
    # 10-token pieces, target=512 → half-target = 256. Combined ≈ 20. Allowed.
    a = ParsedSection(text="alpha beta gamma delta epsilon.", heading_path="A")
    b = ParsedSection(text="zeta eta theta iota kappa.", heading_path="B")
    out = list(merge_small_chunks([a, b], target_tokens=512, max_tokens=1024))
    assert len(out) == 1
    assert "alpha" in out[0].text
    assert "zeta" in out[0].text
    # Anchored to the first piece's heading_path.
    assert out[0].heading_path == "A"


def test_merge_does_not_cross_heading_when_combined_meets_half_target():
    # target=10 → half-target = 5. Each piece is ~3 tokens. Combined ≈ 6 ≥ 5.
    # With different heading_paths, the half-target gate trips → don't merge.
    a = ParsedSection(text="aaa bbb ccc", heading_path="A")
    b = ParsedSection(text="ddd eee fff", heading_path="B")
    out = list(merge_small_chunks([a, b], target_tokens=10, max_tokens=20))
    assert len(out) == 2
    assert out[0].heading_path == "A"
    assert out[1].heading_path == "B"


def test_merge_anchors_metadata_to_first_piece():
    a = ParsedSection(text="first.", page=1, heading_path="One")
    b = ParsedSection(text="second.", page=1, heading_path="Two")
    out = list(merge_small_chunks([a, b], target_tokens=512, max_tokens=1024))
    assert len(out) == 1
    assert out[0].page == 1
    assert out[0].heading_path == "One"

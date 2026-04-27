from docrag.chunking.tokenize import count_tokens


def test_count_tokens_empty_string():
    assert count_tokens("") == 0


def test_count_tokens_short_string():
    assert 1 <= count_tokens("hello world") <= 5


def test_count_tokens_monotonic():
    assert count_tokens("a b c d e f g h") > count_tokens("a b c")

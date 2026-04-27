"""LEARNING-MODE CONTRIBUTION POINT — RRF tests.

The first test below is provided to verify your implementation against the
worked example from the plan. Add at least 2 more of your own that exercise
edge cases: empty lists, single-list pass-through, large k, ties.
"""

from docrag.retrieval.fuse import reciprocal_rank_fusion


def test_rrf_worked_example():
    # list A: [3, 1, 4], list B: [1, 2, 3]
    a = [{"chunk_id": 3}, {"chunk_id": 1}, {"chunk_id": 4}]
    b = [{"chunk_id": 1}, {"chunk_id": 2}, {"chunk_id": 3}]
    fused = reciprocal_rank_fusion([a, b], k=60)
    ids = [h["chunk_id"] for h in fused]
    assert ids[:2] == [1, 3]
    assert set(ids) == {1, 2, 3, 4}


def test_rrf_single_list_passthrough():
    a = [{"chunk_id": 7}, {"chunk_id": 5}, {"chunk_id": 9}]
    fused = reciprocal_rank_fusion([a], k=60)
    assert [h["chunk_id"] for h in fused] == [7, 5, 9]


def test_rrf_empty_input():
    assert reciprocal_rank_fusion([], k=60) == []


def test_rrf_handles_one_empty_list():
    a = [{"chunk_id": 1}, {"chunk_id": 2}]
    fused = reciprocal_rank_fusion([a, []], k=60)
    assert [h["chunk_id"] for h in fused] == [1, 2]


def test_rrf_carries_metadata_from_first_appearance():
    # Same chunk_id appears in both lists with different metadata.
    # The first list's metadata wins.
    a = [{"chunk_id": 1, "text": "from-a", "source": "/a.md"}]
    b = [{"chunk_id": 1, "text": "from-b", "source": "/b.md"}]
    fused = reciprocal_rank_fusion([a, b], k=60)
    assert len(fused) == 1
    assert fused[0]["text"] == "from-a"
    assert fused[0]["source"] == "/a.md"


def test_rrf_attaches_fused_score():
    a = [{"chunk_id": 9}]
    fused = reciprocal_rank_fusion([a], k=60)
    assert "fused_score" in fused[0]
    # rank=1, k=60 → 1/61
    assert abs(fused[0]["fused_score"] - 1.0 / 61) < 1e-9


def test_rrf_ranks_doubly_present_above_singletons():
    # chunk 5 appears in both lists; chunk 1 only in the first.
    # Even though chunk 1 is rank 1 in list A, chunk 5 should win
    # because it accumulates score across both lists.
    a = [{"chunk_id": 1}, {"chunk_id": 5}]
    b = [{"chunk_id": 5}, {"chunk_id": 9}]
    fused = reciprocal_rank_fusion([a, b], k=60)
    # chunk 5: 1/62 + 1/61 ≈ 0.0325
    # chunk 1: 1/61            ≈ 0.0164
    # chunk 9: 1/62            ≈ 0.0161
    assert [h["chunk_id"] for h in fused] == [5, 1, 9]

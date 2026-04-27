"""LEARNING-MODE CONTRIBUTION POINT — Reciprocal Rank Fusion.

Implement RRF here. About 5-10 lines is all you need.

Inputs: a list of ranked lists. Each ranked list is `list[dict]` where
each dict has at least a ``chunk_id`` key. The order of the list IS the
ranking (index 0 = best).

Output: a single ranked list of dicts, sorted by fused score, descending.
Each output dict carries through the metadata from the *first* list it
appears in (so consumers can read text, source, etc.) plus a new
`fused_score` field.

Formula:
    score(c) = sum over lists L of  1 / (k + rank_L(c))
where rank_L(c) is c's 1-based position in list L. Items not present in a
list contribute 0.
"""

from __future__ import annotations

from collections.abc import Sequence


def reciprocal_rank_fusion(
    ranked_lists: Sequence[list[dict]],
    *,
    k: int = 60,
) -> list[dict]:
    scores: dict = {}
    metadata: dict = {}

    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            chunk_id = item["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            if chunk_id not in metadata:
                metadata[chunk_id] = item

    return [
        {**metadata[cid], "fused_score": score}
        for cid, score in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    ]

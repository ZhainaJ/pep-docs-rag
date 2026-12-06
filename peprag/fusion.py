"""Reciprocal Rank Fusion (Cormack et al., 2009).

BM25 scores (0..∞) and cosine similarities (−1..1) are on different scales, so they cannot
simply be added. RRF uses only the *rank* in each list:  score(d) = Σ_lists 1 / (k + rank(d)).
"""
from __future__ import annotations


def reciprocal_rank_fusion(ranked_lists: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in ranked_lists:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))

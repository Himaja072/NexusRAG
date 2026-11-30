"""Reciprocal Rank Fusion for combining lexical and dense rankings."""

from __future__ import annotations


def reciprocal_rank_fusion(
    rankings: dict[str, list[tuple[str, float]]],
    *,
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse ``{retriever: [(doc_id, score), ...]}`` into one ranking.

    RRF is rank-based, so it needs no score calibration between BM25 and cosine
    similarity - which is exactly why it is the safe default for hybrid search.
    """
    weights = weights or {}
    fused: dict[str, float] = {}
    for source, ranked in rankings.items():
        weight = weights.get(source, 1.0)
        for rank, (doc_id, _score) in enumerate(ranked, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + weight / (k + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


def min_max_normalise(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi - lo < 1e-9:
        return {key: 1.0 for key in scores}
    return {key: (value - lo) / (hi - lo) for key, value in scores.items()}

"""Retrieval and answer-quality metrics.

Retrieval relevance is span-based: a retrieved chunk counts as relevant when it
contains the gold passage, when it *is* the gold chunk, or when it covers at
least 60 percent of the gold passage's terms. That keeps the judgement stable
across chunk sizes, which is what makes the ablation table comparable.
"""

from __future__ import annotations

import math
import re

from nexusrag.models import Answer, RetrievedChunk
from nexusrag.utils.text import content_terms


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def is_relevant(chunk_text: str, gold_span: str | None, gold_chunk_id: str | None, chunk_id: str) -> bool:
    if not gold_span:
        return False
    if gold_chunk_id and chunk_id == gold_chunk_id:
        return True
    haystack = _collapse(chunk_text)
    needle = _collapse(gold_span)
    if needle and needle in haystack:
        return True
    gold_terms = content_terms(gold_span)
    if not gold_terms:
        return False
    return len(gold_terms & content_terms(chunk_text)) / len(gold_terms) >= 0.6


def recall_at_k(ranked: list[RetrievedChunk], gold_span, gold_chunk_id, k: int) -> float:
    for result in ranked[:k]:
        if is_relevant(result.chunk.text, gold_span, gold_chunk_id, result.chunk.chunk_id):
            return 1.0
    return 0.0


def reciprocal_rank(ranked: list[RetrievedChunk], gold_span, gold_chunk_id, k: int = 10) -> float:
    for index, result in enumerate(ranked[:k], start=1):
        if is_relevant(result.chunk.text, gold_span, gold_chunk_id, result.chunk.chunk_id):
            return 1.0 / index
    return 0.0


def ndcg_at_k(ranked: list[RetrievedChunk], gold_span, gold_chunk_id, k: int = 10) -> float:
    for index, result in enumerate(ranked[:k], start=1):
        if is_relevant(result.chunk.text, gold_span, gold_chunk_id, result.chunk.chunk_id):
            return 1.0 / math.log2(index + 1)
    return 0.0


def answer_keyword_score(answer: str, keywords: list[str]) -> float:
    if not keywords:
        return 0.0
    lowered = answer.lower()
    hits = sum(1 for keyword in keywords if keyword.lower() in lowered)
    return hits / len(keywords)


def answer_relevance(answer: Answer, keywords: list[str], question: str) -> float:
    """Keyword recall blended with how much of the question the answer addresses."""
    keyword_score = answer_keyword_score(answer.answer, keywords)
    q_terms = content_terms(question)
    if not q_terms:
        return keyword_score
    coverage = len(q_terms & content_terms(answer.answer)) / len(q_terms)
    return round(0.7 * keyword_score + 0.3 * min(coverage * 2, 1.0), 4)


def refusal_correct(answer: Answer, expect_refusal: bool) -> bool:
    refused = bool(answer.guardrails.refused) or answer.answer.strip().startswith(
        "I could not find enough evidence"
    )
    return refused if expect_refusal else not refused


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(int(round((pct / 100) * (len(ordered) - 1))), len(ordered) - 1)
    return round(ordered[index], 2)


def aggregate(rows: list[dict]) -> dict[str, float]:
    def mean(key: str) -> float:
        values = [row[key] for row in rows if row.get(key) is not None]
        return round(sum(values) / len(values), 4) if values else 0.0

    latencies = [row["latency_ms"] for row in rows]
    costs = [row["cost_usd"] for row in rows]
    return {
        "recall_at_5": mean("recall_at_5"),
        "recall_at_10": mean("recall_at_10"),
        "mrr_at_10": mean("mrr_at_10"),
        "ndcg_at_10": mean("ndcg_at_10"),
        "faithfulness": mean("faithfulness"),
        "answer_relevance": mean("answer_relevance"),
        "refusal_accuracy": mean("refusal_correct"),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "cost_per_query_usd": round(sum(costs) / len(costs), 8) if costs else 0.0,
        "queries": len(rows),
    }

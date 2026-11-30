"""Hybrid retrieval: BM25 + dense + RRF + rerank, with role filtering up front."""

from __future__ import annotations

import time

import numpy as np

from nexusrag.config import Settings, get_settings
from nexusrag.models import Chunk, RetrievedChunk, Role
from nexusrag.retrieval.bm25 import BM25Index
from nexusrag.retrieval.embeddings import Embedder, get_embedder
from nexusrag.retrieval.fusion import min_max_normalise, reciprocal_rank_fusion
from nexusrag.retrieval.rerank import get_reranker
from nexusrag.retrieval.vector_store import InMemoryVectorStore


class HybridRetriever:
    """One immutable index snapshot; safe to share across requests."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        *,
        settings: Settings | None = None,
        mode: str = "hybrid",
        reranker=None,
        candidate_k: int | None = None,
    ):
        self.settings = settings or get_settings()
        self.chunks = chunks
        self.embedder = embedder
        self.mode = mode
        self.reranker = reranker
        self.candidate_k = candidate_k or self.settings.candidate_k
        self.by_id = {c.chunk_id: c for c in chunks}
        self.bm25 = BM25Index().fit([c.text for c in chunks])
        vectors = embedder.encode([c.text for c in chunks]) if chunks else np.zeros((0, embedder.dim), np.float32)
        self.store = InMemoryVectorStore(dim=embedder.dim)
        self.store.build(
            [c.chunk_id for c in chunks],
            vectors,
            [[r.value for r in c.allowed_roles] for c in chunks],
        )
        self.role_mask = {
            role: np.array([role in c.allowed_roles for c in chunks], dtype=bool) for role in Role
        }
        self.build_ms = 0.0

    def visible_ids(self, role: Role) -> set[str]:
        mask = self.role_mask[role]
        return {self.chunks[i].chunk_id for i, keep in enumerate(mask) if keep}

    def candidates(
        self, query: str, role: Role, *, mode: str | None = None, candidate_k: int | None = None
    ) -> list[tuple[str, float]]:
        """Fused candidate ids without reranking (used for multi-query fusion)."""
        mode = mode or self.mode
        candidate_k = candidate_k or self.candidate_k
        mask = self.role_mask[role]
        allowed_roles = {role.value}

        bm25_hits: list[tuple[int, float]] = []
        dense_hits: list[tuple[str, float]] = []
        if mode in {"bm25", "hybrid"}:
            bm25_hits = self.bm25.search(query, k=candidate_k, allowed=mask)
        if mode in {"dense", "hybrid"}:
            dense_hits = self.store.search(
                self.embedder.encode_query(query), k=candidate_k, allowed_roles=allowed_roles
            )

        score_maps: dict[str, dict[str, float]] = {}
        if bm25_hits:
            score_maps["bm25"] = {self.chunks[i].chunk_id: score for i, score in bm25_hits}
        if dense_hits:
            score_maps["dense"] = dict(dense_hits)

        if mode == "bm25":
            fused = sorted(score_maps.get("bm25", {}).items(), key=lambda kv: -kv[1])
        elif mode == "dense":
            fused = sorted(score_maps.get("dense", {}).items(), key=lambda kv: -kv[1])
        else:
            fused = reciprocal_rank_fusion(
                {name: sorted(scores.items(), key=lambda kv: -kv[1]) for name, scores in score_maps.items()},
                k=self.settings.rrf_k,
            )
        return [(cid, score) for cid, score in fused if role in self.by_id[cid].allowed_roles]

    def rerank(
        self, query: str, candidate_ids: list[str], *, top_k: int, use_reranker: bool = True
    ) -> list[RetrievedChunk]:
        ranked = [(cid, 0.0) for cid in candidate_ids if cid in self.by_id]
        rerank_scores: dict[str, float] = {}
        if use_reranker and self.reranker is not None and ranked:
            reranked = self.reranker.rerank(query, [(cid, self.by_id[cid].text) for cid, _ in ranked])
            rerank_scores = dict(reranked)
            ranked = reranked
        elif ranked:
            # Fusion and BM25 scores are unbounded; normalise so the confidence
            # gate means the same thing with and without a reranker.
            ranked = sorted(min_max_normalise(dict(ranked)).items(), key=lambda kv: -kv[1])
        results: list[RetrievedChunk] = []
        for rank, (cid, score) in enumerate(ranked[:top_k], start=1):
            results.append(
                RetrievedChunk(
                    chunk=self.by_id[cid],
                    score=float(score),
                    rerank_score=rerank_scores.get(cid),
                    rank=rank,
                )
            )
        return results

    def retrieve(
        self,
        query: str,
        role: Role,
        *,
        top_k: int | None = None,
        mode: str | None = None,
        candidate_k: int | None = None,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        top_k = top_k or self.settings.top_k
        pool = max(top_k + 4, 12)
        candidates = self.candidates(query, role, mode=mode, candidate_k=candidate_k)[:pool]
        results = self.rerank(query, [cid for cid, _ in candidates], top_k=top_k, use_reranker=use_reranker)
        scores = dict(candidates)
        for result in results:
            if result.rerank_score is None:
                result.score = scores.get(result.chunk.chunk_id, result.score)
        return results


def build_index(
    chunks: list[Chunk],
    *,
    settings: Settings | None = None,
    embedding: str | None = None,
    mode: str = "hybrid",
    use_reranker: bool = True,
) -> HybridRetriever:
    settings = settings or get_settings()
    started = time.perf_counter()
    embedder = get_embedder(embedding or settings.embedding_provider, settings.embedding_model)
    if hasattr(embedder, "fit") and getattr(embedder, "components", None) is None:
        embedder.fit([c.text for c in chunks])
    reranker = get_reranker(settings.reranker, settings.reranker_model) if use_reranker else None
    retriever = HybridRetriever(chunks, embedder, settings=settings, mode=mode, reranker=reranker)
    retriever.build_ms = (time.perf_counter() - started) * 1000
    return retriever

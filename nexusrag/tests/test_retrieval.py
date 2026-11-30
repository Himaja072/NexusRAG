import pytest

from nexusrag.ingestion.chunking import chunk_document
from nexusrag.models import Role
from nexusrag.retrieval.bm25 import BM25Index
from nexusrag.retrieval.fusion import reciprocal_rank_fusion
from nexusrag.retrieval.retriever import build_index


@pytest.fixture(scope="module")
def chunks(corpus):
    out = []
    for item in corpus:
        out.extend(chunk_document(item, strategy="recursive", size=400, overlap=50))
    return out


def test_bm25_finds_exact_term(chunks):
    index = BM25Index().fit([chunk.text for chunk in chunks])
    hits = index.search("Project Bluebird", k=5, allowed=None)
    assert hits
    top = chunks[hits[0][0]]
    assert "Bluebird" in top.text


def test_bm25_respects_role_mask(chunks):
    import numpy as np

    index = BM25Index().fit([chunk.text for chunk in chunks])
    mask = np.array([Role.EMPLOYEE in chunk.allowed_roles for chunk in chunks])
    hits = index.search("Project Bluebird", k=5, allowed=mask)
    assert all(Role.EMPLOYEE in chunks[i].allowed_roles for i, _ in hits)


def test_rrf_prefers_items_ranked_by_both_retrievers():
    fused = reciprocal_rank_fusion(
        {"bm25": [("a", 9.0), ("b", 5.0)], "dense": [("b", 0.9), ("c", 0.8)]}, k=60
    )
    assert fused[0][0] == "b"


def test_hybrid_retrieval_returns_relevant_document(chunks, settings):
    retriever = build_index(chunks, settings=settings, embedding="hashing", mode="hybrid", use_reranker=False)
    results = retriever.retrieve("What was Acme's total revenue in 2024?", Role.EMPLOYEE, top_k=5)
    assert results
    assert any(r.chunk.doc_id == "acme-annual-2024" for r in results)
    assert [r.rank for r in results] == list(range(1, len(results) + 1))


def test_retrieval_never_returns_unreadable_chunks(chunks, settings):
    retriever = build_index(chunks, settings=settings, embedding="hashing", mode="hybrid", use_reranker=False)
    for role in Role:
        results = retriever.retrieve("confidential budget salary band board minutes", role, top_k=10)
        assert all(role in r.chunk.allowed_roles for r in results)


def test_bm25_mode_still_filters_by_role(chunks, settings):
    retriever = build_index(chunks, settings=settings, embedding="hashing", mode="bm25", use_reranker=False)
    results = retriever.retrieve("Bluebird budget", Role.EMPLOYEE, top_k=5)
    assert all(r.chunk.doc_id != "finance-close-checklist" for r in results)

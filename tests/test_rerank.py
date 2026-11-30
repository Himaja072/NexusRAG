import pytest

from nexusrag.retrieval.rerank import LexicalReranker, get_reranker


def test_lexical_reranker_prefers_the_on_topic_passage():
    reranker = LexicalReranker()
    candidates = [
        ("noise", "Acme offers medical and dental coverage from the first day of employment."),
        ("target", "Passwords must be at least 16 characters and rotated every 90 days."),
    ]
    ranked = reranker.rerank("How often must passwords be rotated?", candidates)
    assert ranked[0][0] == "target"
    assert all(0.0 <= score <= 1.0 for _, score in ranked)


def test_lexical_reranker_handles_empty_input():
    assert LexicalReranker().rerank("anything", []) == []


def test_lexical_reranker_is_deterministic():
    candidates = [("a", "paid time off policy"), ("b", "password rotation policy")]
    first = LexicalReranker().rerank("paid time off", candidates)
    second = LexicalReranker().rerank("paid time off", candidates)
    assert first == second


def test_reranker_none_disables_reranking():
    assert get_reranker("none") is None


def test_unknown_reranker_provider_is_rejected():
    with pytest.raises(ValueError):
        get_reranker("definitely-not-a-reranker")

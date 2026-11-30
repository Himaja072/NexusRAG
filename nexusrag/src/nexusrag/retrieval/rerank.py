"""Rerankers: cross-encoder (when weights are available) and a lexical fallback."""

from __future__ import annotations

import logging
import math

from nexusrag.utils.text import content_terms, split_sentences, tokenize

log = logging.getLogger(__name__)


class LexicalReranker:
    """Deterministic relevance model over the candidate set.

    Combines IDF-weighted query-term coverage, phrase adjacency and chunk
    tightness. Weaker than a cross-encoder, but it is free, explainable and
    always available, which keeps the ablation "with vs without reranker" honest.
    """

    name = "lexical"

    def rerank(self, query: str, candidates: list[tuple[str, str]]) -> list[tuple[str, float]]:
        if not candidates:
            return []
        q_tokens = tokenize(query)
        q_terms = set(q_tokens)
        if not q_terms:
            return [(cid, 0.0) for cid, _ in candidates]

        doc_terms = {cid: content_terms(text) for cid, text in candidates}
        n_docs = len(candidates)
        df = {term: sum(1 for terms in doc_terms.values() if term in terms) for term in q_terms}
        idf = {term: math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5)) for term in q_terms}
        total_idf = sum(idf.values()) or 1.0

        scored: list[tuple[str, float]] = []
        for cid, text in candidates:
            terms = doc_terms[cid]
            overlap = sum(idf[t] for t in q_terms & terms) / total_idf
            phrase = self._phrase_score(q_tokens, text)
            length_penalty = 1.0 - min(len(text) / 4000.0, 0.25)
            score = (0.62 * overlap + 0.30 * phrase + 0.08) * length_penalty
            scored.append((cid, round(min(score, 1.0), 6)))
        return sorted(scored, key=lambda kv: (-kv[1], kv[0]))

    @staticmethod
    def _phrase_score(q_tokens: list[str], text: str) -> float:
        text_tokens = tokenize(text)
        if not text_tokens or not q_tokens:
            return 0.0
        pairs = set(zip(q_tokens, q_tokens[1:], strict=False))
        if not pairs:
            return 1.0 if q_tokens[0] in text_tokens else 0.0
        text_pairs = set(zip(text_tokens, text_tokens[1:], strict=False))
        matched = len(pairs & text_pairs)
        return matched / len(pairs)

    @staticmethod
    def sentence_scores(query: str, text: str) -> list[float]:
        q_terms = content_terms(query)
        out = []
        for sentence in split_sentences(text):
            terms = content_terms(sentence.text)
            out.append(len(q_terms & terms) / (len(q_terms) or 1))
        return out


class CrossEncoderReranker:
    name = "cross-encoder"

    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, max_length=384)
        self.model_name = model_name
        # Some checkpoints (e.g. bge-reranker) ship a sigmoid activation, so
        # ``predict`` already returns probabilities; applying it twice would
        # squash every score towards 0.5 and destroy the ranking.
        activation = getattr(self.model, "activation_fn", None) or getattr(
            self.model, "default_activation_function", None
        )
        self._returns_probability = type(activation).__name__ == "Sigmoid"

    def rerank(self, query: str, candidates: list[tuple[str, str]]) -> list[tuple[str, float]]:
        if not candidates:
            return []
        pairs = [(query, text) for _, text in candidates]
        raw = self.model.predict(pairs, show_progress_bar=False)
        scored = []
        for (cid, _), value in zip(candidates, raw, strict=False):
            value = float(value)
            if self._returns_probability:
                score = min(1.0, max(0.0, value))
            else:
                score = 1.0 / (1.0 + math.exp(-value))
            scored.append((cid, round(score, 6)))
        return sorted(scored, key=lambda kv: (-kv[1], kv[0]))


def cross_encoder_available(model_name: str) -> bool:
    try:
        from sentence_transformers import CrossEncoder

        CrossEncoder(model_name, local_files_only=True)
        return True
    except Exception:
        return False


def get_reranker(provider: str = "auto", model_name: str = "BAAI/bge-reranker-base"):
    provider = (provider or "auto").lower()
    if provider == "none":
        return None
    if provider in {"auto", "cross-encoder"}:
        if cross_encoder_available(model_name):
            try:
                return CrossEncoderReranker(model_name)
            except Exception as exc:  # pragma: no cover
                log.warning("Cross-encoder unavailable (%s); using lexical reranker", exc)
        elif provider == "cross-encoder":
            raise RuntimeError(f"cross-encoder {model_name} is not available locally")
        return LexicalReranker()
    raise ValueError(f"Unknown reranker provider: {provider}")

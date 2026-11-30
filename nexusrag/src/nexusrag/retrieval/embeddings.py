"""Embedding providers.

Three interchangeable backends keep the platform runnable everywhere:

* ``sentence-transformers`` - bge/e5 style transformer embeddings (best quality).
* ``tfidf``               - TF-IDF + truncated SVD (LSA). Dense, corpus-fitted, no downloads.
* ``hashing``             - signed feature hashing. Stateless and instant, used as the
                            always-available fallback when no model weights are present.

All providers return L2-normalised float32 matrices so cosine similarity is a dot product.
"""

from __future__ import annotations

import hashlib
import logging

import numpy as np

from nexusrag.utils.text import tokenize

log = logging.getLogger(__name__)


class Embedder:
    name = "base"
    dim = 0
    query_prefix = ""

    def encode(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode([self.query_prefix + text])[0]

    def fit(self, texts: list[str]) -> None:  # optional for corpus-fitted embedders
        return None

    @staticmethod
    def _normalise(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return (matrix / np.clip(norms, 1e-9, None)).astype(np.float32)


class HashingEmbedder(Embedder):
    name = "hashing"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text)
        grams = list(tokens)
        grams.extend(f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False))
        counts: dict[str, int] = {}
        for gram in grams:
            counts[gram] = counts.get(gram, 0) + 1
        for gram, count in counts.items():
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            index = value % self.dim
            sign = 1.0 if (value >> 63) & 1 else -1.0
            vec[index] += sign * (1.0 + np.log1p(count))
        return vec

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._normalise(np.vstack([self._vector(t) for t in texts]))


class TfidfSvdEmbedder(Embedder):
    """TF-IDF followed by randomised truncated SVD (LSA). Fitted on the corpus."""

    name = "tfidf"

    def __init__(self, dim: int = 256, max_features: int = 6000):
        self.dim = dim
        self.max_features = max_features
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.components: np.ndarray | None = None

    def fit(self, texts: list[str]) -> None:
        doc_freq: dict[str, int] = {}
        tokenised = [tokenize(t) for t in texts]
        for tokens in tokenised:
            for term in set(tokens):
                doc_freq[term] = doc_freq.get(term, 0) + 1
        ranked = sorted(doc_freq.items(), key=lambda kv: (-kv[1], kv[0]))[: self.max_features]
        self.vocab = {term: i for i, (term, _) in enumerate(ranked)}
        n_docs = max(len(texts), 1)
        self.idf = np.array(
            [np.log((1 + n_docs) / (1 + df)) + 1.0 for _, df in ranked], dtype=np.float32
        )
        matrix = self._raw_matrix(tokenised)
        dim = min(self.dim, matrix.shape[0] - 1, matrix.shape[1])
        dim = max(dim, 2)
        rng = np.random.default_rng(13)
        omega = rng.normal(size=(matrix.shape[1], dim + 10)).astype(np.float32)
        y = matrix @ omega
        q, _ = np.linalg.qr(y)
        b = q.T @ matrix
        _, _, vt = np.linalg.svd(b, full_matrices=False)
        self.components = vt[:dim].astype(np.float32)
        self.dim = self.components.shape[0]

    def _raw_matrix(self, tokenised: list[list[str]]) -> np.ndarray:
        matrix = np.zeros((len(tokenised), len(self.vocab)), dtype=np.float32)
        for row, tokens in enumerate(tokenised):
            counts: dict[int, int] = {}
            for token in tokens:
                col = self.vocab.get(token)
                if col is not None:
                    counts[col] = counts.get(col, 0) + 1
            for col, count in counts.items():
                matrix[row, col] = (1.0 + np.log(count)) * self.idf[col]
        return matrix

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self.components is None:
            raise RuntimeError("TfidfSvdEmbedder must be fitted before encoding")
        raw = self._raw_matrix([tokenize(t) for t in texts])
        return self._normalise(raw @ self.components.T)

    def state(self) -> dict:
        return {"vocab": self.vocab, "idf": self.idf, "components": self.components, "dim": self.dim}

    def load_state(self, state: dict) -> None:
        self.vocab = state["vocab"]
        self.idf = state["idf"]
        self.components = state["components"]
        self.dim = int(state["dim"])


class SentenceTransformerEmbedder(Embedder):
    name = "sentence-transformers"

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        # sentence-transformers renamed this method; support both names.
        if hasattr(self.model, "get_embedding_dimension"):
            self.dim = int(self.model.get_embedding_dimension())
        else:
            self.dim = int(self.model.get_sentence_embedding_dimension())
        lower = model_name.lower()
        if "bge" in lower:
            self.query_prefix = "Represent this sentence for searching relevant passages: "
        elif "e5" in lower:
            self.query_prefix = "query: "
        else:
            self.query_prefix = ""

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)


def _sentence_transformers_available(model_name: str) -> bool:
    try:
        import sentence_transformers  # noqa: F401
    except Exception:
        return False
    try:
        from sentence_transformers import SentenceTransformer

        SentenceTransformer(model_name, local_files_only=True)
        return True
    except Exception:
        return False


def get_embedder(provider: str = "auto", model_name: str = "BAAI/bge-small-en-v1.5") -> Embedder:
    provider = (provider or "auto").lower()
    if provider in {"auto", "sentence-transformers", "st"}:
        if _sentence_transformers_available(model_name):
            try:
                return SentenceTransformerEmbedder(model_name)
            except Exception as exc:  # pragma: no cover
                log.warning("Falling back from %s: %s", model_name, exc)
        if provider != "auto":
            raise RuntimeError(f"sentence-transformers model {model_name} is not available locally")
        return HashingEmbedder()
    if provider == "tfidf":
        return TfidfSvdEmbedder()
    if provider == "hashing":
        return HashingEmbedder()
    raise ValueError(f"Unknown embedding provider: {provider}")

"""Okapi BM25 with an inverted index and pre-retrieval access filtering."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from nexusrag.utils.text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len = np.zeros(0, dtype=np.float32)
        self.idf: dict[str, float] = {}
        self.avgdl = 1.0
        self.n_docs = 0

    def fit(self, texts: list[str]) -> BM25Index:
        self.n_docs = len(texts)
        self.postings = defaultdict(list)
        self.doc_len = np.zeros(self.n_docs, dtype=np.float32)
        df: dict[str, int] = defaultdict(int)
        for idx, text in enumerate(texts):
            tokens = tokenize(text)
            self.doc_len[idx] = len(tokens)
            counts: dict[str, int] = defaultdict(int)
            for token in tokens:
                counts[token] += 1
            for token, count in counts.items():
                self.postings[token].append((idx, count))
                df[token] += 1
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 1.0
        self.idf = {
            term: math.log(1 + (self.n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }
        return self

    def scores(self, query: str, allowed: np.ndarray | None = None) -> np.ndarray:
        out = np.zeros(self.n_docs, dtype=np.float32)
        if not self.n_docs:
            return out
        for token in tokenize(query):
            idf = self.idf.get(token)
            if idf is None:
                continue
            for doc_idx, tf in self.postings[token]:
                if allowed is not None and not allowed[doc_idx]:
                    continue
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc_idx] / max(self.avgdl, 1e-9))
                out[doc_idx] += idf * (tf * (self.k1 + 1)) / (tf + norm)
        return out

    def search(self, query: str, k: int = 20, allowed: np.ndarray | None = None) -> list[tuple[int, float]]:
        scores = self.scores(query, allowed)
        if not scores.size:
            return []
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        ranked = sorted(((int(i), float(scores[i])) for i in top if scores[i] > 0), key=lambda kv: -kv[1])
        return ranked

"""Vector stores: an in-process NumPy store plus an optional Qdrant adapter.

Both accept an ``allowed_roles`` set at query time and apply it *inside* the
store, before any similarity ranking is returned to the caller.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from nexusrag.models import Role


class InMemoryVectorStore:
    name = "memory"

    def __init__(self, dim: int = 0):
        self.dim = dim
        self.ids: list[str] = []
        self.vectors: np.ndarray | None = None
        self.roles: list[list[str]] = []

    def build(self, ids: list[str], vectors: np.ndarray, roles: list[list[str]]) -> None:
        self.ids = list(ids)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.roles = [list(r) for r in roles]
        self.dim = int(self.vectors.shape[1]) if self.vectors.size else 0

    def _mask(self, allowed_roles: set[str] | None) -> np.ndarray | None:
        if allowed_roles is None:
            return None
        return np.array([bool(allowed_roles & set(r)) for r in self.roles], dtype=bool)

    def search(self, query_vec: np.ndarray, k: int = 20, allowed_roles: set[str] | None = None) -> list[tuple[str, float]]:
        if self.vectors is None or not len(self.ids):
            return []
        scores = self.vectors @ query_vec.astype(np.float32)
        mask = self._mask(allowed_roles)
        if mask is not None:
            if not mask.any():
                return []
            scores = np.where(mask, scores, -np.inf)
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        ranked = sorted(((self.ids[i], float(scores[i])) for i in top if np.isfinite(scores[i])), key=lambda kv: -kv[1])
        return ranked

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        if self.vectors is not None:
            np.save(directory / "vectors.npy", self.vectors)
        (directory / "vectors.json").write_text(json.dumps({"ids": self.ids, "roles": self.roles}))

    @classmethod
    def load(cls, directory: Path) -> InMemoryVectorStore:
        meta = json.loads((directory / "vectors.json").read_text())
        store = cls()
        store.build(meta["ids"], np.load(directory / "vectors.npy"), meta["roles"])
        return store


class QdrantVectorStore:
    """Optional adapter. Enabled with ``NEXUSRAG_VECTOR_STORE=qdrant``.

    Payload filtering (``allowed_roles``) is pushed down to Qdrant so restricted
    points are never scored or returned.
    """

    name = "qdrant"

    def __init__(self, collection: str = "nexusrag", url: str = "http://localhost:6333", dim: int = 512):
        from qdrant_client import QdrantClient

        self.client = QdrantClient(url=url)
        self.collection = collection
        self.dim = dim

    def build(self, ids: list[str], vectors: np.ndarray, roles: list[list[str]], payloads: list[dict] | None = None) -> None:
        from qdrant_client import models as qm

        self.client.recreate_collection(
            collection_name=self.collection,
            vectors_config=qm.VectorParams(size=int(vectors.shape[1]), distance=qm.Distance.COSINE),
        )
        points = []
        for i, point_id in enumerate(ids):
            payload = {"chunk_id": point_id, "roles": roles[i], **(payloads[i] if payloads else {})}
            points.append(qm.PointStruct(id=i, vector=vectors[i].tolist(), payload=payload))
        self.client.upsert(collection_name=self.collection, points=points)
        self.id_map = {i: pid for i, pid in enumerate(ids)}

    def search(self, query_vec: np.ndarray, k: int = 20, allowed_roles: set[str] | None = None) -> list[tuple[str, float]]:
        from qdrant_client import models as qm

        flt = None
        if allowed_roles:
            flt = qm.Filter(must=[qm.FieldCondition(key="roles", match=qm.MatchAny(any=sorted(allowed_roles)))])
        hits = self.client.search(
            collection_name=self.collection, query_vector=query_vec.tolist(), limit=k, query_filter=flt
        )
        return [(hit.payload["chunk_id"], float(hit.score)) for hit in hits]


def build_vector_store(settings, dim: int):
    provider = (getattr(settings, "vector_store", "memory") or "memory").lower()
    if provider == "qdrant":
        return QdrantVectorStore(dim=dim)
    return InMemoryVectorStore(dim=dim)


def role_set(role: Role | str) -> set[str]:
    return {role.value if isinstance(role, Role) else str(role)}

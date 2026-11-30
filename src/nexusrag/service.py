"""Application service: one index, one retriever, shared by API and UI."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

from nexusrag.auth import UserStore
from nexusrag.config import Settings, get_settings
from nexusrag.generation.answer import AnswerGenerator
from nexusrag.ingestion.chunking import chunk_document
from nexusrag.ingestion.pipeline import CorpusLoader, load_persisted, persist_corpus
from nexusrag.models import Answer, Chunk, Document, Role
from nexusrag.rbac import AccessPolicy
from nexusrag.retrieval.retriever import HybridRetriever, build_index

log = logging.getLogger(__name__)


@dataclass
class IndexBundle:
    documents: list[Document] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    retriever: HybridRetriever | None = None
    built_at: str = ""
    build_ms: float = 0.0


class RAGService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._bundle = IndexBundle()
        self.users = UserStore(self.settings.users_file)

    # -- indexing -------------------------------------------------------
    def ensure_index(self, force: bool = False) -> IndexBundle:
        with self._lock:
            if self._bundle.retriever is not None and not force:
                return self._bundle
            started = time.perf_counter()
            loaded = CorpusLoader(settings=self.settings).load()
            documents = [item.doc for item in loaded]
            chunks = []
            for item in loaded:
                chunks.extend(
                    chunk_document(
                        item,
                        strategy=self.settings.chunking_strategy,
                        size=self.settings.chunk_size,
                        overlap=self.settings.chunk_overlap,
                    )
                )
            retriever = build_index(
                chunks,
                settings=self.settings,
                embedding=self.settings.embedding_provider,
                mode="hybrid",
                use_reranker=self.settings.reranker != "none",
            )
            self._bundle = IndexBundle(
                documents=documents,
                chunks=chunks,
                retriever=retriever,
                built_at=datetime.now(UTC).isoformat(timespec="seconds"),
                build_ms=round((time.perf_counter() - started) * 1000, 1),
            )
            persist_corpus(documents, chunks, self.settings.index_dir)
            log.info(
                "index built: %s documents, %s chunks in %.0f ms",
                len(documents), len(chunks), self._bundle.build_ms,
            )
            return self._bundle

    def load_persisted_index(self) -> IndexBundle:
        documents, chunks = load_persisted(self.settings.index_dir)
        if not chunks:
            return self.ensure_index()
        with self._lock:
            self._bundle = IndexBundle(
                documents=documents,
                chunks=chunks,
                retriever=build_index(
                    chunks,
                    settings=self.settings,
                    embedding=self.settings.embedding_provider,
                    mode="hybrid",
                    use_reranker=self.settings.reranker != "none",
                ),
                built_at=datetime.now(UTC).isoformat(timespec="seconds"),
            )
            return self._bundle

    # -- accessors ------------------------------------------------------
    @property
    def bundle(self) -> IndexBundle:
        return self.ensure_index()

    @property
    def retriever(self) -> HybridRetriever:
        return self.ensure_index().retriever

    def generator(self) -> AnswerGenerator:
        return AnswerGenerator(self.retriever, self.settings)

    def documents_for(self, role: Role) -> list[Document]:
        return AccessPolicy.filter_documents(self.bundle.documents, role)

    def all_documents(self) -> list[Document]:
        return list(self.bundle.documents)

    def access_matrix(self) -> list[dict]:
        return AccessPolicy.summary()

    def chunks_for_document(self, doc_id: str, role: Role) -> list[Chunk]:
        return [c for c in self.bundle.chunks if c.doc_id == doc_id and role in c.allowed_roles]

    # -- queries --------------------------------------------------------
    def query(
        self, question: str, role: Role, *, top_k: int | None = None, use_rewrite: bool = True
    ) -> Answer:
        return self.generator().generate(question, role, top_k=top_k, use_rewrite=use_rewrite)

    def stream(self, question: str, role: Role, *, top_k: int | None = None, use_rewrite: bool = True):
        return self.generator().stream(question, role, top_k=top_k, use_rewrite=use_rewrite)

    def system_info(self) -> dict:
        bundle = self.bundle
        retriever = bundle.retriever
        return {
            "documents": len(bundle.documents),
            "chunks": len(bundle.chunks),
            "index_built_at": bundle.built_at,
            "index_build_ms": bundle.build_ms,
            "embedding_provider": retriever.embedder.name if retriever else "n/a",
            "embedding_model": getattr(retriever.embedder, "model_name", self.settings.embedding_model)
            if retriever else "n/a",
            "reranker": getattr(retriever.reranker, "name", "none") if retriever else "none",
            "llm_provider": self.settings.llm_provider,
            "llm_model": self.settings.llm_model,
            "chunking": f"{self.settings.chunking_strategy}/{self.settings.chunk_size}",
            "top_k": self.settings.top_k,
            "confidence_threshold": self.settings.confidence_threshold,
            "faithfulness_threshold": self.settings.faithfulness_threshold,
        }


_SERVICE: RAGService | None = None
_SERVICE_LOCK = threading.Lock()


def get_service(settings: Settings | None = None) -> RAGService:
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = RAGService(settings)
        return _SERVICE

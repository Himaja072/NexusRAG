"""Ingestion pipeline: manifest -> documents -> chunks -> persisted index."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from nexusrag.config import Settings, get_settings
from nexusrag.ingestion.chunking import chunk_document
from nexusrag.ingestion.loaders import LoadedDocument, load_document
from nexusrag.models import Chunk, Document

log = logging.getLogger(__name__)


class CorpusLoader:
    """Reads ``data/corpus/manifest.json`` and loads every listed document."""

    def __init__(self, corpus_dir: Path | None = None, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.corpus_dir = corpus_dir or (self.settings.data_dir / "corpus")

    def manifest(self) -> list[dict]:
        manifest_path = self.corpus_dir / "manifest.json"
        if not manifest_path.exists():
            return []
        entries = json.loads(manifest_path.read_text())
        return [entry for entry in entries if (self.corpus_dir / entry["file"]).exists()]

    def load(self) -> list[LoadedDocument]:
        loaded: list[LoadedDocument] = []
        for entry in self.manifest():
            path = self.corpus_dir / entry["file"]
            try:
                loaded.append(load_document(path, entry))
            except Exception as exc:  # pragma: no cover - defensive
                log.exception("Failed to load %s: %s", path.name, exc)
        return loaded


def build_chunks(
    loaded_docs: list[LoadedDocument],
    *,
    strategy: str = "recursive",
    size: int = 512,
    overlap: int = 64,
    embed_fn=None,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for loaded in loaded_docs:
        chunks.extend(chunk_document(loaded, strategy=strategy, size=size, overlap=overlap, embed_fn=embed_fn))
    return chunks


def persist_corpus(documents: list[Document], chunks: list[Chunk], index_dir: Path) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "documents.jsonl").write_text(
        "\n".join(doc.model_dump_json() for doc in documents) + "\n"
    )
    (index_dir / "chunks.jsonl").write_text("\n".join(chunk.model_dump_json() for chunk in chunks) + "\n")


def load_persisted(index_dir: Path) -> tuple[list[Document], list[Chunk]]:
    docs_path = index_dir / "documents.jsonl"
    chunks_path = index_dir / "chunks.jsonl"
    documents = (
        [Document.model_validate_json(line) for line in docs_path.read_text().splitlines() if line.strip()]
        if docs_path.exists()
        else []
    )
    chunks = (
        [Chunk.model_validate_json(line) for line in chunks_path.read_text().splitlines() if line.strip()]
        if chunks_path.exists()
        else []
    )
    return documents, chunks

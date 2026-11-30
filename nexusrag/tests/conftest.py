"""Shared fixtures. Tests use the real embedding and reranker stack; unit
level tests that need speed pass ``embedding="hashing"`` explicitly."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("NEXUSRAG_AUTH_SECRET", "test-secret")

from nexusrag.config import Settings, get_settings  # noqa: E402
from nexusrag.ingestion.pipeline import CorpusLoader  # noqa: E402
from nexusrag.service import RAGService  # noqa: E402


@pytest.fixture(scope="session")
def settings() -> Settings:
    return get_settings()


@pytest.fixture(scope="session")
def corpus():
    return CorpusLoader().load()


@pytest.fixture(scope="session")
def service() -> RAGService:
    instance = RAGService()
    instance.ensure_index()
    return instance

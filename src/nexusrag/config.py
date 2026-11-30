"""Runtime configuration.

Every knob can be overridden with a ``NEXUSRAG_`` prefixed environment variable,
e.g. ``NEXUSRAG_LLM_PROVIDER=openai`` or ``NEXUSRAG_TOP_K=8``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# In a src layout this is the checkout; in a wheel install it is site-packages, so fall
# back to the working directory (or an explicit NEXUSRAG_DATA_DIR) when data/ is absent.
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_CANDIDATE_ROOT = _PACKAGE_ROOT.parent.parent
REPO_ROOT = _CANDIDATE_ROOT if (_CANDIDATE_ROOT / "data").is_dir() else Path.cwd()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="NEXUSRAG_", env_file=".env", extra="ignore")

    # --- storage ---------------------------------------------------------
    data_dir: Path = REPO_ROOT / "data"
    index_dir: Path = REPO_ROOT / "data" / "index"
    artifacts_dir: Path = REPO_ROOT / ".artifacts"

    # --- chunking --------------------------------------------------------
    chunk_size: int = 512          # target characters, not tokens
    chunk_overlap: int = 64
    chunking_strategy: str = "recursive"  # recursive | semantic

    # --- retrieval -------------------------------------------------------
    embedding_provider: str = "auto"  # auto | sentence-transformers | hashing | tfidf
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker: str = "auto"            # auto | cross-encoder | lexical | none
    reranker_model: str = "BAAI/bge-reranker-base"
    top_k: int = 6
    candidate_k: int = 40             # per-retriever candidates before fusion
    rrf_k: int = 60

    # --- generation / guardrails ----------------------------------------
    llm_provider: str = "offline"     # offline | openai | ollama
    llm_model: str = "gpt-4o-mini"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.1:8b"
    max_answer_tokens: int = 700
    temperature: float = 0.0
    confidence_threshold: float = 0.35
    faithfulness_threshold: float = 0.6

    # --- pricing (USD per 1M tokens) ------------------------------------
    prompt_price_per_mtok: float = 0.15
    completion_price_per_mtok: float = 0.60
    embedding_price_per_mtok: float = 0.02

    # --- auth ------------------------------------------------------------
    auth_secret: str = Field(
        default="dev-only-change-me",
        description="HMAC secret for session tokens. Override in production.",
    )
    token_ttl_seconds: int = 60 * 60 * 8
    users_file: Path = REPO_ROOT / "data" / "users.json"

    def resolve_dirs(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.resolve_dirs()
    return settings

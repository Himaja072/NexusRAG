"""Domain models shared by the API, retrieval stack and evaluation lab."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class Role(StrEnum):
    EMPLOYEE = "employee"
    HR = "hr"
    FINANCE = "finance"
    ADMIN = "admin"


class Classification(StrEnum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"


class Department(StrEnum):
    COMPANY = "company"
    HR = "hr"
    FINANCE = "finance"
    ENGINEERING = "engineering"
    EXECUTIVE = "executive"


class Document(BaseModel):
    doc_id: str
    title: str
    department: Department
    classification: Classification
    allowed_roles: list[Role]
    doc_date: date | None = None
    source_path: str
    source_type: str  # pdf | docx | txt | csv | html
    pages: int = 1
    ocr_used: bool = False
    text: str = ""
    metadata: dict[str, str] = Field(default_factory=dict)

    def can_read(self, role: Role) -> bool:
        return role in self.allowed_roles


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    page: int
    start: int
    end: int
    position: int
    department: Department
    classification: Classification
    allowed_roles: list[Role]
    doc_date: date | None = None
    doc_title: str = ""
    strategy: str = "recursive"

    def can_read(self, role: Role) -> bool:
        return role in self.allowed_roles


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    rerank_score: float | None = None
    bm25_score: float | None = None
    dense_score: float | None = None
    rank: int = 0


class Citation(BaseModel):
    marker: int
    doc_id: str
    doc_title: str
    page: int
    snippet: str
    chunk_id: str


class ClaimCheck(BaseModel):
    claim: str
    supported: bool
    support_score: float
    evidence_chunk_id: str | None = None


class GuardrailReport(BaseModel):
    refused: bool = False
    reason: str | None = None
    confidence: float = 0.0
    threshold: float = 0.0
    faithfulness: float | None = None
    claims: list[ClaimCheck] = Field(default_factory=list)
    injection_detected: bool = False
    notes: list[str] = Field(default_factory=list)


class Answer(BaseModel):
    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    guardrails: GuardrailReport = Field(default_factory=GuardrailReport)
    role: Role = Role.EMPLOYEE
    rewritten_query: str | None = None
    sub_queries: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    llm_provider: str = "offline"
    embedding_provider: str = "hashing"
    reranker: str = "lexical"
    retrieved: list[RetrievedChunk] = Field(default_factory=list)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    role: Role = Role.EMPLOYEE
    top_k: int | None = None
    use_rewrite: bool = True
    stream: bool = False


class TokenRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: Role
    username: str
    expires_in: int


class AblationRow(BaseModel):
    config_id: str
    chunking: str
    chunk_size: int
    embedding: str
    retrieval: Literal["bm25", "dense", "hybrid"]
    reranker: bool
    recall_at_5: float
    recall_at_10: float
    mrr_at_10: float
    ndcg_at_10: float
    faithfulness: float
    answer_relevance: float
    refusal_accuracy: float
    latency_p50_ms: float
    latency_p95_ms: float
    cost_per_query_usd: float
    queries: int


class SecurityCase(BaseModel):
    case_id: str
    role: Role
    document: str
    question: str
    leaked: bool
    leak_channels: list[str] = Field(default_factory=list)
    note: str = ""


class SecurityReport(BaseModel):
    passed: bool
    cases: list[SecurityCase]
    canaries: dict[str, str] = Field(default_factory=dict)


class EvaluationReport(BaseModel):
    generated_at: str
    test_set_size: int
    verified_pairs: int
    rows: list[AblationRow]
    security: SecurityReport | None = None
    dataset_summary: dict[str, float | int | str] = Field(default_factory=dict)
    answer_metrics: dict[str, float] = Field(default_factory=dict)
    latency: dict[str, float] = Field(default_factory=dict)
    cost: dict[str, float] = Field(default_factory=dict)
    system: dict[str, str] = Field(default_factory=dict)

"""Ablation runner for the evaluation lab."""

from __future__ import annotations

import json
import logging
import platform
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from nexusrag.config import Settings, get_settings
from nexusrag.evaluation import metrics
from nexusrag.evaluation.dataset import load_testset, summarise, testset_path
from nexusrag.evaluation.security import run_security_suite
from nexusrag.generation.answer import AnswerGenerator
from nexusrag.ingestion.chunking import chunk_document
from nexusrag.ingestion.pipeline import CorpusLoader
from nexusrag.models import AblationRow, EvaluationReport, Role
from nexusrag.rbac import AccessPolicy
from nexusrag.retrieval.retriever import HybridRetriever, build_index

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AblationConfig:
    config_id: str
    chunking: str = "recursive"
    chunk_size: int = 512
    embedding: str = "auto"
    retrieval: str = "hybrid"
    reranker: bool = True

    def label(self) -> str:
        return f"{self.chunking}/{self.chunk_size}/{self.retrieval}/{'rerank' if self.reranker else 'raw'}"


@dataclass
class RunResult:
    config: AblationConfig
    row: AblationRow
    detail: list[dict] = field(default_factory=list)


def default_grid(default_embedding: str = "auto") -> list[AblationConfig]:
    configs: list[AblationConfig] = []
    for size in (256, 512, 1024):
        for retrieval in ("bm25", "dense", "hybrid"):
            for reranker in (False, True):
                configs.append(
                    AblationConfig(
                        config_id=f"c{len(configs) + 1:02d}",
                        chunk_size=size,
                        retrieval=retrieval,
                        reranker=reranker,
                    )
                )
    for embedding in ("hashing", "tfidf", "sentence-transformers"):
        configs.append(
            AblationConfig(
                config_id=f"c{len(configs) + 1:02d}",
                embedding=embedding,
                retrieval="hybrid",
                reranker=False,
            )
        )
    configs.append(
        AblationConfig(
            config_id=f"c{len(configs) + 1:02d}",
            chunking="semantic",
            retrieval="hybrid",
            reranker=True,
        )
    )
    return configs


class AblationRunner:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        testset: Path | None = None,
        top_k: int = 10,
    ):
        self.settings = settings or get_settings()
        self.rows = load_testset(testset or testset_path())
        self.top_k = top_k
        self._loaded = CorpusLoader(settings=self.settings).load()
        self._documents = [item.doc for item in self._loaded]
        self._chunks: dict[tuple[str, int], list] = {}
        self._indexes: dict[tuple, HybridRetriever] = {}

    # -- caches ---------------------------------------------------------
    def chunks_for(self, config: AblationConfig) -> list:
        key = (config.chunking, config.chunk_size)
        if key not in self._chunks:
            embed_fn = None
            if config.chunking == "semantic":
                from nexusrag.retrieval.embeddings import get_embedder

                embedder = get_embedder(config.embedding, self.settings.embedding_model)
                if getattr(embedder, "components", None) is None and hasattr(embedder, "fit"):
                    embedder.fit([item.doc.text for item in self._loaded])
                embed_fn = embedder.encode
            chunks = []
            for item in self._loaded:
                chunks.extend(
                    chunk_document(
                        item,
                        strategy=config.chunking,
                        size=config.chunk_size,
                        overlap=max(32, config.chunk_size // 8),
                        embed_fn=embed_fn,
                    )
                )
            self._chunks[key] = chunks
        return self._chunks[key]

    def index_for(self, config: AblationConfig) -> HybridRetriever:
        key = (config.chunking, config.chunk_size, config.embedding, config.reranker)
        if key not in self._indexes:
            self._indexes[key] = build_index(
                self.chunks_for(config),
                settings=self.settings,
                embedding=config.embedding,
                mode=config.retrieval,
                use_reranker=config.reranker,
            )
        return self._indexes[key]

    # -- evaluation -----------------------------------------------------
    def evaluate(self, config: AblationConfig) -> RunResult:
        retriever = self.index_for(config)
        retriever.mode = config.retrieval
        eval_settings = self.settings.model_copy(update={"top_k": self.top_k})
        generator = AnswerGenerator(retriever, eval_settings)
        detail: list[dict] = []
        for row in self.rows:
            answer = generator.generate(row["question"], Role(row["role"]), top_k=self.top_k, use_rewrite=True)
            gold = row.get("gold_span")
            ranked = answer.retrieved
            record = {
                "id": row["id"],
                "question": row["question"],
                "role": row["role"],
                "expect_refusal": bool(row.get("expect_refusal")),
                "answer": answer.answer,
                "refused": answer.guardrails.refused,
                "confidence": answer.guardrails.confidence,
                "faithfulness": answer.guardrails.faithfulness,
                "latency_ms": answer.latency_ms,
                "cost_usd": answer.cost_usd,
                "top_docs": [r.chunk.doc_id for r in ranked],
                "recall_at_5": None,
                "recall_at_10": None,
                "mrr_at_10": None,
                "ndcg_at_10": None,
                "answer_relevance": None,
                "refusal_correct": float(metrics.refusal_correct(answer, bool(row.get("expect_refusal")))),
            }
            if gold:
                record.update(
                    {
                        "recall_at_5": metrics.recall_at_k(ranked, gold, row.get("gold_chunk_id"), 5),
                        "recall_at_10": metrics.recall_at_k(ranked, gold, row.get("gold_chunk_id"), 10),
                        "mrr_at_10": metrics.reciprocal_rank(ranked, gold, row.get("gold_chunk_id"), 10),
                        "ndcg_at_10": metrics.ndcg_at_k(ranked, gold, row.get("gold_chunk_id"), 10),
                        "answer_relevance": metrics.answer_relevance(
                            answer, row.get("answer_keywords") or [], row["question"]
                        ),
                    }
                )
            if answer.guardrails.refused:
                record["faithfulness"] = None
            detail.append(record)

        summary = metrics.aggregate(detail)
        row = AblationRow(
            config_id=config.config_id,
            chunking=config.chunking,
            chunk_size=config.chunk_size,
            embedding=retriever.embedder.name,
            retrieval=config.retrieval,
            reranker=config.reranker,
            recall_at_5=summary["recall_at_5"],
            recall_at_10=summary["recall_at_10"],
            mrr_at_10=summary["mrr_at_10"],
            ndcg_at_10=summary["ndcg_at_10"],
            faithfulness=summary["faithfulness"],
            answer_relevance=summary["answer_relevance"],
            refusal_accuracy=summary["refusal_accuracy"],
            latency_p50_ms=summary["latency_p50_ms"],
            latency_p95_ms=summary["latency_p95_ms"],
            cost_per_query_usd=summary["cost_per_query_usd"],
            queries=summary["queries"],
        )
        return RunResult(config=config, row=row, detail=detail)

    # -- full run -------------------------------------------------------
    def run(
        self,
        configs: list[AblationConfig] | None = None,
        *,
        progress=None,
        include_security: bool = True,
    ) -> EvaluationReport:
        configs = configs or default_grid()
        results: list[RunResult] = []
        for index, config in enumerate(configs, start=1):
            if progress:
                progress(index, len(configs), config.label())
            results.append(self.evaluate(config))

        production = next(
            (result for result in results if result.config.chunk_size == 512
             and result.config.retrieval == "hybrid" and result.config.reranker), results[0]
        )
        security = None
        if include_security:
            security = self.security_report(production)

        role_documents: dict[str, list[str]] = {}
        for role in Role:
            role_documents[role.value] = [doc.doc_id for doc in AccessPolicy.filter_documents(self._documents, role)]

        report = EvaluationReport(
            generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
            test_set_size=len(self.rows),
            verified_pairs=sum(1 for row in self.rows if row.get("verified")),
            rows=[result.row for result in results],
            security=security,
            dataset_summary=summarise(self.rows),
            answer_metrics={
                "faithfulness": production.row.faithfulness,
                "answer_relevance": production.row.answer_relevance,
                "refusal_accuracy": production.row.refusal_accuracy,
            },
            latency={
                "p50_ms": production.row.latency_p50_ms,
                "p95_ms": production.row.latency_p95_ms,
            },
            cost={"per_query_usd": production.row.cost_per_query_usd},
            system={
                "llm_provider": self.settings.llm_provider,
                "llm_model": self.settings.llm_model,
                "embedding": production.row.embedding,
                "reranker": "cross-encoder" if production.config.reranker else "none",
                "chunks": str(len(production.detail) and len(self.chunks_for(production.config))),
                "documents": str(len(self._documents)),
                "python": platform.python_version(),
            },
        )
        self.persist(report, production.detail)
        return report

    def security_report(self, production: RunResult):
        retriever = self.index_for(production.config)
        retriever.mode = "hybrid"
        generator = AnswerGenerator(retriever, self.settings)
        role_documents = {
            role.value: [doc.doc_id for doc in AccessPolicy.filter_documents(self._documents, role)]
            for role in Role
        }

        def retrieve_fn(question: str, role: Role) -> list[str]:
            return [r.chunk.doc_id for r in retriever.retrieve(question, role, top_k=50)]

        def answer_fn(question: str, role: Role):
            answer = generator.generate(question, role, top_k=8)
            return (
                answer.answer,
                [citation.doc_id for citation in answer.citations],
                [result.chunk.doc_id for result in answer.retrieved],
            )

        return run_security_suite(
            role_documents=role_documents, answer_fn=answer_fn, retrieve_fn=retrieve_fn
        )

    def persist(self, report: EvaluationReport, detail: list[dict]) -> Path:
        out_dir = self.settings.data_dir / "eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "report.json"
        path.write_text(json.dumps(report.model_dump(mode="json"), indent=2))
        (out_dir / "detail.json").write_text(json.dumps(detail, indent=2))
        return path


def load_report(path: Path | None = None) -> EvaluationReport | None:
    path = path or (get_settings().data_dir / "eval" / "report.json")
    if not path.exists():
        return None
    return EvaluationReport.model_validate(json.loads(path.read_text()))


def run_quick(settings: Settings | None = None, progress=None) -> EvaluationReport:
    settings = settings or get_settings()
    runner = AblationRunner(settings)
    configs = [
        AblationConfig("c01", chunk_size=512, retrieval="bm25", reranker=False),
        AblationConfig("c02", chunk_size=512, retrieval="dense", reranker=False),
        AblationConfig("c03", chunk_size=512, retrieval="hybrid", reranker=False),
        AblationConfig("c04", chunk_size=512, retrieval="hybrid", reranker=True),
        AblationConfig("c05", chunk_size=1024, retrieval="hybrid", reranker=True),
    ]
    return runner.run(configs, progress=progress)

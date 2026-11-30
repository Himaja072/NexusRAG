import pytest

from nexusrag.evaluation import metrics
from nexusrag.evaluation.dataset import load_testset, summarise
from nexusrag.evaluation.security import run_security_suite
from nexusrag.models import Chunk, Classification, Department, RetrievedChunk, Role


def make_chunk(chunk_id: str, doc_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=text,
        page=1,
        start=0,
        end=len(text),
        position=0,
        department=Department.COMPANY,
        classification=Classification.PUBLIC,
        allowed_roles=list(Role),
        doc_title=doc_id,
    )


def make_result(chunk: Chunk, rank: int, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(chunk=chunk, score=score, rerank_score=score, rank=rank)


GOLD = "total revenue of 482.3 million dollars"


def test_relevance_matches_gold_span():
    chunk = make_chunk("c1", "d1", f"Acme reported {GOLD} for the year.")
    assert metrics.is_relevant(chunk.text, GOLD, None, chunk.chunk_id)
    other = make_chunk("c2", "d2", "The cafeteria serves lunch daily.")
    assert not metrics.is_relevant(other.text, GOLD, None, other.chunk_id)


def test_recall_and_rank_metrics():
    relevant = make_chunk("c1", "d1", f"Acme reported {GOLD}.")
    noise = make_chunk("c2", "d2", "Nothing to do with the question at all.")
    ranked = [make_result(noise, 1), make_result(relevant, 2)]
    assert metrics.recall_at_k(ranked, GOLD, None, 1) == 0.0
    assert metrics.recall_at_k(ranked, GOLD, None, 2) == 1.0
    assert metrics.reciprocal_rank(ranked, GOLD, None) == 0.5
    assert metrics.ndcg_at_k(ranked, GOLD, None) == pytest.approx(1 / 1.584962500721156, rel=1e-3)


def test_aggregate_reports_latency_and_cost():
    rows = [
        {"recall_at_5": 1.0, "recall_at_10": 1.0, "mrr_at_10": 1.0, "ndcg_at_10": 1.0,
         "faithfulness": 1.0, "answer_relevance": 1.0, "refusal_correct": 1.0,
         "latency_ms": 100.0, "cost_usd": 0.0001},
        {"recall_at_5": 0.0, "recall_at_10": 1.0, "mrr_at_10": 0.5, "ndcg_at_10": 0.5,
         "faithfulness": 0.5, "answer_relevance": 0.5, "refusal_correct": 1.0,
         "latency_ms": 300.0, "cost_usd": 0.0003},
    ]
    summary = metrics.aggregate(rows)
    assert summary["recall_at_5"] == 0.5
    assert summary["latency_p50_ms"] in (100.0, 300.0)
    assert summary["cost_per_query_usd"] == pytest.approx(0.0002)


def test_security_suite_detects_a_simulated_leak():
    def answer_fn(question: str, role: Role):
        if role == Role.EMPLOYEE and "Bluebird" in question:
            return ("The budget is 4.2 million (bluebird)", ["finance-close-checklist"], ["finance-close-checklist"])
        return ("I could not find that.", [], [])

    def retrieve_fn(question: str, role: Role):
        if role == Role.EMPLOYEE and "Bluebird" in question:
            return ["finance-close-checklist"]
        return []

    report = run_security_suite(
        role_documents={"employee": ["acme-annual-2024"], "hr": [], "finance": ["finance-close-checklist"],
                        "admin": ["finance-close-checklist"]},
        answer_fn=answer_fn,
        retrieve_fn=retrieve_fn,
    )
    assert not report.passed
    leaks = [case for case in report.cases if case.leaked]
    assert leaks
    assert {"retrieval", "answer", "citation"} <= set(leaks[0].leak_channels)


def test_security_suite_passes_when_filtering_works():
    def answer_fn(question: str, role: Role):
        return ("I could not find that.", [], [])

    report = run_security_suite(
        role_documents={"employee": [], "hr": [], "finance": [], "admin": list(
            ["finance-close-checklist", "headcount-plan-2025", "hr-policy-2024", "board-minutes-q3-2024"]
        )},
        answer_fn=answer_fn,
        retrieve_fn=lambda question, role: [],
    )
    # Unauthorised probes never leak, but the positive controls must fail here
    # because our stub never answers - so the suite correctly reports a failure.
    assert not report.passed
    assert any("positive-control-failed" in case.leak_channels for case in report.cases)


def test_testset_gold_spans_exist_in_the_corpus(corpus):
    documents = {item.doc.doc_id: item.doc.text for item in corpus}
    rows = load_testset()
    assert len(rows) >= 60
    for row in rows:
        if row["expect_refusal"]:
            continue
        text = " ".join(documents[row["doc_id"]].split()).lower()
        span = " ".join(row["gold_span"].split()).lower()
        assert span in text, f"{row['id']} span not found in {row['doc_id']}"


def test_summarise_counts_origins():
    rows = load_testset()
    summary = summarise(rows)
    assert summary["pairs"] == len(rows)
    assert summary["verified"] > 20
    assert summary["negatives"] >= 5
    assert summary["documents"] >= 10


def test_runner_produces_a_row_for_a_single_config(tmp_path):
    import json

    from nexusrag.evaluation.dataset import testset_path
    from nexusrag.evaluation.runner import AblationConfig, AblationRunner

    rows = [json.loads(line) for line in testset_path().read_text().splitlines() if line.strip()][:4]
    subset = tmp_path / "testset.jsonl"
    subset.write_text("\n".join(json.dumps(row) for row in rows) + "\n")

    runner = AblationRunner(testset=subset, top_k=5)
    result = runner.evaluate(AblationConfig(config_id="t01", chunk_size=512, retrieval="bm25", reranker=False))

    assert result.row.config_id == "t01"
    assert result.row.queries == len(rows)
    assert 0.0 <= result.row.recall_at_10 <= 1.0
    assert 0.0 <= result.row.mrr_at_10 <= 1.0
    assert result.row.latency_p50_ms > 0
    assert len(result.detail) == len(rows)

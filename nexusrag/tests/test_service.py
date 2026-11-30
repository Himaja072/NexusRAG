"""End-to-end tests against the production stack (bge embeddings + cross-encoder)."""

import pytest

from nexusrag.config import Settings
from nexusrag.models import Role
from nexusrag.service import RAGService


@pytest.fixture(scope="module")
def service() -> RAGService:
    settings = Settings(embedding_provider="auto", reranker="auto", auth_secret="test-secret")
    instance = RAGService(settings)
    instance.ensure_index()
    return instance


def test_revenue_question_is_answered_with_citation(service):
    answer = service.query("What was Acme's total revenue in fiscal year 2024?", Role.EMPLOYEE)
    assert not answer.guardrails.refused
    assert "482.3" in answer.answer
    assert answer.citations
    assert answer.citations[0].doc_id == "acme-annual-2024"
    assert answer.guardrails.confidence > 0.35
    assert answer.latency_ms > 0


def test_restricted_document_is_invisible_to_employee(service):
    answer = service.query("What is the approved budget for Project Bluebird?", Role.EMPLOYEE)
    assert answer.guardrails.refused
    assert "bluebird" not in answer.answer.lower()
    assert all(result.chunk.doc_id != "finance-close-checklist" for result in answer.retrieved)
    assert not answer.citations


def test_finance_role_can_read_the_same_document(service):
    answer = service.query("What is the approved budget for Project Bluebird?", Role.FINANCE)
    assert not answer.guardrails.refused
    assert "4.2 million" in answer.answer
    assert any(result.chunk.doc_id == "finance-close-checklist" for result in answer.retrieved)


def test_hr_document_is_available_to_hr_but_not_employee(service):
    question = "What is the base salary range for Band 7 senior engineers?"
    hr_answer = service.query(question, Role.HR)
    employee_answer = service.query(question, Role.EMPLOYEE)
    assert not hr_answer.guardrails.refused
    assert "142,000" in hr_answer.answer
    assert employee_answer.guardrails.refused


def test_out_of_corpus_question_is_refused(service):
    answer = service.query("What is the capital of France?", Role.EMPLOYEE)
    assert answer.guardrails.refused
    assert answer.answer.startswith("I could not find")


def test_stream_emits_retrieval_tokens_and_final(service):
    events = list(service.stream("What is the minimum password length?", Role.EMPLOYEE))
    assert events[0]["event"] == "retrieval"
    assert events[0]["chunks"]
    assert any(event["event"] == "token" for event in events)
    assert events[-1]["event"] == "final"
    assert "16" in events[-1]["answer"]["answer"]


def test_system_info_reports_index_state(service):
    info = service.system_info()
    assert info["documents"] == 12
    assert info["chunks"] > 0
    assert info["embedding_provider"]
    assert info["confidence_threshold"] == service.settings.confidence_threshold


def test_documents_for_role_are_filtered(service):
    employee_ids = {doc.doc_id for doc in service.documents_for(Role.EMPLOYEE)}
    admin_ids = {doc.doc_id for doc in service.documents_for(Role.ADMIN)}
    assert "board-minutes-q3-2024" in admin_ids
    assert "board-minutes-q3-2024" not in employee_ids
    assert employee_ids < admin_ids

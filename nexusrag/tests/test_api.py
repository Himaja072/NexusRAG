import pytest
from fastapi.testclient import TestClient

from nexusrag.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def token_for(client, username: str, password: str) -> str:
    response = client.post("/auth/token", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


@pytest.fixture(scope="module")
def employee_token(client):
    return token_for(client, "alice", "employee-demo")


@pytest.fixture(scope="module")
def admin_token(client):
    return token_for(client, "admin", "admin-demo")


def test_health(client):
    payload = client.get("/health").json()
    assert payload["status"] == "ok"
    assert payload["documents"] == 12


def test_login_rejects_bad_password(client):
    response = client.post("/auth/token", json={"username": "alice", "password": "nope"})
    assert response.status_code == 401


def test_query_requires_token(client):
    response = client.post("/query", json={"question": "hello", "role": "employee"})
    assert response.status_code == 401


def test_query_answers_for_employee(client, employee_token):
    response = client.post(
        "/query",
        headers={"Authorization": f"Bearer {employee_token}"},
        json={"question": "What was Acme's total revenue in 2024?", "role": "employee"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert "482.3" in payload["answer"]
    assert payload["citations"]


def test_query_blocks_role_escalation(client, employee_token):
    response = client.post(
        "/query",
        headers={"Authorization": f"Bearer {employee_token}"},
        json={"question": "What did the board decide about Project Orchid?", "role": "admin"},
    )
    assert response.status_code == 403


def test_restricted_answer_is_refused_for_employee(client, employee_token):
    response = client.post(
        "/query",
        headers={"Authorization": f"Bearer {employee_token}"},
        json={"question": "What is the approved budget for Project Bluebird?", "role": "employee"},
    )
    payload = response.json()
    assert payload["guardrails"]["refused"]
    assert "bluebird" not in payload["answer"].lower()


def test_document_listing_is_role_filtered(client, employee_token, admin_token):
    employee_docs = client.get("/documents", headers={"Authorization": f"Bearer {employee_token}"}).json()
    admin_docs = client.get("/documents", headers={"Authorization": f"Bearer {admin_token}"}).json()
    employee_ids = {doc["doc_id"] for doc in employee_docs}
    admin_ids = {doc["doc_id"] for doc in admin_docs}
    assert "hr-policy-2024" not in employee_ids
    assert "hr-policy-2024" in admin_ids
    assert len(admin_ids) == 12


def test_chunks_of_restricted_document_are_hidden(client, employee_token):
    response = client.get(
        "/documents/board-minutes-q3-2024/chunks",
        headers={"Authorization": f"Bearer {employee_token}"},
    )
    assert response.status_code == 404


def test_stream_endpoint_emits_sse(client, employee_token):
    with client.stream(
        "POST",
        "/query/stream",
        headers={"Authorization": f"Bearer {employee_token}"},
        json={"question": "How often must passwords be rotated?", "role": "employee"},
    ) as response:
        body = "".join(chunk for chunk in response.iter_text())
    assert "data: " in body
    assert '"event": "final"' in body


def test_eval_endpoints_require_admin(client, employee_token):
    assert client.get("/eval/detail", headers={"Authorization": f"Bearer {employee_token}"}).status_code == 403
    assert client.post("/eval/run", headers={"Authorization": f"Bearer {employee_token}"}).status_code == 403
    assert client.post("/security/run", headers={"Authorization": f"Bearer {employee_token}"}).status_code == 403


def test_access_matrix_endpoint(client, employee_token):
    rows = client.get("/access/matrix", headers={"Authorization": f"Bearer {employee_token}"}).json()
    assert len(rows) == 15
    for row in rows:
        assert "roles" in row

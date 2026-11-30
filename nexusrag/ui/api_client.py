"""Thin HTTP client for the NexusRAG API, used by the Streamlit UI."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator

import httpx

API_URL = os.getenv("NEXUSRAG_API_URL", "http://localhost:12001").rstrip("/")
TIMEOUT = httpx.Timeout(120.0, connect=10.0)


class APIError(RuntimeError):
    pass


def _headers(token: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def health() -> dict:
    with httpx.Client(timeout=TIMEOUT) as client:
        response = client.get(f"{API_URL}/health")
        response.raise_for_status()
        return response.json()


def login(username: str, password: str) -> dict:
    with httpx.Client(timeout=TIMEOUT) as client:
        response = client.post(f"{API_URL}/auth/token", json={"username": username, "password": password})
        if response.status_code != 200:
            raise APIError(response.json().get("detail", "login failed"))
        return response.json()


def get(path: str, token: str, **params) -> object:
    with httpx.Client(timeout=TIMEOUT) as client:
        response = client.get(f"{API_URL}{path}", headers=_headers(token), params=params)
        if response.status_code >= 400:
            raise APIError(f"{response.status_code}: {response.text[:300]}")
        return response.json()


def post(path: str, token: str, payload: dict | None = None, **params) -> object:
    with httpx.Client(timeout=TIMEOUT) as client:
        response = client.post(
            f"{API_URL}{path}", headers=_headers(token), json=payload or {}, params=params
        )
        if response.status_code >= 400:
            raise APIError(f"{response.status_code}: {response.text[:300]}")
        return response.json()


def stream_query(token: str, question: str, role: str, top_k: int, use_rewrite: bool) -> Iterator[dict]:
    payload = {"question": question, "role": role, "top_k": top_k, "use_rewrite": use_rewrite}
    with httpx.Client(timeout=TIMEOUT) as client:
        with client.stream(
            "POST", f"{API_URL}/query/stream", headers=_headers(token), json=payload
        ) as response:
            if response.status_code >= 400:
                raise APIError(response.read().decode()[:300])
            for line in response.iter_lines():
                if line.startswith("data: "):
                    yield json.loads(line[6:])

"""LLM providers: OpenAI-compatible HTTP client (OpenAI, Ollama, vLLM, ...).

``offline`` mode is handled by :mod:`nexusrag.generation.answer`: the extractive
synthesiser needs no model at all, so the whole platform runs without an API key.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass

import httpx

log = logging.getLogger(__name__)


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


def estimate_tokens(text: str) -> int:
    """Cheap, deterministic token estimate (~4 chars per token)."""
    return max(1, len(text) // 4)


class OpenAICompatibleLLM:
    """Minimal client for the /chat/completions protocol."""

    def __init__(self, *, base_url: str, api_key: str | None, model: str, temperature: float = 0.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.name = f"openai-compatible:{model}"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _payload(self, prompt: str, system: str | None, max_tokens: int, stream: bool) -> dict:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }

    def complete(self, prompt: str, *, system: str | None = None, max_tokens: int = 700) -> LLMResult:
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers=self._headers(),
            json=self._payload(prompt, system, max_tokens, stream=False),
            timeout=90.0,
        )
        response.raise_for_status()
        data = response.json()
        text = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage") or {}
        return LLMResult(
            text=text.strip(),
            prompt_tokens=int(usage.get("prompt_tokens") or estimate_tokens(prompt)),
            completion_tokens=int(usage.get("completion_tokens") or estimate_tokens(text)),
        )

    def stream(self, prompt: str, *, system: str | None = None, max_tokens: int = 700) -> Iterator[str]:
        """Token-ish streaming.

        The transport is a single request; the answer is replayed in small
        chunks so the UI renders progressively without SSE parsing fragility.
        """
        result = self.complete(prompt, system=system, max_tokens=max_tokens)
        words = result.text.split(" ")
        for index, word in enumerate(words):
            yield word if index == len(words) - 1 else word + " "


def get_llm(settings):
    provider = (settings.llm_provider or "offline").lower()
    if provider == "offline":
        return None
    if provider == "openai":
        if not settings.openai_api_key:
            log.warning("NEXUSRAG_OPENAI_API_KEY not set; falling back to offline mode")
            return None
        return OpenAICompatibleLLM(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model=settings.llm_model,
            temperature=settings.temperature,
        )
    if provider == "ollama":
        return OpenAICompatibleLLM(
            base_url=settings.ollama_base_url,
            api_key="ollama",
            model=settings.ollama_model,
            temperature=settings.temperature,
        )
    raise ValueError(f"Unknown LLM provider: {provider}")


def cost_usd(settings, prompt_tokens: int, completion_tokens: int) -> float:
    return round(
        prompt_tokens / 1_000_000 * settings.prompt_price_per_mtok
        + completion_tokens / 1_000_000 * settings.completion_price_per_mtok,
        8,
    )

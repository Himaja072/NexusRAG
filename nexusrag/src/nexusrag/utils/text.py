"""Tokenisation and sentence utilities shared by retrieval, eval and guardrails.

Kept dependency-free so the lexical stack (BM25, RRF, faithfulness checks) runs
anywhere, including a bare container with no model downloads.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._\-/][A-Za-z0-9]+)*")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WS_RE = re.compile(r"[ \t\r\f\v]+")

STOPWORDS = frozenset(
    """a an and are as at be been being but by can could did do does doing for from had has have
    having he her here hers him his how i if in into is it its itself may me might more most must my
    no nor not of off on once only or other our out over own same she should so some such than that
    the their theirs them then there these they this those through to too under until up very was we
    were what when where which while who whom why will with would you your yours
    minimum maximum many much long often quickly currently exactly approximately usually typically
    currently also according available document documents tell please give""".split()
)


def normalize_whitespace(text: str) -> str:
    return _WS_RE.sub(" ", text.replace("\u00a0", " ")).strip()


def stem(word: str) -> str:
    """Light, deterministic suffix stripping (not full Porter, but stable)."""
    w = word.lower()
    if len(w) <= 3:
        return w
    for suffix, repl in (
        ("ies", "y"),
        ("sses", "ss"),
        ("ness", ""),
        ("ments", ""),
        ("ment", ""),
        ("ingly", ""),
        ("edly", ""),
        ("ing", ""),
        ("ed", ""),
        ("ly", ""),
        ("s", ""),
    ):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            if suffix == "s" and w.endswith(("ss", "us", "is")):
                return w
            return w[: len(w) - len(suffix)] + repl
    return w


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    tokens = []
    for raw in _TOKEN_RE.findall(text):
        low = raw.lower()
        if remove_stopwords and low in STOPWORDS:
            continue
        if len(low) == 1 and not low.isdigit():
            continue
        tokens.append(stem(low))
    return tokens


def content_terms(text: str) -> set[str]:
    return set(tokenize(text))


@dataclass(frozen=True)
class Sentence:
    text: str
    start: int
    end: int


def split_sentences(text: str) -> list[Sentence]:
    """Split into sentences while keeping character offsets into ``text``."""
    sentences: list[Sentence] = []
    cursor = 0
    for match in _SENT_RE.finditer(text):
        end = match.start()
        piece = text[cursor:end]
        if piece.strip():
            lead = len(piece) - len(piece.lstrip())
            sentences.append(Sentence(piece.strip(), cursor + lead, end))
        cursor = match.end()
    tail = text[cursor:]
    if tail.strip():
        lead = len(tail) - len(tail.lstrip())
        sentences.append(Sentence(tail.strip(), cursor + lead, len(text)))
    if not sentences and text.strip():
        lead = len(text) - len(text.lstrip())
        sentences.append(Sentence(text.strip(), lead, len(text)))
    return sentences


def coverage(query_terms: set[str], text: str) -> float:
    """Fraction of query terms that appear in ``text`` (0..1)."""
    if not query_terms:
        return 0.0
    return len(query_terms & content_terms(text)) / len(query_terms)


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    return (cut[:space] if space > limit * 0.6 else cut).rstrip() + "..."

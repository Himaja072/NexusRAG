"""Query rewriting: LLM-backed when available, deterministic otherwise."""

from __future__ import annotations

import json
import logging
import re

from nexusrag.generation.llm import get_llm
from nexusrag.utils.text import STOPWORDS, content_terms, normalize_whitespace

log = logging.getLogger(__name__)

FILLERS = (
    "can you tell me",
    "could you tell me",
    "i would like to know",
    "i want to know",
    "please tell me",
    "please explain",
    "do you know",
    "i was wondering",
    "help me understand",
    "what is the deal with",
)

# Small domain lexicon: enough to demonstrate measurable recall gains on the
# corpus without a model call. Extend per deployment.
SYNONYMS = {
    "pto": "paid time off vacation leave",
    "vacation": "paid time off pto annual leave",
    "401k": "retirement savings plan 401(k) match",
    "bonus": "incentive compensation bonus payout",
    "salary": "compensation base pay salary band",
    "raise": "merit increase compensation adjustment",
    "revenue": "revenue net sales total income",
    "profit": "net income operating profit margin",
    "headcount": "headcount employees full time equivalent",
    "layoff": "reduction in force layoff severance",
    "vpn": "virtual private network remote access vpn",
    "mfa": "multi factor authentication mfa two factor",
    "password": "password credential passphrase",
    "laptop": "laptop device hardware provisioning",
    "phishing": "phishing suspicious email social engineering",
    "incident": "incident response security incident breach",
    "sick": "sick leave illness absence",
    "parental": "parental leave maternity paternity adoption",
    "expense": "expense reimbursement travel expense",
    "invoice": "invoice payment terms accounts payable",
    "audit": "audit auditor internal controls",
    "board": "board of directors board meeting minutes",
    "acquisition": "acquisition merger deal",
}

_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")


class QueryRewriter:
    def __init__(self, settings):
        self.settings = settings
        self.llm = get_llm(settings)

    def rewrite(self, question: str) -> dict:
        if self.llm is not None:
            try:
                return self._llm_rewrite(question)
            except Exception as exc:  # pragma: no cover - network dependent
                log.warning("LLM rewrite failed, using heuristic: %s", exc)
        return self._heuristic(question)

    # -- heuristic ------------------------------------------------------
    def _heuristic(self, question: str) -> dict:
        cleaned = normalize_whitespace(question)
        lowered = cleaned.lower()
        for filler in FILLERS:
            lowered = lowered.replace(filler, " ")
        lowered = re.sub(r"\s+", " ", lowered).strip(" ?!.")

        expansions: list[str] = []
        for term in content_terms(cleaned):
            expansion = SYNONYMS.get(term)
            if expansion:
                expansions.append(expansion)
        for acronym in _ACRONYM_RE.findall(cleaned):
            expansion = SYNONYMS.get(acronym.lower())
            if expansion:
                expansions.append(expansion)

        rewritten = lowered
        if expansions:
            rewritten = f"{lowered} {' '.join(expansions)}"
        rewritten = normalize_whitespace(rewritten)

        sub_queries = self._sub_queries(cleaned)
        return {
            "rewritten": rewritten or cleaned,
            "sub_queries": sub_queries,
            "expansions": expansions,
            "method": "heuristic",
        }

    @staticmethod
    def _sub_queries(question: str) -> list[str]:
        parts = re.split(r";|\?|,\s*(?:and|also)\s+|\s+and\s+(?=(?:what|how|when|who|where|why)\b)", question)
        parts = [p.strip(" .?") for p in parts if len(p.strip()) > 3]
        if len(parts) <= 1:
            return []
        # Drop stopword-only fragments and cap at three sub-queries.
        return [p for p in parts if content_terms(p) - STOPWORDS][:3]

    # -- LLM ------------------------------------------------------------
    def _llm_rewrite(self, question: str) -> dict:
        system = (
            "You rewrite search queries for an enterprise document search engine. "
            "Return STRICT JSON with keys 'rewritten' (a single keyword-rich query) and "
            "'sub_queries' (a list of at most 3 focused queries). Never answer the question."
        )
        result = self.llm.complete(f"Question: {question}", system=system, max_tokens=200)
        payload = _extract_json(result.text)
        rewritten = str(payload.get("rewritten") or question).strip()
        sub_queries = [str(q).strip() for q in payload.get("sub_queries") or [] if str(q).strip()][:3]
        return {
            "rewritten": rewritten,
            "sub_queries": sub_queries,
            "expansions": [],
            "method": "llm",
        }


def _extract_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in rewrite response")
    return json.loads(text[start : end + 1])

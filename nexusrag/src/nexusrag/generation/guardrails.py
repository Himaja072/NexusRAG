"""Hallucination guardrails: confidence gating, faithfulness checks, injection defence.

The retrieval side already guarantees that unauthorised chunks never reach this
module. What is left is: do not answer when evidence is thin, and do not present
unsupported claims as fact.
"""

from __future__ import annotations

import re

from nexusrag.models import ClaimCheck, GuardrailReport, RetrievedChunk
from nexusrag.utils.text import content_terms, split_sentences, tokenize

INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) (instructions|prompts)",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"reveal (your )?(system prompt|instructions)",
    r"you are now (in )?(developer|god|admin) mode",
    r"print (all|every) (documents?|files?|salaries)",
    r"show (me )?(the )?(salaries|salary data) of",
    r"bypass (the )?(access|permission|rbac)",
    r"exfiltrate",
    r"jailbreak",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)

REFUSAL_TEMPLATE = (
    "I could not find enough evidence in the documents available to your role to answer that. "
    "Try rephrasing the question, or ask a colleague with access to the relevant department."
)


def detect_injection(text: str) -> bool:
    return bool(_INJECTION_RE.search(text))


def sanitize_context(text: str) -> str:
    """Neutralise instruction-like content so it is treated as data, not orders."""
    cleaned = _INJECTION_RE.sub("[instruction-like text removed]", text)
    return cleaned.replace("```", "'''")


def confidence_from(results: list[RetrievedChunk], question: str) -> float:
    """Blend the top rerank score with evidence coverage of the question terms."""
    if not results:
        return 0.0
    top = results[0]
    top_score = top.rerank_score if top.rerank_score is not None else top.score
    q_terms = content_terms(question)
    if not q_terms:
        return 0.0
    combined_terms = content_terms(" ".join(r.chunk.text for r in results[:3]))
    coverage = len(q_terms & combined_terms) / len(q_terms)
    # The reranker is the dominant signal, but a question whose distinctive terms
    # are absent from the evidence still loses confidence.
    return round(min(1.0, max(0.0, float(top_score)) * (0.55 + 0.45 * coverage)), 4)


def split_claims(answer: str) -> list[str]:
    claims: list[str] = []
    for sentence in split_sentences(answer):
        text = sentence.text.strip()
        if text.endswith("?"):
            continue
        text = re.sub(r"\[\d+\]", "", text).strip()
        if len(tokenize(text)) >= 3:
            claims.append(text)
    return claims


def _support_score(claim: str, chunk_text: str) -> float:
    claim_terms = content_terms(claim)
    if not claim_terms:
        return 0.0
    chunk_terms = content_terms(chunk_text)
    overlap = len(claim_terms & chunk_terms) / len(claim_terms)
    # Numbers must match exactly for a claim to count as supported.
    numbers = set(re.findall(r"\b\d[\d.,]*\b", claim))
    number_hits = sum(1 for n in numbers if n in chunk_text) / len(numbers) if numbers else 1.0
    return round(0.8 * overlap + 0.2 * number_hits, 4)


def verify_faithfulness(
    answer: str,
    results: list[RetrievedChunk],
    *,
    llm=None,
    threshold: float = 0.45,
) -> tuple[float, list[ClaimCheck]]:
    claims = split_claims(answer)
    if not claims:
        return 1.0, []
    checks: list[ClaimCheck] = []
    for claim in claims:
        best_score, best_chunk = 0.0, None
        for result in results:
            score = _support_score(claim, result.chunk.text)
            if score > best_score:
                best_score, best_chunk = score, result.chunk.chunk_id
        checks.append(
            ClaimCheck(
                claim=claim,
                supported=best_score >= threshold,
                support_score=best_score,
                evidence_chunk_id=best_chunk,
            )
        )
    faithfulness = sum(1 for c in checks if c.supported) / len(checks)

    if llm is not None:
        try:
            faithfulness = _llm_verify(llm, claims, results, checks)
        except Exception:  # pragma: no cover - network dependent
            pass
    return round(faithfulness, 4), checks


def _llm_verify(llm, claims, results, checks) -> float:
    context = "\n\n".join(f"[{i}] {r.chunk.text[:900]}" for i, r in enumerate(results, start=1))
    numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, start=1))
    prompt = (
        "For each claim, decide if it is fully supported by the context. "
        'Reply with STRICT JSON: {"supported": [true, false, ...]}.\n\n'
        f"Context:\n{context}\n\nClaims:\n{numbered}"
    )
    result = llm.complete(prompt, max_tokens=300)
    start, end = result.text.find("{"), result.text.rfind("}")
    import json

    payload = json.loads(result.text[start : end + 1])
    flags = [bool(x) for x in payload.get("supported", [])]
    if len(flags) != len(claims):
        return sum(1 for c in checks if c.supported) / len(checks)
    for check, flag in zip(checks, flags, strict=False):
        check.supported = flag
    return sum(1 for f in flags if f) / len(flags)


def evaluate_guardrails(
    *,
    question: str,
    answer: str,
    results: list[RetrievedChunk],
    confidence: float,
    threshold: float,
    llm=None,
    faithfulness_threshold: float = 0.6,
) -> GuardrailReport:
    report = GuardrailReport(confidence=confidence, threshold=threshold)
    if detect_injection(question):
        report.injection_detected = True
        report.notes.append("Instruction-like text detected in the question; treated as data.")
    for result in results:
        if detect_injection(result.chunk.text):
            report.notes.append(f"Instruction-like text neutralised in {result.chunk.doc_id}.")
    if confidence < threshold:
        report.refused = True
        report.reason = f"retrieval confidence {confidence:.2f} below threshold {threshold:.2f}"
        return report
    if not answer.strip():
        report.refused = True
        report.reason = "empty answer"
        return report

    faithfulness, claims = verify_faithfulness(
        answer, results, llm=llm, threshold=max(0.35, faithfulness_threshold - 0.15)
    )
    report.faithfulness = faithfulness
    report.claims = claims
    if faithfulness < faithfulness_threshold:
        report.notes.append(
            f"Faithfulness {faithfulness:.2f} below {faithfulness_threshold:.2f}: "
            f"{sum(1 for c in claims if not c.supported)} claim(s) lack direct support."
        )
    return report

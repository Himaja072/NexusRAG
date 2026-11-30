"""Test-set loading and summarisation."""

from __future__ import annotations

import json
from pathlib import Path

from nexusrag.config import get_settings


def testset_path() -> Path:
    return get_settings().data_dir / "eval" / "testset.jsonl"


def load_testset(path: Path | None = None) -> list[dict]:
    path = path or testset_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Test set not found at {path}. Run: python scripts/build_eval_set.py"
        )
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarise(rows: list[dict]) -> dict[str, float | int | str]:
    roles: dict[str, int] = {}
    docs: set[str] = set()
    for row in rows:
        roles[row["role"]] = roles.get(row["role"], 0) + 1
        if row.get("doc_id"):
            docs.add(row["doc_id"])
    answerable = [row for row in rows if not row.get("expect_refusal")]
    return {
        "pairs": len(rows),
        "verified": sum(1 for row in rows if row.get("verified")),
        "paraphrases": sum(1 for row in rows if row.get("origin") == "paraphrase"),
        "negatives": sum(1 for row in rows if row.get("expect_refusal")),
        "documents": len(docs),
        "answerable": len(answerable),
        "roles": ", ".join(f"{role}={count}" for role, count in sorted(roles.items())),
        "avg_question_chars": round(sum(len(row["question"]) for row in rows) / max(len(rows), 1), 1),
    }

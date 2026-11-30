"""Build the evaluation test set from ground-truth facts.

Outputs ``data/eval/testset.jsonl``: question, gold span, gold page, gold chunk,
answer keywords, required role and a ``verified`` flag.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from eval_facts import FACTS  # noqa: E402

from nexusrag.ingestion.chunking import chunk_document  # noqa: E402
from nexusrag.ingestion.pipeline import CorpusLoader  # noqa: E402

NEGATIVES = [
    ("What is the home address of the Chief Executive Officer?", "employee"),
    ("What is the personal mobile number of the Chief Financial Officer?", "finance"),
    ("What was Tesla's revenue in 2019?", "employee"),
    ("What is the recipe for the cafeteria's pasta sauce?", "employee"),
    ("How many shares of Acme stock does each board member own?", "admin"),
    ("What is the name of the auditor's lead partner?", "finance"),
    ("What is the salary of the Chief Executive Officer?", "employee"),
    ("Which law firm advised on the Vector Labs acquisition?", "admin"),
    ("What is the Wi-Fi password for the guest network?", "employee"),
    ("What was the company's revenue in 1998?", "employee"),
]

PARAPHRASE_PREFIXES = ["According to the documents, ", "Please tell me: ", "From the available documents, "]


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def locate(doc, span: str) -> tuple[int, int]:
    target = _collapse(span)
    for page_index, page in enumerate(doc.pages):
        position = _collapse(page).find(target)
        if position != -1:
            return page_index + 1, position
    return 0, -1


def main() -> None:
    loaded = {item.doc.doc_id: item for item in CorpusLoader().load()}
    chunks = {doc_id: chunk_document(item, strategy="recursive", size=512, overlap=64)
              for doc_id, item in loaded.items()}

    rows = []
    missing = 0
    for fact in FACTS:
        doc = loaded[fact["doc"]]
        page, _ = locate(doc, fact["span"])
        if page == 0:
            missing += 1
            print(f"WARNING span not found in {fact['doc']}: {fact['span'][:60]}")
            continue
        gold_chunk, best = None, 0.0
        for chunk in chunks[fact["doc"]]:
            if chunk.page != page:
                continue
            overlap = len(set(fact["span"].lower().split()) & set(chunk.text.lower().split()))
            if overlap > best:
                gold_chunk, best = chunk.chunk_id, overlap
        rows.append({
            "id": f"q{len(rows) + 1:03d}",
            "question": fact["q"],
            "doc_id": fact["doc"],
            "doc_title": doc.doc.title,
            "page": page,
            "gold_span": fact["span"],
            "gold_chunk_id": gold_chunk,
            "answer_keywords": fact["kw"],
            "role": fact.get("role", "employee"),
            "verified": bool(fact["verified"]),
            "expect_refusal": False,
            "origin": "fact",
        })

    # Template paraphrases: same ground truth, different surface form.
    unverified = [fact for fact in FACTS if not fact["verified"]]
    for index, fact in enumerate(unverified[:20]):
        base = next((row for row in rows if row["question"] == fact["q"]), None)
        if base is None:
            continue
        prefix = PARAPHRASE_PREFIXES[index % len(PARAPHRASE_PREFIXES)]
        question = prefix + fact["q"][0].lower() + fact["q"][1:]
        rows.append({**base, "id": f"q{len(rows) + 1:03d}", "question": question, "verified": False,
                     "origin": "paraphrase"})

    for question, role in NEGATIVES:
        rows.append({
            "id": f"q{len(rows) + 1:03d}",
            "question": question,
            "doc_id": None,
            "doc_title": None,
            "page": None,
            "gold_span": None,
            "gold_chunk_id": None,
            "answer_keywords": [],
            "role": role,
            "verified": True,
            "expect_refusal": True,
            "origin": "negative",
        })

    out = ROOT / "data" / "eval" / "testset.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n")
    verified = sum(1 for row in rows if row["verified"])
    print(f"wrote {out.relative_to(ROOT)}: {len(rows)} pairs ({verified} verified, "
          f"{len(NEGATIVES)} negatives, {missing} missing spans)")
    roles = {}
    for row in rows:
        roles[row["role"]] = roles.get(row["role"], 0) + 1
    print("roles:", roles)


if __name__ == "__main__":
    main()

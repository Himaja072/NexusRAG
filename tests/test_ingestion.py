from pathlib import Path

import pytest

from nexusrag.ingestion.loaders import load_document
from nexusrag.ingestion.pipeline import CorpusLoader


def test_corpus_loads_every_document(corpus):
    assert len(corpus) == 12
    ids = {item.doc.doc_id for item in corpus}
    assert "acme-annual-2024" in ids
    assert "headcount-plan-2025" in ids


def test_metadata_is_attached(corpus):
    acme = next(item.doc for item in corpus if item.doc.doc_id == "acme-annual-2024")
    assert acme.department.value == "company"
    assert acme.classification.value == "public"
    assert acme.doc_date is not None
    assert acme.pages == 6
    assert "revenue" in acme.text.lower()


def test_titles_and_headings_are_stripped_from_body_text(corpus):
    acme = next(item.doc for item in corpus if item.doc.doc_id == "acme-annual-2024")
    assert not acme.text.startswith("Acme Corporation Annual Report")
    assert "Financial Highlights" not in acme.text


def test_scanned_pdf_goes_through_ocr(corpus):
    memo = next(item.doc for item in corpus if item.doc.doc_id == "facilities-badge-memo")
    assert memo.ocr_used
    assert "replacement fee" in memo.text.lower()


def test_table_document_is_parsed_as_rows(corpus):
    plan = next(item.doc for item in corpus if item.doc.doc_id == "headcount-plan-2025")
    assert "CC-4100" in plan.text
    assert plan.source_type == "csv"


def test_missing_file_raises(tmp_path: Path):
    meta = {"department": "company", "classification": "public"}
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "nope.txt", meta)


def test_manifest_drives_metadata(tmp_path: Path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "note.txt").write_text("Quarterly revenue grew by nine percent in the region.")
    import json

    (corpus_dir / "manifest.json").write_text(
        json.dumps(
            [
                {
                    "file": "note.txt",
                    "doc_id": "note",
                    "title": "Note",
                    "department": "finance",
                    "classification": "confidential",
                    "doc_date": "2024-05-01",
                }
            ]
        )
    )
    loaded = CorpusLoader(corpus_dir=corpus_dir).load()
    assert len(loaded) == 1
    assert loaded[0].doc.doc_id == "note"
    assert [role.value for role in loaded[0].doc.allowed_roles] == ["admin", "finance"]

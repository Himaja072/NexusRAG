"""Document loaders: PDF (with OCR fallback), DOCX, TXT/MD and CSV tables."""

from __future__ import annotations

import csv
import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from nexusrag.models import Classification, Department, Document, Role
from nexusrag.rbac import allowed_roles_for
from nexusrag.utils.text import normalize_whitespace

log = logging.getLogger(__name__)

MIN_TEXT_PER_PAGE = 60  # below this we assume a scanned page and try OCR


@dataclass
class LoadedDocument:
    doc: Document
    pages: list[str] = field(default_factory=list)


def _read_pdf(path: Path) -> tuple[list[str], bool]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[str] = []
    ocr_used = False
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:  # pragma: no cover - malformed page
            text = ""
        if len(normalize_whitespace(text)) < MIN_TEXT_PER_PAGE:
            ocr_text = _ocr_page(path, len(pages))
            if ocr_text:
                text = ocr_text
                ocr_used = True
        # pypdf emits a newline per rendered line; flatten so sentences survive.
        pages.append(normalize_whitespace(text.replace("\n", " ")))
    return pages, ocr_used


def _ocr_page(path: Path, page_index: int) -> str:
    """Render one page with PyMuPDF and OCR it with RapidOCR, if installed."""
    try:
        import pymupdf as fitz  # PyMuPDF
    except Exception:
        log.info("OCR backend unavailable; page %s of %s left empty", page_index + 1, path.name)
        return ""
    try:
        doc = fitz.open(str(path))
        page = doc.load_page(page_index)
        pix = page.get_pixmap(dpi=200)
        image = pix.tobytes("png")
        engine = _ocr_engine()
        result, _ = engine(image)
        doc.close()
        if not result:
            return ""
        return normalize_whitespace(" ".join(line[1] for line in result))
    except Exception as exc:  # pragma: no cover - OCR is best effort
        log.warning("OCR failed for %s page %s: %s", path.name, page_index + 1, exc)
        return ""


_OCR_ENGINE = None


def _ocr_engine():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _read_docx(path: Path) -> list[str]:
    import docx

    document = docx.Document(str(path))
    lines: list[str] = []
    for para in document.paragraphs:
        if para.text.strip():
            style = (para.style.name or "").lower()
            prefix = "## " if "heading" in style else ""
            lines.append(prefix + para.text.strip())
    for table in document.tables:
        rows = []
        for row in table.rows:
            rows.append(" | ".join(cell.text.strip() for cell in row.cells))
        if rows:
            lines.append("\n".join(rows))
    return ["\n\n".join(lines)] if lines else [""]


def _read_text(path: Path) -> list[str]:
    return [normalize_whitespace(path.read_text(encoding="utf-8", errors="ignore"))]


def _read_csv(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(raw))
    rows = list(reader)
    if not rows:
        return [raw]
    header = list(rows[0].keys())
    lines = ["Table with columns: " + ", ".join(header) + "."]
    for row in rows:
        cells = [f"{key} = {row[key]}" for key in header if row.get(key)]
        lines.append("; ".join(cells) + ".")
    return ["\n".join(lines)]


def _strip_structure(page: str, title: str, headings: list[str]) -> str:
    """Remove repeated titles, section headings and their decoration."""
    lowered = {heading.lower() for heading in headings}
    kept = []
    for line in page.split("\n"):
        core = line.strip().strip("-#=* ").strip().lower()
        if core in lowered or not line.strip("-#=* \t"):
            continue
        kept.append(line)
    text = "\n".join(kept)
    if text.lower().startswith(title.lower()):
        text = text[len(title):]
    for heading in headings:
        text = re.sub(rf"(?<![\w-]){re.escape(heading)}(?![\w-])", " ", text)
    return normalize_whitespace(text)


READERS = {
    ".pdf": _read_pdf,
    ".docx": _read_docx,
    ".txt": _read_text,
    ".md": _read_text,
    ".csv": _read_csv,
}


def load_document(path: Path, meta: dict) -> LoadedDocument:
    suffix = path.suffix.lower()
    if suffix not in READERS:
        raise ValueError(f"Unsupported document type: {suffix}")
    department = Department(meta["department"])
    classification = Classification(meta["classification"])
    ocr_used = False
    if suffix == ".pdf":
        pages, ocr_used = _read_pdf(path)
    else:
        pages = READERS[suffix](path)

    pages = [p for p in pages if p.strip()] or [""]
    title = meta.get("title") or path.stem
    headings = [h for h in (meta.get("headings") or []) if h]
    pages = [_strip_structure(page, title, headings) for page in pages]
    doc = Document(
        doc_id=meta.get("doc_id") or path.stem,
        title=meta.get("title") or path.stem.replace("_", " ").title(),
        department=department,
        classification=classification,
        allowed_roles=[Role(r) for r in meta.get("allowed_roles") or allowed_roles_for(department, classification)],
        doc_date=meta.get("doc_date"),
        source_path=str(path),
        source_type=suffix.lstrip("."),
        pages=len(pages),
        ocr_used=ocr_used,
        text="\n\n".join(pages),
        metadata={k: str(v) for k, v in meta.items() if k not in {"allowed_roles"}},
    )
    return LoadedDocument(doc=doc, pages=pages)

"""Generate the demo corpus (PDF, DOCX, TXT, MD, CSV, and one scanned PDF).

Run ``python scripts/build_corpus.py`` to regenerate ``data/corpus``.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from corpus_content import DOCS  # noqa: E402

CORPUS = ROOT / "data" / "corpus"


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Title"], fontSize=20, spaceAfter=18),
        "heading": ParagraphStyle("h", parent=base["Heading2"], fontSize=14, spaceBefore=8, spaceAfter=10),
        "body": ParagraphStyle("b", parent=base["BodyText"], fontSize=10.5, leading=15, spaceAfter=9),
        "mono": ParagraphStyle("m", parent=base["BodyText"], fontName="Courier", fontSize=8.5, leading=11),
    }


def _footer(canvas, doc, title: str) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.drawString(2 * cm, 1.2 * cm, title[:80])
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(doc: dict, path: Path) -> None:
    styles = _styles()
    story = [Paragraph(doc["title"], styles["title"]), Spacer(1, 6)]
    for index, (heading, paragraphs) in enumerate(doc["sections"]):
        if index:
            story.append(PageBreak())
        story.append(Paragraph(heading, styles["heading"]))
        for paragraph in paragraphs:
            story.append(Paragraph(paragraph, styles["body"]))
    template = SimpleDocTemplate(
        str(path), pagesize=A4, title=doc["title"], author="NexusRAG demo corpus",
        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
    )
    template.build(story)


def load_font(size: int):
    """DejaVu is not present in every base image; fall back to Pillow's built-in font."""
    from PIL import ImageFont

    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def build_scanned_pdf(doc: dict, path: Path) -> None:
    """Render text to images and wrap them in a PDF with no text layer."""
    from PIL import Image, ImageDraw
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    width, height = 1654, 2339  # A4 at 200 dpi
    body_font = load_font(26)
    title_font = load_font(34)

    pages = []
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    y = 140
    draw.text((120, y), doc["title"], fill="black", font=title_font)
    y += 90

    def wrap(text: str) -> list[str]:
        lines, line = [], ""
        for word in text.split():
            candidate = f"{line} {word}".strip()
            if draw.textlength(candidate, font=body_font) > width - 240:
                lines.append(line)
                line = word
            else:
                line = candidate
        if line:
            lines.append(line)
        return lines

    for heading, paragraphs in doc["sections"]:
        blocks = [(heading, title_font)] + [(p, body_font) for p in paragraphs]
        for text, font in blocks:
            for line in wrap(text):
                if y > height - 140:
                    pages.append(image)
                    image = Image.new("RGB", (width, height), "white")
                    draw = ImageDraw.Draw(image)
                    y = 140
                draw.text((120, y), line, fill="black", font=font)
                y += int(font.size * 1.6)
            y += 30
    pages.append(image)

    pdf = canvas.Canvas(str(path), pagesize=A4)
    for page in pages:
        buffer = io.BytesIO()
        page.save(buffer, format="PNG")
        buffer.seek(0)
        pdf.drawImage(ImageReader(buffer), 0, 0, width=A4[0], height=A4[1])
        pdf.showPage()
    pdf.save()


def build_docx(doc: dict, path: Path) -> None:
    import docx

    document = docx.Document()
    document.add_heading(doc["title"], level=0)
    for index, (heading, paragraphs) in enumerate(doc["sections"]):
        if index:
            document.add_page_break()
        document.add_heading(heading, level=1)
        for paragraph in paragraphs:
            document.add_paragraph(paragraph)
    document.save(str(path))


def build_text(doc: dict, path: Path, markdown: bool = False) -> None:
    lines = [f"# {doc['title']}" if markdown else doc["title"].upper(), ""]
    for heading, paragraphs in doc["sections"]:
        lines.append(f"## {heading}" if markdown else f"-- {heading} --")
        lines.append("")
        lines.extend(paragraphs)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def build_csv(doc: dict, path: Path) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerows(doc["rows"])
    writer.writerow([])
    writer.writerow(["notes"])
    for _heading, paragraphs in doc["sections"]:
        for paragraph in paragraphs:
            writer.writerow([paragraph])
    path.write_text(buffer.getvalue(), encoding="utf-8")


def main() -> None:
    CORPUS.mkdir(parents=True, exist_ok=True)
    manifest = []
    for doc in DOCS:
        path = CORPUS / doc["file"]
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            if doc.get("scanned"):
                build_scanned_pdf(doc, path)
            else:
                build_pdf(doc, path)
        elif suffix == ".docx":
            build_docx(doc, path)
        elif suffix == ".csv":
            build_csv(doc, path)
        elif suffix == ".md":
            build_text(doc, path, markdown=True)
        else:
            build_text(doc, path)
        entry = {key: value for key, value in doc.items() if key not in {"sections", "rows", "scanned"}}
        entry["headings"] = [heading for heading, _ in doc.get("sections", [])]
        entry["ocr_expected"] = bool(doc.get("scanned"))
        manifest.append(entry)
        print(f"wrote {path.relative_to(ROOT)}")
    (CORPUS / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"manifest: {len(manifest)} documents")


if __name__ == "__main__":
    main()

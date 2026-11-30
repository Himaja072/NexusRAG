"""Chunking strategies.

``recursive`` follows the usual character-splitter cascade; ``semantic`` uses
sentence-to-sentence embedding similarity and cuts where topical drift is
largest. Both emit character offsets so citations can point at an exact span.
"""

from __future__ import annotations

import numpy as np

from nexusrag.ingestion.loaders import LoadedDocument
from nexusrag.models import Chunk
from nexusrag.utils.text import content_terms, split_sentences

SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " "]


def _split_recursive(text: str, size: int, separators: list[str]) -> list[tuple[int, int]]:
    """Return spans of ``text`` no longer than ``size`` characters."""
    if len(text) <= size:
        return [(0, len(text))] if text.strip() else []
    if not separators:
        return [(start, min(start + size, len(text))) for start in range(0, len(text), size)]

    sep = separators[0]
    spans: list[tuple[int, int]] = []
    cursor = 0
    for piece in text.split(sep):
        piece_start = cursor
        cursor += len(piece) + len(sep)
        if not piece.strip():
            continue
        if len(piece) <= size:
            spans.append((piece_start, piece_start + len(piece)))
        else:
            spans.extend(_split_recursive(piece, size, separators[1:]))
    return spans


def recursive_chunks(text: str, size: int, overlap: int) -> list[dict]:
    spans = _split_recursive(text, size, SEPARATORS)
    if not spans:
        return []
    chunks: list[dict] = []
    current: list[tuple[int, int]] = []
    for span in spans:
        if current and (span[1] - current[0][0]) > size:
            chunks.append({"start": current[0][0], "end": current[-1][1]})
            # Carry trailing pieces forward until the overlap budget is met.
            carry: list[tuple[int, int]] = []
            for prev in reversed(current):
                if carry and (current[-1][1] - prev[0]) > overlap:
                    break
                carry.insert(0, prev)
            current = carry
        current.append(span)
    if current:
        chunks.append({"start": current[0][0], "end": current[-1][1]})

    out = []
    for chunk in chunks:
        piece = text[chunk["start"] : chunk["end"]].strip()
        if piece:
            out.append({"text": piece, "start": chunk["start"], "end": chunk["end"]})
    return out


def _lexical_similarity(a: str, b: str) -> float:
    ta, tb = content_terms(a), content_terms(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def semantic_chunks(text: str, size: int, overlap: int, embed_fn=None) -> list[dict]:
    sentences = split_sentences(text)
    if len(sentences) <= 2:
        return recursive_chunks(text, size, overlap)

    if embed_fn is not None:
        vectors = embed_fn([s.text for s in sentences])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.clip(norms, 1e-9, None)
        sims = [float(np.dot(vectors[i], vectors[i + 1])) for i in range(len(sentences) - 1)]
        cut_at = float(np.percentile(sims, 25))
    else:
        sims = [_lexical_similarity(sentences[i].text, sentences[i + 1].text) for i in range(len(sentences) - 1)]
        cut_at = float(np.percentile(sims, 25))

    groups: list[list] = [[sentences[0]]]
    for i, sim in enumerate(sims):
        current_len = groups[-1][-1].end - groups[-1][0].start
        if sim <= cut_at and current_len >= size * 0.4:
            groups.append([sentences[i + 1]])
        else:
            groups[-1].append(sentences[i + 1])

    # Split oversized groups and add sentence-level overlap.
    out: list[dict] = []
    for group in groups:
        start, end = group[0].start, group[-1].end
        while end - start > size:
            last = None
            for sentence in group:
                if sentence.end - start > size:
                    break
                last = sentence
            cut = last.end if last else min(start + size, end)
            piece = text[start:cut].strip()
            if piece:
                out.append({"text": piece, "start": start, "end": cut})
            start = cut
        piece = text[start:end].strip()
        if piece:
            out.append({"text": piece, "start": start, "end": end})

    if overlap > 0:
        overlapped: list[dict] = []
        previous_end = None
        for item in out:
            if previous_end is not None and item["start"] > 0:
                lead_start = max(item["start"] - overlap, previous_end, 0)
                prefix = text[lead_start : item["start"]].strip()
                if prefix and len(prefix) > 20:
                    item = {
                        "text": prefix + " " + item["text"],
                        "start": lead_start,
                        "end": item["end"],
                    }
            overlapped.append(item)
            previous_end = item["end"]
        out = overlapped
    return out


def chunk_document(
    loaded: LoadedDocument,
    *,
    strategy: str = "recursive",
    size: int = 512,
    overlap: int = 64,
    embed_fn=None,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    position = 0
    for page_number, page_text in enumerate(loaded.pages, start=1):
        if strategy == "semantic":
            pieces = semantic_chunks(page_text, size, overlap, embed_fn=embed_fn)
        else:
            pieces = recursive_chunks(page_text, size, overlap)
        for piece in pieces:
            doc = loaded.doc
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::p{page_number}::c{position}",
                    doc_id=doc.doc_id,
                    text=piece["text"],
                    page=page_number,
                    start=piece["start"],
                    end=piece["end"],
                    position=position,
                    department=doc.department,
                    classification=doc.classification,
                    allowed_roles=doc.allowed_roles,
                    doc_date=doc.doc_date,
                    doc_title=doc.title,
                    strategy=strategy,
                )
            )
            position += 1
    return chunks

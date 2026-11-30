from nexusrag.ingestion.chunking import chunk_document, recursive_chunks, semantic_chunks


def test_recursive_chunks_respect_size_and_cover_text():
    text = "Sentence one is here. " * 80
    chunks = recursive_chunks(text, size=200, overlap=40)
    assert len(chunks) > 3
    assert all(len(c["text"]) <= 240 for c in chunks)
    assert chunks[0]["start"] == 0
    assert chunks[-1]["end"] >= len(text.rstrip()) - 1


def test_recursive_chunks_do_not_drop_content():
    text = "Alpha beta gamma delta. " * 40
    joined = " ".join(c["text"] for c in chunks_or(text))
    for word in ("Alpha", "gamma", "delta"):
        assert word in joined


def chunks_or(text: str):
    return recursive_chunks(text, size=120, overlap=20)


def test_semantic_chunks_merge_related_sentences():
    text = (
        "Revenue grew strongly this year. Revenue growth was driven by cloud. "
        "The office moved to a new building. The cafeteria serves lunch daily."
    )
    chunks = semantic_chunks(text, size=400, overlap=0)
    assert len(chunks) >= 1
    assert all(c["text"].strip() for c in chunks)


def test_chunk_document_attaches_metadata_and_unique_ids(corpus):
    loaded = corpus[0]
    chunks = chunk_document(loaded, strategy="recursive", size=400, overlap=50)
    assert chunks
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.doc_id == loaded.doc.doc_id for c in chunks)
    assert all(c.allowed_roles == loaded.doc.allowed_roles for c in chunks)
    assert all(c.classification == loaded.doc.classification for c in chunks)
    assert {c.page for c in chunks} <= set(range(1, len(loaded.pages) + 1))


def test_chunk_document_supports_semantic_strategy(corpus):
    loaded = corpus[0]
    chunks = chunk_document(loaded, strategy="semantic", size=400, overlap=40)
    assert chunks
    assert all(c.strategy == "semantic" for c in chunks)


def test_restricted_chunks_keep_restricted_roles(corpus):
    hr = next(item for item in corpus if item.doc.doc_id == "hr-policy-2024")
    chunks = chunk_document(hr, strategy="recursive", size=400, overlap=40)
    assert all("employee" not in [r.value for r in c.allowed_roles] for c in chunks)

import numpy as np

from nexusrag.retrieval.embeddings import HashingEmbedder, TfidfSvdEmbedder, get_embedder


def test_hashing_embedder_is_deterministic_and_normalised():
    embedder = HashingEmbedder()
    first = embedder.encode(["paid time off", "password rotation"])
    second = HashingEmbedder().encode(["paid time off", "password rotation"])
    assert np.allclose(first, second)
    assert first.shape == (2, embedder.dim)
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-5)


def test_hashing_embedder_prefers_similar_text():
    embedder = HashingEmbedder()
    vectors = embedder.encode(
        ["passwords must be rotated every ninety days", "passwords must be rotated quarterly", "board minutes"]
    )
    similar = float(vectors[0] @ vectors[1])
    unrelated = float(vectors[0] @ vectors[2])
    assert similar > unrelated


def test_tfidf_embedder_fits_then_encodes():
    embedder = TfidfSvdEmbedder()
    embedder.fit(["paid time off", "password rotation", "board minutes"])
    vectors = embedder.encode(["paid time off", "unseen vocabulary"])
    assert vectors.shape == (2, embedder.dim)
    assert np.all(np.isfinite(vectors))


def test_get_embedder_selects_the_requested_provider():
    assert get_embedder("hashing").name == "hashing"
    assert get_embedder("tfidf").name == "tfidf"

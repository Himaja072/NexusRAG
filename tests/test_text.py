from nexusrag.utils.text import (
    content_terms,
    coverage,
    normalize_whitespace,
    split_sentences,
    stem,
    tokenize,
    truncate,
)


def test_stem_collapses_common_suffixes():
    assert stem("reported") == stem("reporting") == "report"
    assert stem("policies") == "policy"
    assert stem("employee") == "employee"


def test_tokenize_drops_stopwords_and_short_tokens():
    tokens = tokenize("The revenue was reported by the company in 2024")
    assert "the" not in tokens
    assert "revenue" in tokens
    assert all(len(token) > 1 for token in tokens)


def test_content_terms_ignores_question_words():
    terms = content_terms("What was the total revenue in 2024?")
    assert "revenue" in terms
    assert "what" not in terms


def test_normalize_whitespace_keeps_paragraphs():
    assert normalize_whitespace("a  b\tc") == "a b c"
    assert "\n\n" in normalize_whitespace("one\n\ntwo")


def test_split_sentences_returns_offsets():
    text = "Revenue grew. Costs fell! Margins improved?"
    sentences = split_sentences(text)
    assert [s.text for s in sentences] == ["Revenue grew.", "Costs fell!", "Margins improved?"]
    assert sentences[1].start == text.index("Costs")


def test_split_sentences_ignores_bare_line_wraps():
    # PDF extraction inserts a newline per rendered line; that must not fragment a sentence.
    assert len(split_sentences("First line\nsecond half of the same sentence")) == 1
    assert len(split_sentences("First line.\nSecond sentence.")) == 2


def test_coverage_and_truncate():
    assert coverage({"revenue", "margin"}, "Revenue and margin grew") == 1.0
    assert truncate("abcdefghij", 5) == "abcde..."


def test_truncate_leaves_short_text_alone():
    assert truncate("short", 50) == "short"

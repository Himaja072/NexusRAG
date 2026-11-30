# AGENTS.md

Repository memory for NexusRAG. Read this before changing the retrieval, guardrail or
evaluation code.

## Commands

```bash
python scripts/build_corpus.py       # regenerate data/corpus (12 docs, incl. OCR PDF)
PYTHONPATH=src python scripts/build_eval_set.py   # rebuild data/eval/testset.jsonl
python scripts/make_users.py         # demo users -> data/users.json
python -m pytest                     # full suite (~3 min, loads bge models)
PYTHONPATH=src python scripts/run_eval.py [--quick]   # ablation grid -> data/eval/
python -m ruff check src tests scripts ui
```

`make api` (port 12001) and `make ui` (port 12000) run the two services; the UI talks to the
API over HTTP and needs `NEXUSRAG_API_URL` when they are not on the same host.

## Invariants that must not regress

1. **Access control is a retrieval-time filter.** `BM25Index.search(allowed=mask)` and
   `InMemoryVectorStore.search(allowed_roles=...)` must keep receiving the role mask. A test
   in `tests/test_retrieval.py` and the canary suite in `evaluation/security.py` both fail if
   this is dropped. Never filter after generation.
2. **Gold spans must exist in the corpus.** `tests/test_evaluation.py::test_testset_gold_spans_exist_in_the_corpus`
   re-checks every span, so re-run `build_eval_set.py` after touching the corpus text.
3. **Confidence is calibrated against the reranker.** `confidence_from` multiplies the top
   rerank score by question-term coverage. Swapping the reranker model changes the score
   distribution; re-run the threshold sweep before changing `confidence_threshold`.
4. **The reranker sees the original question.** Query rewriting widens the candidate pool only
   (`answer._retrieve`); feeding an expanded query string to the cross-encoder tanks its scores.
5. **Do not double-apply the activation.** `bge-reranker-*` checkpoints already end in a
   sigmoid; `CrossEncoderReranker._returns_probability` handles that.

## Gotchas discovered the hard way

- `sentence_transformers.CrossEncoder` output is a logit for ms-marco models and a probability
  for bge models. Always check `activation_fn` instead of assuming.
- `pypdf` emits one newline per rendered line; `loaders.py` flattens newlines for PDFs so that
  `split_sentences` does not fragment sentences at line wraps.
- Heading decoration (`-- Title --`, `## Title`) must be stripped together with the heading
  text, otherwise extracted answers start with dashes.
- Streamlit 1.49+ wants `width="stretch"` instead of `use_container_width=True`.
- The Streamlit app must call `main()` at module level; a file that only defines functions
  renders an empty page.
- `data/index/` and `.artifacts/` are build outputs and stay out of version control.
- `config.REPO_ROOT` falls back to the working directory when `data/` is not next to the
  package, because a wheel install puts `nexusrag/` in site-packages. Keep the Docker `WORKDIR`
  at `/app` (where `data/` lives) or set `NEXUSRAG_DATA_DIR`.
- The scanned-PDF fixture needs a TTF; `build_corpus.load_font` falls back to Pillow's built-in
  font so the image builds without `fonts-dejavu-core`.
- Docker: install CPU-only torch (`--extra-index-url .../whl/cpu`) first, otherwise the CUDA
  wheels add ~2 GB to the image.

## Layout

`src/nexusrag/{ingestion,retrieval,generation,evaluation,api}`, `ui/app.py`, `scripts/`,
`tests/`. `service.py` holds the single shared index used by both API and UI.

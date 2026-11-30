# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl libgl1 libglib2.0-0 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY .streamlit ./.streamlit
COPY src ./src
COPY ui ./ui
COPY scripts ./scripts

# CPU-only torch: the CUDA wheels pull ~2 GB of libraries this image never uses.
RUN pip install --upgrade pip \
    && pip install --extra-index-url https://download.pytorch.org/whl/cpu torch \
    && pip install ".[dense,ocr,ui]" reportlab

# Bake the embedding and reranker weights into the image so containers start offline.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); \
CrossEncoder('BAAI/bge-reranker-base')"

COPY data ./data
RUN python scripts/build_corpus.py \
    && python scripts/build_eval_set.py \
    && python scripts/make_users.py

EXPOSE 12000 12001

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl -fsS http://localhost:12001/health || exit 1

CMD ["uvicorn", "nexusrag.api.main:app", "--host", "0.0.0.0", "--port", "12001"]

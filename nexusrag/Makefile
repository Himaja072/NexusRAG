PY ?= python
VENV := .venv
BIN := $(VENV)/bin

.PHONY: help install corpus test eval eval-quick api ui docker clean

help:
	@echo "install     create venv and install the package with dev extras"
	@echo "corpus      generate the demo corpus and the evaluation gold set"
	@echo "test        run the test suite"
	@echo "eval-quick  run five ablation configurations (~4 min)"
	@echo "eval        run the full ablation grid (~20 min on CPU)"
	@echo "api         serve the FastAPI backend on :12001"
	@echo "ui          serve the Streamlit UI on :12000"
	@echo "docker      build and run both services with docker compose"

install:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -U pip
	$(BIN)/pip install -e ".[all]"

corpus:
	$(BIN)/python scripts/build_corpus.py
	$(BIN)/python scripts/build_eval_set.py
	$(BIN)/python scripts/make_users.py

test:
	$(BIN)/python -m pytest

eval-quick:
	$(BIN)/python scripts/run_eval.py --quick

eval:
	$(BIN)/python scripts/run_eval.py

api:
	$(BIN)/uvicorn nexusrag.api.main:app --host 0.0.0.0 --port 12001

ui:
	$(BIN)/streamlit run ui/app.py --server.port 12000 --server.address 0.0.0.0

docker:
	docker compose up --build

clean:
	rm -rf .pytest_cache .ruff_cache data/index .artifacts

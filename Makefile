PYTHON ?= python3
CONFIG ?= configs/dev.yaml

.PHONY: install ingest ask eval serve test lint format clean

install:
	$(PYTHON) -m pip install -e ".[dev,pdf,models]"

ingest:
	atlas-rag ingest data/sample_corpus --config $(CONFIG)

ask:
	atlas-rag ask "When is a red-team review mandatory?" --config $(CONFIG)

eval:
	atlas-rag eval --config $(CONFIG)

serve:
	atlas-rag serve --config $(CONFIG) --host 0.0.0.0 --port 8000

test:
	pytest -q

lint:
	ruff check src tests

format:
	ruff format src tests

clean:
	rm -rf .atlas_rag .pytest_cache .ruff_cache .mypy_cache

#!/usr/bin/env bash
set -euo pipefail

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev,pdf,models]"
atlas-rag ingest data/sample_corpus --config configs/dev.yaml
atlas-rag eval --config configs/dev.yaml

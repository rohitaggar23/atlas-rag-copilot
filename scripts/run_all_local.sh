#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="configs/dev.yaml"
PORT="8000"
SKIP_INSTALL=0
SKIP_TEST=0
SKIP_EVAL=0
SERVE=0
FULL_DEPS=0

usage() {
  cat <<USAGE
Usage: bash scripts/run_all_local.sh [options]

Options:
  --config PATH        Config file to use (default: configs/dev.yaml)
  --port PORT          API/UI port if --serve is used (default: 8000)
  --skip-install       Do not install dependencies
  --skip-test          Do not run pytest
  --skip-eval          Do not run atlas-rag eval
  --serve              Start the API/UI at the end
  --full-deps          Install with [dev,pdf,models,qdrant] instead of [dev]
  -h, --help           Show this help text
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    --skip-install)
      SKIP_INSTALL=1
      shift
      ;;
    --skip-test)
      SKIP_TEST=1
      shift
      ;;
    --skip-eval)
      SKIP_EVAL=1
      shift
      ;;
    --serve)
      SERVE=1
      shift
      ;;
    --full-deps)
      FULL_DEPS=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1"
      usage
      exit 1
      ;;
  esac
done

if [[ ! -d .venv ]]; then
  python -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip

if [[ "$SKIP_INSTALL" -eq 0 ]]; then
  if [[ "$FULL_DEPS" -eq 1 ]]; then
    pip install -e ".[dev,pdf,models,qdrant]"
  else
    pip install -e ".[dev]"
  fi
fi

rm -rf .atlas_rag

echo "[1/5] Running tests"
if [[ "$SKIP_TEST" -eq 0 ]]; then
  pytest -q
else
  echo "Skipped tests"
fi

echo "[2/5] Ingesting bundled sample corpus"
atlas-rag ingest data/sample_corpus --config "$CONFIG"

echo "[3/5] Asking a sample question"
atlas-rag ask "When is a red-team review mandatory?" --config "$CONFIG" --top-k 8 --multi-query --no-hyde

echo "[4/5] Running evaluation"
if [[ "$SKIP_EVAL" -eq 0 ]]; then
  atlas-rag eval --config "$CONFIG" > data/eval/latest_results_dev.json
  cat data/eval/latest_results_dev.json
else
  echo "Skipped evaluation"
fi

if [[ "$SERVE" -eq 1 ]]; then
  echo "[5/5] Starting API/UI on port $PORT"
  atlas-rag serve --config "$CONFIG" --host 0.0.0.0 --port "$PORT"
else
  echo "[5/5] Done"
  echo "Next command to start the app:"
  echo "atlas-rag serve --config $CONFIG --host 0.0.0.0 --port $PORT"
fi

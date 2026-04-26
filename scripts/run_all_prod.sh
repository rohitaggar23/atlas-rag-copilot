#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="configs/prod.yaml"
PORT="8000"
SERVE=0
START_QDRANT=1
SKIP_INSTALL=0

usage() {
  cat <<USAGE
Usage: bash scripts/run_all_prod.sh [options]

Options:
  --config PATH        Config file to use (default: configs/prod.yaml)
  --port PORT          API/UI port if --serve is used (default: 8000)
  --serve              Start the API/UI at the end
  --no-qdrant          Do not attempt to start Qdrant with docker compose
  --skip-install       Do not install dependencies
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
    --serve)
      SERVE=1
      shift
      ;;
    --no-qdrant)
      START_QDRANT=0
      shift
      ;;
    --skip-install)
      SKIP_INSTALL=1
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

if [[ -z "${ATLAS_REMOTE_API_KEY:-}" ]]; then
  echo "ATLAS_REMOTE_API_KEY is not set. Export it before running production mode."
  exit 1
fi

if [[ ! -d .venv ]]; then
  python -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip

if [[ "$SKIP_INSTALL" -eq 0 ]]; then
  pip install -e ".[dev,pdf,models,qdrant]"
fi

if [[ "$START_QDRANT" -eq 1 ]]; then
  docker compose up -d qdrant
fi

rm -rf .atlas_rag

echo "[1/4] Ingesting sample corpus into production config"
atlas-rag ingest data/sample_corpus --config "$CONFIG"

echo "[2/4] Asking a production-mode sample question"
atlas-rag ask "What controls are required when the model can execute code?" --config "$CONFIG" --top-k 8 --multi-query --hyde

echo "[3/4] Running evaluation"
atlas-rag eval --config "$CONFIG" > data/eval/latest_results_prod.json
cat data/eval/latest_results_prod.json

if [[ "$SERVE" -eq 1 ]]; then
  echo "[4/4] Starting API/UI on port $PORT"
  atlas-rag serve --config "$CONFIG" --host 0.0.0.0 --port "$PORT"
else
  echo "[4/4] Done"
  echo "Next command to start the app:"
  echo "atlas-rag serve --config $CONFIG --host 0.0.0.0 --port $PORT"
fi

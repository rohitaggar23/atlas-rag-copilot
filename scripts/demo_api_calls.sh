#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${1:-http://localhost:8000}"

echo "== health =="
curl -s "$BASE_URL/api/v1/health" | python -m json.tool

echo "== documents =="
curl -s "$BASE_URL/api/v1/documents" | python -m json.tool

echo "== retrieve =="
curl -s -X POST "$BASE_URL/api/v1/retrieve" \
  -H "Content-Type: application/json" \
  -d '{"query":"What controls are required when the model can execute code?","top_k":8,"use_multi_query":true,"use_hyde":false}' | python -m json.tool

echo "== ask =="
curl -s -X POST "$BASE_URL/api/v1/ask" \
  -H "Content-Type: application/json" \
  -d '{"query":"How quickly must containment actions start for a Severity 1 incident?","top_k":8,"use_multi_query":true,"use_hyde":false}' | python -m json.tool

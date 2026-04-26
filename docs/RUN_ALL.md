# Run AtlasRAG end to end

This project is designed to run in **two modes**:

1. **Offline local mode** - no API key required, no external services required.
2. **Production-style mode** - Qdrant plus stronger local or remote models with chat-completions generation.

The fastest path is offline local mode.

---
## 1. Offline local mode

### Clean start
```bash
cd atlas-rag-copilot-full
rm -rf .atlas_rag .pytest_cache .ruff_cache
```

### Create and activate a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### Install the project
```bash
pip install -e ".[dev]"
```

### Run tests
```bash
pytest -q
```

### Ingest the bundled sample corpus
```bash
atlas-rag ingest data/sample_corpus --config configs/dev.yaml
```

### Inspect raw retrieval
```bash
atlas-rag retrieve "When is a red-team review mandatory?" --config configs/dev.yaml --top-k 8
```

### Ask a grounded question
```bash
atlas-rag ask "When is a red-team review mandatory?" --config configs/dev.yaml --top-k 8 --multi-query --no-hyde
```

### Run the evaluation suite
```bash
atlas-rag eval --config configs/dev.yaml > data/eval/latest_results_dev.json
cat data/eval/latest_results_dev.json
```

### Start the API and UI
```bash
atlas-rag serve --config configs/dev.yaml --host 0.0.0.0 --port 8000
```

Open in your browser:
```text
http://localhost:8000/
```

---
## 2. One-command local demo

Use the helper script:
```bash
bash scripts/run_all_local.sh --serve
```

Useful variants:
```bash
bash scripts/run_all_local.sh
bash scripts/run_all_local.sh --full-deps
bash scripts/run_all_local.sh --skip-install --serve --port 8000
```

---
## 3. Production-style mode

This mode is for stronger retrieval/generation quality and for interview demos where you want to show a more realistic deployment path.

### Requirements
- Docker (for Qdrant)
- Python 3.11+
- A chat-completions endpoint
- `ATLAS_REMOTE_API_KEY` set in your environment for the remote generation client

### Install with all relevant extras
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,pdf,models,qdrant]"
```

### Start Qdrant
```bash
docker compose up -d qdrant
```

### Export your model endpoint and key
```bash
export ATLAS_RAG_CONFIG=configs/prod.yaml
export ATLAS_REMOTE_API_KEY="your_api_key_here"
```

If your endpoint is not the default, override it:
```bash
export ATLAS_REMOTE_BASE_URL="https://api.example.com/v1"
```

### Ingest documents into Qdrant-backed storage
```bash
atlas-rag ingest data/sample_corpus --config configs/prod.yaml
```

### Ask a question in production mode
```bash
atlas-rag ask "What controls are required when the model can execute code?" --config configs/prod.yaml --top-k 8 --multi-query --hyde
```

### Evaluate in production mode
```bash
atlas-rag eval --config configs/prod.yaml > data/eval/latest_results_prod.json
```

### Serve the app
```bash
atlas-rag serve --config configs/prod.yaml --host 0.0.0.0 --port 8000
```

---
## 4. Docker route

Build and run the app container:
```bash
docker compose up --build
```

Then ingest from another shell:
```bash
docker compose exec api atlas-rag ingest data/sample_corpus --config configs/dev.yaml
```

Then open:
```text
http://localhost:8000/
```

---
## 5. API examples

### Health
```bash
curl http://localhost:8000/api/v1/health
```

### List documents
```bash
curl http://localhost:8000/api/v1/documents
```

### Retrieve
```bash
curl -X POST http://localhost:8000/api/v1/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query":"What controls are required when the model can execute code?","top_k":8,"use_multi_query":true,"use_hyde":false}'
```

### Ask
```bash
curl -X POST http://localhost:8000/api/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"How quickly must containment actions start for a Severity 1 incident?","top_k":8,"use_multi_query":true,"use_hyde":false}'
```

### Evaluate
```bash
curl -X POST http://localhost:8000/api/v1/evaluate \
  -H "Content-Type: application/json" \
  -d '{}'
```

---
## 6. Running on your own corpus

Replace the bundled corpus with your own folder of `.md`, `.txt`, `.html`, `.json`, `.csv`, or `.pdf` files:
```bash
atlas-rag ingest /path/to/your/corpus --config configs/dev.yaml
```

Then query it as normal:
```bash
atlas-rag ask "Your question here" --config configs/dev.yaml
```

---
## 7. Troubleshooting

### `ModuleNotFoundError: atlas_rag`
Install the package from the project root:
```bash
pip install -e ".[dev]"
```

### PDF ingestion does not work
Install PDF extras:
```bash
pip install -e ".[dev,pdf]"
```

### Qdrant connection failure
Make sure Qdrant is actually up:
```bash
docker compose up -d qdrant
curl http://localhost:6333/collections
```

### Chat-completions mode fails with missing key
Set the environment variable:
```bash
export ATLAS_REMOTE_API_KEY="your_api_key_here"
```

### Port 8000 is already in use
Run on a different port:
```bash
atlas-rag serve --config configs/dev.yaml --host 0.0.0.0 --port 8001
```

---
## 8. Recommended first demo flow

If you want a quick end-to-end demo path:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
atlas-rag ingest data/sample_corpus --config configs/dev.yaml
atlas-rag ask "When is a red-team review mandatory?" --config configs/dev.yaml --top-k 8 --multi-query --no-hyde
atlas-rag eval --config configs/dev.yaml
atlas-rag serve --config configs/dev.yaml --host 0.0.0.0 --port 8000
```


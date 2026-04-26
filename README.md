# Atlas RAG Copilot

Atlas is a hybrid retrieval-augmented generation system for policy and governance documents. It ingests source material, builds dense and sparse indexes, retrieves with reciprocal rank fusion, reranks candidates, generates citation-grounded answers, and evaluates retrieval and answer quality offline.

## Core Capabilities

- Multi-format ingestion for Markdown, TXT, HTML, CSV, JSON, and PDF.
- Parent-child chunking for retrieval precision and answer context quality.
- Dense retrieval with pluggable embedding providers.
- Sparse BM25 retrieval with persisted local indexes.
- Hybrid retrieval with reciprocal rank fusion.
- Optional query expansion, HyDE-style transforms, reranking, and context compression.
- Extractive grounded generation with citations.
- FastAPI service with a graphical dashboard UI.
- Offline evaluation for retrieval quality, groundedness, and answer coverage.

## Datasets

Atlas includes two dataset paths:

- `data/sample_corpus/`: six governance and policy documents used for local ingestion, retrieval, and question answering demonstrations.
- `data/eval/`: SQuAD-style retrieval and answer evaluation files, including a 2,000-question development run stored in `data/eval/latest_results_dev.json`.

The development evaluation measures whether the system retrieves the expected supporting context and whether generated answers remain grounded in retrieved evidence.

## Evaluation Results

The latest full development evaluation covers 2,000 questions.

| Metric | Result |
|---|---:|
| Recall@5 | 79.8% |
| MRR@5 | 69.0% |
| NDCG@5 | 71.7% |
| Groundedness | 100.0% |
| Average citations per answer | 1.53 |

Lead result:

![Atlas RAG evaluation scorecard](outputs/evaluation_figures/01_atlas_rag_eval_scorecard.png)

Additional figures:

- `outputs/evaluation_figures/02_retrieval_rank_outcomes.png`
- `outputs/evaluation_figures/03_metric_distributions.png`
- `outputs/evaluation_figures/04_query_length_sensitivity.png`
- `outputs/evaluation_figures/05_answer_quality_quadrants.png`
- `outputs/evaluation_figures/06_context_concentration_pareto.png`

Generated artifacts:

- `data/eval/latest_results_dev.json`
- `data/eval/baseline_results_dev.json`
- `outputs/logs/run_all_dev.log`
- `outputs/evaluation_figures/README.md`

## Architecture

```mermaid
flowchart TD
    A[Documents] --> B[Loaders and normalization]
    B --> C[Parser]
    C --> D[Parent-child chunker]
    D --> E[Dense embeddings]
    D --> F[BM25 sparse index]
    E --> G[Vector store]
    F --> H[Sparse store]
    I[User query] --> J[Query transforms]
    J --> G
    J --> H
    G --> K[Hybrid fusion]
    H --> K
    K --> L[Reranker]
    L --> M[Context compression]
    M --> N[Grounded generator]
    N --> O[Answer with citations]
    O --> P[Evaluation and traces]
```

## Runtime Modes

The default development configuration runs without external API keys:

- `embedding_provider: hash`
- `vector_store_backend: local`
- `llm_provider: extractive`
- `reranker_provider: lexical`

Optional adapters are included for sentence-transformer embeddings, cross-encoder reranking, remote generation endpoints, and Qdrant vector storage.

## Quickstart

```bash
python -m venv .venv
pip install -e ".[dev]"
pytest -q
atlas-rag ingest data/sample_corpus --config configs/dev.yaml
atlas-rag ask "When is a red-team review mandatory?" --config configs/dev.yaml
atlas-rag eval --config configs/dev.yaml
```

Start the API and dashboard:

```bash
atlas-rag serve --config configs/dev.yaml --host 0.0.0.0 --port 8000
```

Then open `http://localhost:8000`.

## Repository Layout

```text
configs/        Runtime configuration
data/           Sample corpus and evaluation datasets/results
docs/           Architecture and run documentation
outputs/        Reproducible logs and generated figures
scripts/        Utility and figure-generation scripts
src/atlas_rag/  Application source code
tests/          Unit tests
```

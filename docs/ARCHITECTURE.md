# Architecture

AtlasRAG is designed as a hybrid retrieval system that remains runnable offline while still exposing production adapters.

## Pipeline
1. **Loaders** normalize Markdown, TXT, HTML, CSV, JSON, and PDF.
2. **Parser + chunker** create parent/child chunks so retrieval can target fine-grained child spans and generation can promote to parent context.
3. **Dense index** stores embeddings in a local NumPy-backed store by default; Qdrant is supported for production.
4. **Sparse index** uses a persisted BM25 implementation for lexical recall.
5. **Hybrid retrieval** executes dense and sparse search over multiple query variants and fuses them with reciprocal rank fusion.
6. **Reranker** improves ordering with either a lexical-overlap baseline or a cross-encoder.
7. **Context compression** keeps the best evidence under a token budget.
8. **Generation** produces citation-grounded answers with an offline extractive baseline or a chat-completions endpoint.
9. **Evaluation + telemetry** provide retrieval metrics, answer quality checks, traces, and feedback capture.

## Engineering rationale
- It separates concerns cleanly and looks like a system built for iteration, not a single notebook.
- It demonstrates understanding of retrieval recall versus final answer quality.
- It includes production concerns: observability, replaceable adapters, evaluation datasets, and user feedback.

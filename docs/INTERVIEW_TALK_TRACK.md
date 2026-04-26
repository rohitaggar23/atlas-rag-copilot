# Interview Talk Track

## One-line pitch
I built a production-style RAG copilot for enterprise AI governance documents, focusing on grounded answers, measurable retrieval quality, and clear system extensibility.

## What makes it non-trivial
- Parent/child chunking instead of naïve flat chunks.
- Dense + sparse retrieval fused with reciprocal rank fusion.
- Query expansion and optional HyDE.
- Reranking as a distinct stage.
- Citation-grounded generation and groundedness scoring.
- Offline evaluation datasets so every change can be measured.

## How I would discuss tradeoffs
- **Why hybrid retrieval?** Sparse retrieval catches exact policy language; dense retrieval catches semantic paraphrases.
- **Why parent/child chunks?** Child chunks improve recall precision; parent chunks improve context completeness for the generator.
- **Why an offline extractive answerer?** It makes the repo runnable without API keys, while keeping the production interface identical.
- **What would I scale next?** Qdrant or pgvector, managed reranking, async ingestion workers, richer trace analytics, and synthetic hard-negative generation for eval.

## Metrics to highlight
- Recall@k, MRR, nDCG for retrieval.
- Groundedness, keyword recall, citation count, and latency for answer quality.

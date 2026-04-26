# Atlas RAG Evaluation Figures

Generated from `data/eval/latest_results_dev.json`.

## Figure Captions

- `01_atlas_rag_eval_scorecard.png`: Executive scorecard for the 2,000-question development evaluation.
- `02_retrieval_rank_outcomes.png`: Retrieval rank placement, including rank-1 hits and miss segment.
- `03_metric_distributions.png`: Distribution view for retrieval and answer metrics.
- `04_query_length_sensitivity.png`: Query-length slices for retrieval and answer signal.
- `05_answer_quality_quadrants.png`: Answer coverage vs exactness, split by retrieval hit status.
- `06_context_concentration_pareto.png`: Retrieved-context concentration and cumulative coverage.

## Summary

Atlas reached 79.8% Recall@5 and 69.0% MRR@5 over 2,000 evaluation questions, with 100.0% grounded answers and an average of 1.53 citations per response.

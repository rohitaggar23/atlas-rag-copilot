from __future__ import annotations

from pathlib import Path

from atlas_rag.domain.models import SearchOptions
from atlas_rag.evaluation.datasets import load_answer_examples, load_retrieval_examples
from atlas_rag.evaluation.judge import HeuristicAnswerJudge
from atlas_rag.evaluation.metrics import (
    average,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    unique_document_ranking,
)
from atlas_rag.generation.service import GenerationService
from atlas_rag.retrieval.service import RetrievalService


class EvaluationRunner:
    def __init__(
        self,
        retrieval_service: RetrievalService,
        generation_service: GenerationService,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.generation_service = generation_service
        self.answer_judge = HeuristicAnswerJudge()

    def run_retrieval(self, dataset_path: str | Path, top_k: int = 5) -> dict:
        examples = load_retrieval_examples(dataset_path)
        recall_scores = []
        mrr_scores = []
        ndcg_scores = []
        per_example = []

        for example in examples:
            bundle = self.retrieval_service.retrieve(
                query=example.query,
                options=SearchOptions(top_k=max(top_k, 10), compress_context=False),
            )
            relevant = set(example.expected_document_ids)
            recall = recall_at_k(bundle.candidates, relevant_document_ids=relevant, k=top_k)
            mrr = mrr_at_k(bundle.candidates, relevant_document_ids=relevant, k=top_k)
            ndcg = ndcg_at_k(bundle.candidates, relevant_document_ids=relevant, k=top_k)
            recall_scores.append(recall)
            mrr_scores.append(mrr)
            ndcg_scores.append(ndcg)
            per_example.append(
                {
                    "query": example.query,
                    "recall@k": recall,
                    "mrr@k": round(mrr, 4),
                    "ndcg@k": round(ndcg, 4),
                    "top_documents": unique_document_ranking(bundle.candidates, top_k),
                }
            )

        return {
            "dataset_size": len(examples),
            "top_k": top_k,
            "summary": {
                "recall@k": round(average(recall_scores), 4),
                "mrr@k": round(average(mrr_scores), 4),
                "ndcg@k": round(average(ndcg_scores), 4),
            },
            "examples": per_example,
        }

    def run_answers(self, dataset_path: str | Path) -> dict:
        examples = load_answer_examples(dataset_path)
        token_f1_scores = []
        keyword_scores = []
        groundedness_scores = []
        citation_counts = []
        per_example = []

        for example in examples:
            prediction = self.generation_service.answer(example.query)
            judged = self.answer_judge.evaluate(prediction, example)
            token_f1_scores.append(judged["token_f1"])
            keyword_scores.append(judged["keyword_recall"])
            groundedness_scores.append(judged["groundedness"])
            citation_counts.append(judged["citation_count"])
            per_example.append(
                {
                    "query": example.query,
                    "token_f1": round(judged["token_f1"], 4),
                    "keyword_recall": round(judged["keyword_recall"], 4),
                    "groundedness": round(judged["groundedness"], 4),
                    "citation_count": int(judged["citation_count"]),
                }
            )

        return {
            "dataset_size": len(examples),
            "summary": {
                "token_f1": round(average(token_f1_scores), 4),
                "keyword_recall": round(average(keyword_scores), 4),
                "groundedness": round(average(groundedness_scores), 4),
                "avg_citation_count": round(average(citation_counts), 4),
            },
            "examples": per_example,
        }

    def run_all(
        self,
        retrieval_dataset_path: str | Path,
        answer_dataset_path: str | Path,
        top_k: int = 5,
    ) -> dict:
        return {
            "retrieval": self.run_retrieval(retrieval_dataset_path, top_k=top_k),
            "answers": self.run_answers(answer_dataset_path),
        }

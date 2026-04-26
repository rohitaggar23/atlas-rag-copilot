from __future__ import annotations

from atlas_rag.domain.models import AnswerResult
from atlas_rag.evaluation.datasets import AnswerExample
from atlas_rag.evaluation.metrics import exact_match, keyword_recall, token_f1


class HeuristicAnswerJudge:
    def evaluate(self, prediction: AnswerResult, example: AnswerExample) -> dict[str, float]:
        return {
            "exact_match": exact_match(prediction.answer, example.reference_answer),
            "token_f1": token_f1(prediction.answer, example.reference_answer),
            "keyword_recall": keyword_recall(prediction.answer, example.required_keywords),
            "groundedness": prediction.groundedness_score,
            "citation_count": float(len(prediction.citations)),
        }

from __future__ import annotations

from abc import ABC, abstractmethod

from atlas_rag.core.settings import Settings
from atlas_rag.core.utils import STOPWORDS, min_max_normalize, tokenize
from atlas_rag.domain.models import RetrievedChunk


class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, results: list[RetrievedChunk]) -> list[RetrievedChunk]:
        raise NotImplementedError


class LexicalOverlapReranker(Reranker):
    def rerank(self, query: str, results: list[RetrievedChunk]) -> list[RetrievedChunk]:
        query_text = query.lower()
        query_tokens = {token for token in tokenize(query) if token not in STOPWORDS}
        query_numbers = {token for token in query_tokens if token.isdigit()}
        scored: dict[str, float] = {}

        for result in results:
            chunk_text = result.chunk.text.lower()
            chunk_tokens = {token for token in tokenize(result.chunk.text) if token not in STOPWORDS}
            title_tokens = {token for token in tokenize(result.chunk.title) if token not in STOPWORDS}

            overlap = len(query_tokens & chunk_tokens) / max(1, len(query_tokens))
            title_overlap = len(query_tokens & title_tokens) / max(1, len(query_tokens))
            number_overlap = 1.0 if query_numbers and (query_numbers & chunk_tokens) else 0.0
            phrase_bonus = 1.0 if query_text.rstrip("?") in chunk_text else 0.0
            control_bonus = 0.0
            time_bonus = 0.0
            code_exec_bonus = 0.0
            containment_bonus = 0.0

            if any(term in query_text for term in ["control", "controls", "required", "must"]):
                if any(
                    term in chunk_text
                    for term in ["must", "required", "allow", "sandbox", "restrict", "approval", "control"]
                ):
                    control_bonus = 1.0

            if any(term in query_text for term in ["when", "how long", "how often", "how quickly", "deadline"]):
                if any(
                    term in chunk_text
                    for term in ["within", "before", "after", "day", "days", "hour", "hours", "minute", "minutes", "month", "quarter", "annually"]
                ):
                    time_bonus = 1.0

            if "execute code" in query_text or "code execution" in query_text:
                if any(
                    term in chunk_text
                    for term in ["sandbox", "allow-listed", "allowlisted", "auditable", "resource limits", "credentials", "tool invocation"]
                ):
                    code_exec_bonus = 1.0

            if "containment" in query_text:
                if "containment" in chunk_text:
                    containment_bonus = 1.0

            score = (
                0.35 * overlap
                + 0.08 * title_overlap
                + 0.07 * number_overlap
                + 0.05 * phrase_bonus
                + 0.12 * control_bonus
                + 0.08 * time_bonus
                + 0.18 * code_exec_bonus
                + 0.07 * containment_bonus
            )
            scored[result.chunk.chunk_id] = score

        normalized = min_max_normalize(scored)
        reranked = []
        for result in results:
            result.rerank_score = normalized.get(result.chunk.chunk_id, 0.0)
            result.final_score = 0.55 * result.fused_score + 0.45 * result.rerank_score
            reranked.append(result)

        reranked.sort(key=lambda item: item.final_score, reverse=True)
        for rank, result in enumerate(reranked, start=1):
            result.rank = rank
        return reranked


class CrossEncoderReranker(Reranker):
    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import CrossEncoder  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "sentence-transformers is required for cross-encoder reranking. "
                "Install with `pip install .[models]`."
            ) from exc
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, results: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not results:
            return results
        pairs = [(query, result.chunk.text) for result in results]
        raw_scores = self.model.predict(pairs)
        normalized = min_max_normalize(
            {
                result.chunk.chunk_id: float(score)
                for result, score in zip(results, raw_scores, strict=True)
            }
        )
        for result in results:
            result.rerank_score = normalized.get(result.chunk.chunk_id, 0.0)
            result.final_score = 0.55 * result.fused_score + 0.45 * result.rerank_score

        results.sort(key=lambda item: item.final_score, reverse=True)
        for rank, result in enumerate(results, start=1):
            result.rank = rank
        return results


def build_reranker(settings: Settings) -> Reranker:
    provider = settings.reranker_provider.lower()
    if provider == "lexical":
        return LexicalOverlapReranker()
    if provider == "cross_encoder":
        return CrossEncoderReranker(settings.cross_encoder_model)
    raise ValueError(f"Unsupported reranker provider: {settings.reranker_provider}")

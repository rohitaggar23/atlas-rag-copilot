from __future__ import annotations

from time import perf_counter

from atlas_rag.core.settings import Settings
from atlas_rag.domain.models import AnswerDiagnostics, AnswerResult, Citation, SearchOptions
from atlas_rag.generation.groundedness import score_groundedness
from atlas_rag.generation.llm import LLMClient
from atlas_rag.retrieval.service import RetrievalService


class GenerationService:
    def __init__(
        self,
        settings: Settings,
        retrieval_service: RetrievalService,
        llm_client: LLMClient,
    ) -> None:
        self.settings = settings
        self.retrieval_service = retrieval_service
        self.llm_client = llm_client

    def answer(self, query: str, options: SearchOptions | None = None) -> AnswerResult:
        options = options or SearchOptions(top_k=self.settings.default_top_k)
        overall_start = perf_counter()

        retrieval_bundle = self.retrieval_service.retrieve(query=query, options=options)

        generation_start = perf_counter()
        raw = self.llm_client.generate_structured_answer(
            query=query,
            context=retrieval_bundle.context,
            max_citations=self.settings.response_max_citations,
        )
        generation_ms = (perf_counter() - generation_start) * 1000

        citations = [Citation(**item) for item in raw.get("citations", [])]
        groundedness = score_groundedness(raw.get("answer", ""), citations)
        top_scores = [result.final_score for result in retrieval_bundle.context[:3]]
        retrieval_confidence = sum(top_scores) / max(1, len(top_scores))
        confidence = round(0.55 * groundedness + 0.45 * retrieval_confidence, 4)

        latency_ms = dict(retrieval_bundle.diagnostics.get("latency_ms", {}))
        latency_ms["generate"] = round(generation_ms, 2)
        latency_ms["total"] = round((perf_counter() - overall_start) * 1000, 2)

        diagnostics = AnswerDiagnostics(
            query_variants=retrieval_bundle.query_variants,
            latency_ms=latency_ms,
            retrieval_strategy="hybrid_dense_sparse_rrf_then_rerank",
            retrieved_count=len(retrieval_bundle.candidates),
            selected_count=len(retrieval_bundle.context),
            notes=[
                "Dense and sparse search are fused with reciprocal rank fusion.",
                "Parent chunks are used when token budget allows.",
            ],
        )
        return AnswerResult(
            query=query,
            answer=raw.get("answer", ""),
            citations=citations,
            confidence=confidence,
            groundedness_score=groundedness,
            limitations=raw.get("limitations", []),
            diagnostics=diagnostics,
        )

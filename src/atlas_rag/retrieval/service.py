from __future__ import annotations

from time import perf_counter

from atlas_rag.core.settings import Settings
from atlas_rag.domain.models import RetrievalBundle, SearchOptions
from atlas_rag.retrieval.compression import ContextCompressor
from atlas_rag.retrieval.hybrid import HybridRetriever
from atlas_rag.retrieval.query_transform import QueryTransformer
from atlas_rag.retrieval.rerank import Reranker


class RetrievalService:
    def __init__(
        self,
        settings: Settings,
        query_transformer: QueryTransformer,
        hybrid_retriever: HybridRetriever,
        reranker: Reranker,
        compressor: ContextCompressor,
    ) -> None:
        self.settings = settings
        self.query_transformer = query_transformer
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.compressor = compressor

    def retrieve(self, query: str, options: SearchOptions | None = None) -> RetrievalBundle:
        options = options or SearchOptions(top_k=self.settings.default_top_k)
        query_variants = self.query_transformer.expand(
            query=query,
            use_multi_query=options.use_multi_query,
            use_hyde=options.use_hyde,
        )

        t0 = perf_counter()
        candidates, diagnostics = self.hybrid_retriever.search(
            query_variants=query_variants,
            dense_top_k=options.dense_top_k or self.settings.dense_top_k,
            sparse_top_k=options.sparse_top_k or self.settings.sparse_top_k,
            final_top_k=max(options.rerank_top_k or self.settings.rerank_top_k, options.top_k),
            alpha=options.alpha or self.settings.hybrid_alpha,
        )
        retrieve_ms = (perf_counter() - t0) * 1000

        t1 = perf_counter()
        reranked = self.reranker.rerank(query, candidates)
        rerank_ms = (perf_counter() - t1) * 1000

        t2 = perf_counter()
        context = (
            self.compressor.compress(
                reranked,
                max_context_tokens=options.max_context_tokens or self.settings.max_context_tokens,
            )
            if options.compress_context
            else reranked[: options.top_k]
        )
        context = context[: options.top_k]
        compress_ms = (perf_counter() - t2) * 1000

        return RetrievalBundle(
            query_variants=query_variants,
            candidates=reranked,
            context=context,
            diagnostics={
                "latency_ms": {
                    "retrieve": round(retrieve_ms, 2),
                    "rerank": round(rerank_ms, 2),
                    "compress": round(compress_ms, 2),
                },
                "candidate_count": len(reranked),
                "selected_count": len(context),
                "dense_queries": diagnostics.dense_queries,
                "sparse_queries": diagnostics.sparse_queries,
            },
        )

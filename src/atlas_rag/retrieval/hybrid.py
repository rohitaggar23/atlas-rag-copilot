from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from atlas_rag.core.settings import Settings
from atlas_rag.core.utils import min_max_normalize, reciprocal_rank_fusion
from atlas_rag.domain.models import RetrievedChunk
from atlas_rag.indexing.embeddings import EmbeddingProvider
from atlas_rag.indexing.registry import IndexRegistry
from atlas_rag.indexing.sparse_store import BM25SparseStore
from atlas_rag.indexing.vector_store import BaseVectorStore


@dataclass
class HybridSearchDiagnostics:
    dense_queries: int
    sparse_queries: int
    candidate_count: int


class HybridRetriever:
    def __init__(
        self,
        settings: Settings,
        embedder: EmbeddingProvider,
        vector_store: BaseVectorStore,
        sparse_store: BM25SparseStore,
        registry: IndexRegistry,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.vector_store = vector_store
        self.sparse_store = sparse_store
        self.registry = registry

    def search(
        self,
        query_variants: list[str],
        dense_top_k: int,
        sparse_top_k: int,
        final_top_k: int,
        alpha: float,
    ) -> tuple[list[RetrievedChunk], HybridSearchDiagnostics]:
        dense_scores: dict[str, float] = defaultdict(float)
        sparse_scores: dict[str, float] = defaultdict(float)
        rankings: dict[str, list[str]] = {}

        for idx, query_variant in enumerate(query_variants):
            query_embedding = self.embedder.embed_query(query_variant)
            dense_hits = self.vector_store.search(query_embedding, top_k=dense_top_k)
            sparse_hits = self.sparse_store.search(query_variant, top_k=sparse_top_k)

            rankings[f"dense_{idx}"] = [hit.chunk_id for hit in dense_hits]
            rankings[f"sparse_{idx}"] = [hit.chunk_id for hit in sparse_hits]

            for hit in dense_hits:
                dense_scores[hit.chunk_id] = max(dense_scores[hit.chunk_id], hit.score)
            for hit in sparse_hits:
                sparse_scores[hit.chunk_id] = max(sparse_scores[hit.chunk_id], hit.score)

        dense_scores = min_max_normalize(dict(dense_scores))
        sparse_scores = min_max_normalize(dict(sparse_scores))

        weights = {
            name: alpha if name.startswith("dense_") else (1 - alpha)
            for name in rankings
        }
        fused = reciprocal_rank_fusion(rankings, k=self.settings.rrf_k, weights=weights)
        retrieved: list[RetrievedChunk] = []

        for rank, (chunk_id, fused_score) in enumerate(fused.items(), start=1):
            chunk = self.registry.get_chunk(chunk_id)
            if not chunk:
                continue
            retrieved.append(
                RetrievedChunk(
                    chunk=chunk,
                    dense_score=dense_scores.get(chunk_id),
                    sparse_score=sparse_scores.get(chunk_id),
                    fused_score=float(fused_score),
                    final_score=float(fused_score),
                    rank=rank,
                )
            )
            if len(retrieved) >= final_top_k:
                break

        diagnostics = HybridSearchDiagnostics(
            dense_queries=len(query_variants),
            sparse_queries=len(query_variants),
            candidate_count=len(retrieved),
        )
        return retrieved, diagnostics

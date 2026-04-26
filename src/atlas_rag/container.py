from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from atlas_rag.core.logging import configure_logging
from atlas_rag.core.settings import Settings, load_settings
from atlas_rag.evaluation.runner import EvaluationRunner
from atlas_rag.generation.llm import build_llm_client
from atlas_rag.generation.service import GenerationService
from atlas_rag.indexing.embeddings import build_embedding_provider
from atlas_rag.indexing.registry import IndexRegistry
from atlas_rag.indexing.sparse_store import BM25SparseStore
from atlas_rag.indexing.vector_store import build_vector_store
from atlas_rag.ingest.chunkers import ParentChildChunker
from atlas_rag.ingest.loaders import DocumentLoader
from atlas_rag.ingest.pipeline import IngestionPipeline
from atlas_rag.retrieval.compression import ContextCompressor
from atlas_rag.retrieval.hybrid import HybridRetriever
from atlas_rag.retrieval.query_transform import QueryTransformer
from atlas_rag.retrieval.rerank import build_reranker
from atlas_rag.retrieval.service import RetrievalService
from atlas_rag.telemetry.feedback import FeedbackStore
from atlas_rag.telemetry.tracing import JsonlTraceStore


@dataclass
class ServiceContainer:
    settings: Settings
    registry: IndexRegistry
    embedder: object
    vector_store: object
    sparse_store: BM25SparseStore
    llm_client: object
    reranker: object
    retrieval_service: RetrievalService
    generation_service: GenerationService
    ingestion_pipeline: IngestionPipeline
    evaluation_runner: EvaluationRunner
    feedback_store: FeedbackStore
    trace_store: JsonlTraceStore


@lru_cache(maxsize=4)
def build_container(config_path: str | None = None) -> ServiceContainer:
    settings = load_settings(config_path)
    configure_logging(settings.log_level)

    registry = IndexRegistry(settings.index_dir)
    embedder = build_embedding_provider(settings)
    vector_store = build_vector_store(settings)
    sparse_store = BM25SparseStore(settings.index_dir / "sparse")
    llm_client = build_llm_client(settings)
    reranker = build_reranker(settings)

    query_transformer = QueryTransformer(llm_client, settings)
    hybrid_retriever = HybridRetriever(
        settings=settings,
        embedder=embedder,
        vector_store=vector_store,
        sparse_store=sparse_store,
        registry=registry,
    )
    compressor = ContextCompressor(registry)
    retrieval_service = RetrievalService(
        settings=settings,
        query_transformer=query_transformer,
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        compressor=compressor,
    )
    generation_service = GenerationService(
        settings=settings,
        retrieval_service=retrieval_service,
        llm_client=llm_client,
    )
    ingestion_pipeline = IngestionPipeline(
        loader=DocumentLoader(),
        chunker=ParentChildChunker(
            parent_chunk_size_chars=settings.parent_chunk_size_chars,
            child_chunk_size_chars=settings.child_chunk_size_chars,
            overlap_chars=settings.chunk_overlap_chars,
        ),
        embedder=embedder,
        vector_store=vector_store,
        sparse_store=sparse_store,
        registry=registry,
    )
    evaluation_runner = EvaluationRunner(
        retrieval_service=retrieval_service,
        generation_service=generation_service,
    )
    feedback_store = FeedbackStore(settings.feedback_path)
    trace_store = JsonlTraceStore(settings.trace_path)

    return ServiceContainer(
        settings=settings,
        registry=registry,
        embedder=embedder,
        vector_store=vector_store,
        sparse_store=sparse_store,
        llm_client=llm_client,
        reranker=reranker,
        retrieval_service=retrieval_service,
        generation_service=generation_service,
        ingestion_pipeline=ingestion_pipeline,
        evaluation_runner=evaluation_runner,
        feedback_store=feedback_store,
        trace_store=trace_store,
    )

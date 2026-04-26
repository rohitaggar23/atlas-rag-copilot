from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from atlas_rag.core.utils import utcnow


class Document(BaseModel):
    document_id: str
    source_uri: str
    title: str
    text: str
    checksum: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


class Chunk(BaseModel):
    chunk_id: str
    document_id: str
    parent_id: str | None = None
    title: str
    section: str | None = None
    text: str
    order: int
    token_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchOptions(BaseModel):
    top_k: int = 10
    dense_top_k: int | None = None
    sparse_top_k: int | None = None
    rerank_top_k: int | None = None
    max_context_tokens: int | None = None
    use_multi_query: bool = True
    use_hyde: bool = False
    compress_context: bool = True
    alpha: float | None = None


class RetrievedChunk(BaseModel):
    chunk: Chunk
    dense_score: float | None = None
    sparse_score: float | None = None
    fused_score: float = 0.0
    rerank_score: float = 0.0
    final_score: float = 0.0
    rank: int = 0


class Citation(BaseModel):
    label: str
    chunk_id: str
    document_id: str
    title: str
    quote: str
    score: float = 0.0


class AnswerDiagnostics(BaseModel):
    query_variants: list[str] = Field(default_factory=list)
    latency_ms: dict[str, float] = Field(default_factory=dict)
    retrieval_strategy: str = "hybrid_dense_sparse_rrf"
    retrieved_count: int = 0
    selected_count: int = 0
    notes: list[str] = Field(default_factory=list)


class AnswerResult(BaseModel):
    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = 0.0
    groundedness_score: float = 0.0
    limitations: list[str] = Field(default_factory=list)
    diagnostics: AnswerDiagnostics = Field(default_factory=AnswerDiagnostics)


class DocumentSummary(BaseModel):
    document_id: str
    title: str
    source_uri: str
    chunk_count: int = 0
    checksum: str


class IngestionSummary(BaseModel):
    documents_ingested: int
    chunks_created: int
    indexable_chunks: int
    document_ids: list[str] = Field(default_factory=list)


class FeedbackRecord(BaseModel):
    query: str
    answer: str
    rating: int
    comment: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


@dataclass
class RetrievalBundle:
    query_variants: list[str] = field(default_factory=list)
    candidates: list[RetrievedChunk] = field(default_factory=list)
    context: list[RetrievedChunk] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

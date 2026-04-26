from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from atlas_rag.domain.models import AnswerResult, DocumentSummary, RetrievedChunk


class IngestRequest(BaseModel):
    paths: list[str | Path]


class RetrieveRequest(BaseModel):
    query: str
    top_k: int = 10
    use_multi_query: bool = True
    use_hyde: bool = False


class RetrieveResponse(BaseModel):
    query: str
    query_variants: list[str] = Field(default_factory=list)
    results: list[RetrievedChunk] = Field(default_factory=list)
    context: list[RetrievedChunk] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class AskRequest(BaseModel):
    query: str
    top_k: int = 10
    use_multi_query: bool = True
    use_hyde: bool = False


class FeedbackRequest(BaseModel):
    query: str
    answer: str
    rating: int
    comment: str | None = None


class EvaluateRequest(BaseModel):
    retrieval_dataset_path: str = "data/eval/retrieval_eval.jsonl"
    answer_dataset_path: str = "data/eval/answer_eval.jsonl"
    top_k: int = 5


class HealthResponse(BaseModel):
    status: str
    documents: int
    chunks: int


class DocumentsResponse(BaseModel):
    documents: list[DocumentSummary]

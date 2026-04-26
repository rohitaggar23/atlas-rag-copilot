from __future__ import annotations

from fastapi import APIRouter, Depends

from atlas_rag.api.deps import get_container
from atlas_rag.container import ServiceContainer
from atlas_rag.domain.models import FeedbackRecord, SearchOptions
from atlas_rag.domain.schemas import (
    AskRequest,
    DocumentsResponse,
    EvaluateRequest,
    FeedbackRequest,
    HealthResponse,
    IngestRequest,
    RetrieveRequest,
    RetrieveResponse,
)

router = APIRouter(prefix="/api/v1", tags=["atlas-rag"])


@router.get("/health", response_model=HealthResponse)
def health(container: ServiceContainer = Depends(get_container)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        documents=len(container.registry.list_documents()),
        chunks=len(container.registry.list_chunks(indexable_only=True)),
    )


@router.get("/documents", response_model=DocumentsResponse)
def list_documents(container: ServiceContainer = Depends(get_container)) -> DocumentsResponse:
    return DocumentsResponse(documents=container.registry.list_documents())


@router.post("/ingest")
def ingest(
    request: IngestRequest,
    container: ServiceContainer = Depends(get_container),
):
    with container.trace_store.span("ingest", paths=[str(path) for path in request.paths]) as state:
        summary = container.ingestion_pipeline.ingest(request.paths)
        state["documents_ingested"] = summary.documents_ingested
        state["chunks_created"] = summary.chunks_created
        return summary


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve(
    request: RetrieveRequest,
    container: ServiceContainer = Depends(get_container),
) -> RetrieveResponse:
    options = SearchOptions(
        top_k=request.top_k,
        use_multi_query=request.use_multi_query,
        use_hyde=request.use_hyde,
        compress_context=False,
    )
    bundle = container.retrieval_service.retrieve(request.query, options=options)
    return RetrieveResponse(
        query=request.query,
        query_variants=bundle.query_variants,
        results=bundle.candidates[: request.top_k],
        context=bundle.context,
        diagnostics=bundle.diagnostics,
    )


@router.post("/ask")
def ask(
    request: AskRequest,
    container: ServiceContainer = Depends(get_container),
):
    with container.trace_store.span("ask", query=request.query) as state:
        result = container.generation_service.answer(
            request.query,
            options=SearchOptions(
                top_k=request.top_k,
                use_multi_query=request.use_multi_query,
                use_hyde=request.use_hyde,
            ),
        )
        state["groundedness"] = result.groundedness_score
        state["confidence"] = result.confidence
        return result


@router.post("/feedback")
def submit_feedback(
    request: FeedbackRequest,
    container: ServiceContainer = Depends(get_container),
) -> dict[str, str]:
    container.feedback_store.save(
        FeedbackRecord(
            query=request.query,
            answer=request.answer,
            rating=request.rating,
            comment=request.comment,
        )
    )
    return {"status": "saved"}


@router.post("/evaluate")
def evaluate(
    request: EvaluateRequest,
    container: ServiceContainer = Depends(get_container),
):
    return container.evaluation_runner.run_all(
        retrieval_dataset_path=request.retrieval_dataset_path,
        answer_dataset_path=request.answer_dataset_path,
        top_k=request.top_k,
    )

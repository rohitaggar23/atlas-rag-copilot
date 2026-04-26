from atlas_rag.domain.models import Chunk, RetrievedChunk
from atlas_rag.evaluation.metrics import mrr_at_k, recall_at_k, token_f1


def _result(document_id: str, rank: int) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=f"{document_id}::c0",
        document_id=document_id,
        parent_id=None,
        title=document_id,
        section="Section",
        text="content",
        order=rank,
        token_count=5,
        metadata={"indexable": True},
    )
    return RetrievedChunk(chunk=chunk, final_score=1.0 / rank, rank=rank)


def test_recall_and_mrr():
    results = [_result("doc-a", 1), _result("doc-b", 2)]
    relevant = {"doc-b"}
    assert recall_at_k(results, relevant, 2) == 1.0
    assert mrr_at_k(results, relevant, 2) == 0.5


def test_token_f1():
    score = token_f1(
        "Prompt and response logs may be retained for 30 days.",
        "Production prompt and response logs may be retained for up to 30 days by default.",
    )
    assert score > 0.5

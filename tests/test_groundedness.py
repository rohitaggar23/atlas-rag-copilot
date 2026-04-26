from atlas_rag.domain.models import Citation
from atlas_rag.generation.groundedness import score_groundedness


def test_groundedness_scores_supported_sentences():
    citations = [
        Citation(
            label="C1",
            chunk_id="chunk-1",
            document_id="doc-1",
            title="Doc 1",
            quote="A red-team review is mandatory before launch for externally facing systems.",
        )
    ]
    answer = "A red-team review is mandatory before launch for externally facing systems. [C1]"
    score = score_groundedness(answer, citations)
    assert score >= 0.9

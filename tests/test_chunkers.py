from atlas_rag.core.utils import sha256_text
from atlas_rag.domain.models import Document
from atlas_rag.ingest.chunkers import ParentChildChunker


def test_parent_child_chunker_creates_parent_and_children():
    text = "\n\n".join(
        [
            "# Policy",
            "This is an introduction paragraph.",
            "## Controls",
            "A" * 240,
            "B" * 240,
            "## Monitoring",
            "C" * 240,
        ]
    )
    doc = Document(
        document_id="doc-1",
        source_uri="memory://doc-1",
        title="Policy",
        text=text,
        checksum=sha256_text(text),
    )
    chunker = ParentChildChunker(
        parent_chunk_size_chars=260,
        child_chunk_size_chars=140,
        overlap_chars=20,
    )
    chunks = chunker.chunk(doc)
    parents = [chunk for chunk in chunks if chunk.metadata["level"] == "parent"]
    children = [chunk for chunk in chunks if chunk.metadata["level"] == "child"]

    assert parents
    assert children
    assert all(child.parent_id for child in children)
    assert all(child.metadata["indexable"] for child in children)

from __future__ import annotations

from pathlib import Path

from atlas_rag.core.utils import read_json, write_json
from atlas_rag.domain.models import Chunk, Document, DocumentSummary


class IndexRegistry:
    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.registry_dir = self.root_dir / "registry"
        self.documents_path = self.registry_dir / "documents.json"
        self.chunks_path = self.registry_dir / "chunks.json"

        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.registry_dir.mkdir(parents=True, exist_ok=True)

        self._documents = read_json(self.documents_path, {})
        self._chunks = read_json(self.chunks_path, {})

    def persist(self) -> None:
        write_json(self.documents_path, self._documents)
        write_json(self.chunks_path, self._chunks)

    def upsert_document(self, document: Document, chunks: list[Chunk]) -> None:
        self.delete_document(document.document_id)
        self._documents[document.document_id] = document.model_dump(mode="json")
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk.model_dump(mode="json")
        self.persist()

    def delete_document(self, document_id: str) -> None:
        if document_id in self._documents:
            del self._documents[document_id]
        to_delete = [chunk_id for chunk_id, payload in self._chunks.items() if payload["document_id"] == document_id]
        for chunk_id in to_delete:
            del self._chunks[chunk_id]
        self.persist()

    def get_document(self, document_id: str) -> Document | None:
        payload = self._documents.get(document_id)
        return Document(**payload) if payload else None

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        payload = self._chunks.get(chunk_id)
        return Chunk(**payload) if payload else None

    def list_documents(self) -> list[DocumentSummary]:
        summaries = []
        for document_id, payload in self._documents.items():
            chunk_count = len(self.chunk_ids_for_document(document_id, indexable_only=True))
            summaries.append(
                DocumentSummary(
                    document_id=document_id,
                    title=payload["title"],
                    source_uri=payload["source_uri"],
                    chunk_count=chunk_count,
                    checksum=payload["checksum"],
                )
            )
        return sorted(summaries, key=lambda item: item.document_id)

    def list_chunks(self, indexable_only: bool = False) -> list[Chunk]:
        chunks = [Chunk(**payload) for payload in self._chunks.values()]
        if indexable_only:
            chunks = [chunk for chunk in chunks if chunk.metadata.get("indexable")]
        return sorted(chunks, key=lambda chunk: chunk.order)

    def chunk_ids_for_document(self, document_id: str, indexable_only: bool = False) -> list[str]:
        chunk_ids = []
        for chunk_id, payload in self._chunks.items():
            if payload["document_id"] != document_id:
                continue
            if indexable_only and not payload["metadata"].get("indexable"):
                continue
            chunk_ids.append(chunk_id)
        return sorted(chunk_ids)

    def get_parent_chunk(self, child_chunk: Chunk) -> Chunk | None:
        if not child_chunk.parent_id:
            return None
        return self.get_chunk(child_chunk.parent_id)

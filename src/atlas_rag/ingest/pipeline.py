from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

from atlas_rag.domain.models import IngestionSummary
from atlas_rag.indexing.embeddings import EmbeddingProvider
from atlas_rag.indexing.registry import IndexRegistry
from atlas_rag.indexing.sparse_store import BM25SparseStore
from atlas_rag.indexing.vector_store import BaseVectorStore
from atlas_rag.ingest.chunkers import ParentChildChunker
from atlas_rag.ingest.enrichment import enrich_chunks, enrich_document
from atlas_rag.ingest.loaders import DocumentLoader

logger = logging.getLogger(__name__)


class IngestionPipeline:
    def __init__(
        self,
        loader: DocumentLoader,
        chunker: ParentChildChunker,
        embedder: EmbeddingProvider,
        vector_store: BaseVectorStore,
        sparse_store: BM25SparseStore,
        registry: IndexRegistry,
    ) -> None:
        self.loader = loader
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store
        self.sparse_store = sparse_store
        self.registry = registry

    def ingest(self, paths: Sequence[str | Path]) -> IngestionSummary:
        documents = self.loader.load_paths(list(paths))
        total_chunks = 0
        indexable_chunks = 0
        ingested_ids: list[str] = []

        for document in documents:
            document = enrich_document(document)
            chunks = enrich_chunks(self.chunker.chunk(document))
            dense_chunks = [chunk for chunk in chunks if chunk.metadata.get("indexable")]

            old_chunk_ids = self.registry.chunk_ids_for_document(document.document_id, indexable_only=True)
            if old_chunk_ids:
                self.vector_store.delete(old_chunk_ids)
                self.sparse_store.delete(old_chunk_ids)

            self.registry.upsert_document(document, chunks)

            if dense_chunks:
                embeddings = self.embedder.embed_texts([chunk.text for chunk in dense_chunks])
                self.vector_store.upsert(dense_chunks, embeddings)
                self.sparse_store.upsert(dense_chunks)

            total_chunks += len(chunks)
            indexable_chunks += len(dense_chunks)
            ingested_ids.append(document.document_id)
            logger.info(
                "Ingested document_id=%s chunks=%s indexable_chunks=%s",
                document.document_id,
                len(chunks),
                len(dense_chunks),
            )

        return IngestionSummary(
            documents_ingested=len(documents),
            chunks_created=total_chunks,
            indexable_chunks=indexable_chunks,
            document_ids=ingested_ids,
        )

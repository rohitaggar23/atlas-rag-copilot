from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from atlas_rag.core.settings import Settings
from atlas_rag.core.utils import cosine_similarity
from atlas_rag.domain.models import Chunk


@dataclass
class VectorSearchHit:
    chunk_id: str
    score: float


class BaseVectorStore:
    def upsert(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        raise NotImplementedError

    def delete(self, chunk_ids: Sequence[str]) -> None:
        raise NotImplementedError

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[VectorSearchHit]:
        raise NotImplementedError


class LocalNumpyVectorStore(BaseVectorStore):
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.ids_path = self.directory / "ids.json"
        self.matrix_path = self.directory / "embeddings.npy"
        self.directory.mkdir(parents=True, exist_ok=True)

        self._ids: list[str] = []
        self._matrix = np.zeros((0, 0), dtype=np.float32)
        self._load()

    def _load(self) -> None:
        if self.ids_path.exists():
            self._ids = json.loads(self.ids_path.read_text(encoding="utf-8"))
        if self.matrix_path.exists():
            self._matrix = np.load(self.matrix_path)
        if self._matrix.size == 0 and self._ids:
            self._ids = []

    def _persist(self) -> None:
        self.ids_path.write_text(json.dumps(self._ids, ensure_ascii=False, indent=2), encoding="utf-8")
        np.save(self.matrix_path, self._matrix)

    def upsert(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) == 0:
            return
        if embeddings.shape[0] != len(chunks):
            raise ValueError("Embeddings row count must match number of chunks.")

        id_to_index = {chunk_id: idx for idx, chunk_id in enumerate(self._ids)}
        rows_to_keep = [True] * len(self._ids)
        for chunk in chunks:
            if chunk.chunk_id in id_to_index:
                rows_to_keep[id_to_index[chunk.chunk_id]] = False

        if self._matrix.size != 0 and rows_to_keep:
            self._matrix = self._matrix[np.asarray(rows_to_keep, dtype=bool)]
        self._ids = [chunk_id for keep, chunk_id in zip(rows_to_keep, self._ids) if keep]

        if self._matrix.size == 0:
            self._matrix = embeddings.astype(np.float32)
        else:
            self._matrix = np.vstack([self._matrix, embeddings.astype(np.float32)])

        self._ids.extend(chunk.chunk_id for chunk in chunks)
        self._persist()

    def delete(self, chunk_ids: Sequence[str]) -> None:
        chunk_ids = set(chunk_ids)
        if not chunk_ids or not self._ids:
            return
        mask = np.asarray([chunk_id not in chunk_ids for chunk_id in self._ids], dtype=bool)
        self._ids = [chunk_id for chunk_id in self._ids if chunk_id not in chunk_ids]
        if self._matrix.size != 0:
            self._matrix = self._matrix[mask]
        self._persist()

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[VectorSearchHit]:
        if self._matrix.size == 0 or not self._ids:
            return []
        scores = cosine_similarity(self._matrix, query_embedding.astype(np.float32))
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            VectorSearchHit(chunk_id=self._ids[index], score=float(scores[index]))
            for index in top_indices
        ]


class QdrantVectorStore(BaseVectorStore):
    def __init__(self, url: str, collection_name: str, vector_size: int) -> None:
        try:
            from qdrant_client import QdrantClient  # type: ignore
            from qdrant_client.http import models as rest  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "qdrant-client is required for Qdrant support. Install with `pip install .[qdrant]`."
            ) from exc
        self.client = QdrantClient(url=url)
        self.rest = rest
        self.collection_name = collection_name
        collections = {collection.name for collection in self.client.get_collections().collections}
        if collection_name not in collections:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=rest.VectorParams(size=vector_size, distance=rest.Distance.COSINE),
            )

    def upsert(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) == 0:
            return
        points = []
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            points.append(
                self.rest.PointStruct(
                    id=chunk.chunk_id,
                    vector=embedding.tolist(),
                    payload={
                        "document_id": chunk.document_id,
                        "parent_id": chunk.parent_id,
                        "title": chunk.title,
                        "section": chunk.section,
                    },
                )
            )
        self.client.upsert(collection_name=self.collection_name, points=points)

    def delete(self, chunk_ids: Sequence[str]) -> None:
        if not chunk_ids:
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=self.rest.PointIdsList(points=list(chunk_ids)),
        )

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[VectorSearchHit]:
        hits = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding.tolist(),
            limit=top_k,
        )
        return [VectorSearchHit(chunk_id=str(hit.id), score=float(hit.score)) for hit in hits]


def build_vector_store(settings: Settings) -> BaseVectorStore:
    backend = settings.vector_store_backend.lower()
    if backend == "local":
        return LocalNumpyVectorStore(directory=settings.index_dir / "dense")
    if backend == "qdrant":
        return QdrantVectorStore(
            url=settings.qdrant_url,
            collection_name=settings.qdrant_collection,
            vector_size=settings.embedding_dim,
        )
    raise ValueError(f"Unsupported vector store backend: {settings.vector_store_backend}")

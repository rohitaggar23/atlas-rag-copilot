from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from atlas_rag.core.settings import Settings
from atlas_rag.core.utils import tokenize


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0]


class HashEmbeddingProvider(EmbeddingProvider):
    def __init__(self, dimension: int = 768) -> None:
        self.dimension = dimension

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row_index, text in enumerate(texts):
            vector = np.zeros(self.dimension, dtype=np.float32)
            for token in tokenize(text):
                digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
                index = int(digest[:8], 16) % self.dimension
                vector[index] += 1.0
            norm = np.linalg.norm(vector)
            matrix[row_index] = vector / norm if norm > 0 else vector
        return matrix


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "sentence-transformers is required for sentence transformer embeddings. "
                "Install with `pip install .[models]`."
            ) from exc
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class RemoteEmbeddingProvider(EmbeddingProvider):
    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        import requests

        self.requests = requests
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        response = self.requests.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": list(texts)},
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
        vectors = [row["embedding"] for row in payload["data"]]
        return np.asarray(vectors, dtype=np.float32)


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    provider = settings.embedding_provider.lower()
    if provider == "hash":
        return HashEmbeddingProvider(dimension=settings.embedding_dim)
    if provider == "sentence_transformer":
        return SentenceTransformerEmbeddingProvider(settings.sentence_transformer_model)
    if provider == "remote":
        if not settings.remote_api_key:
            raise ValueError("ATLAS_REMOTE_API_KEY or remote_api_key must be set for remote embeddings.")
        return RemoteEmbeddingProvider(
            base_url=settings.remote_base_url,
            api_key=settings.remote_api_key,
            model=settings.llm_model,
        )
    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")

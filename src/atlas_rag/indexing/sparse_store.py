from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from atlas_rag.core.utils import tokenize
from atlas_rag.domain.models import Chunk


@dataclass
class SparseSearchHit:
    chunk_id: str
    score: float


class BM25SparseStore:
    def __init__(self, directory: str | Path, k1: float = 1.5, b: float = 0.75) -> None:
        self.directory = Path(directory)
        self.payload_path = self.directory / "bm25.json"
        self.directory.mkdir(parents=True, exist_ok=True)

        self.k1 = k1
        self.b = b
        self.documents: dict[str, list[str]] = {}
        self.frequencies: dict[str, dict[str, int]] = {}
        self.document_lengths: dict[str, int] = {}
        self.document_frequency: Counter[str] = Counter()

        self._load()

    def _load(self) -> None:
        if not self.payload_path.exists():
            return
        payload = json.loads(self.payload_path.read_text(encoding="utf-8"))
        self.documents = {key: value for key, value in payload.get("documents", {}).items()}
        self.frequencies = {
            key: {term: int(count) for term, count in value.items()}
            for key, value in payload.get("frequencies", {}).items()
        }
        self.document_lengths = {
            key: int(value) for key, value in payload.get("document_lengths", {}).items()
        }
        self.document_frequency = Counter(
            {key: int(value) for key, value in payload.get("document_frequency", {}).items()}
        )

    def _persist(self) -> None:
        payload = {
            "documents": self.documents,
            "frequencies": self.frequencies,
            "document_lengths": self.document_lengths,
            "document_frequency": dict(self.document_frequency),
        }
        self.payload_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @property
    def avg_doc_length(self) -> float:
        if not self.document_lengths:
            return 0.0
        return sum(self.document_lengths.values()) / len(self.document_lengths)

    def delete(self, chunk_ids: Sequence[str]) -> None:
        for chunk_id in chunk_ids:
            tokens = self.documents.pop(chunk_id, None)
            self.frequencies.pop(chunk_id, None)
            self.document_lengths.pop(chunk_id, None)
            if not tokens:
                continue
        self._rebuild_document_frequency()
        self._persist()

    def upsert(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return
        self.delete([chunk.chunk_id for chunk in chunks])
        for chunk in chunks:
            tokens = tokenize(chunk.text)
            self.documents[chunk.chunk_id] = tokens
            self.frequencies[chunk.chunk_id] = dict(Counter(tokens))
            self.document_lengths[chunk.chunk_id] = len(tokens)
        self._rebuild_document_frequency()
        self._persist()

    def _rebuild_document_frequency(self) -> None:
        self.document_frequency = Counter()
        for tokens in self.documents.values():
            for term in set(tokens):
                self.document_frequency[term] += 1

    def _idf(self, term: str) -> float:
        num_docs = max(1, len(self.documents))
        df = self.document_frequency.get(term, 0)
        return math.log(1 + (num_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int) -> list[SparseSearchHit]:
        query_terms = tokenize(query)
        if not query_terms:
            return []

        scores: dict[str, float] = {}
        avgdl = max(self.avg_doc_length, 1.0)
        for chunk_id, freqs in self.frequencies.items():
            score = 0.0
            dl = max(self.document_lengths.get(chunk_id, 0), 1)
            for term in query_terms:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf(term)
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / avgdl)
                score += idf * numerator / denominator
            if score > 0:
                scores[chunk_id] = score

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [SparseSearchHit(chunk_id=chunk_id, score=float(score)) for chunk_id, score in ranked]

from __future__ import annotations

from collections import Counter

from atlas_rag.core.utils import STOPWORDS, tokenize
from atlas_rag.domain.models import Chunk, Document
from atlas_rag.ingest.parser import collect_headings


def enrich_document(document: Document) -> Document:
    headings = collect_headings(document.text)
    document.metadata.update(
        {
            "word_count": len(document.text.split()),
            "heading_count": len(headings),
            "headings": headings,
        }
    )
    return document


def extract_keyphrases(text: str, top_n: int = 8) -> list[str]:
    tokens = [token for token in tokenize(text) if token not in STOPWORDS and len(token) > 2]
    counts = Counter(tokens)
    return [token for token, _ in counts.most_common(top_n)]


def enrich_chunks(chunks: list[Chunk]) -> list[Chunk]:
    enriched: list[Chunk] = []
    for chunk in chunks:
        chunk.metadata["keyphrases"] = extract_keyphrases(chunk.text)
        chunk.metadata["char_count"] = len(chunk.text)
        enriched.append(chunk)
    return enriched

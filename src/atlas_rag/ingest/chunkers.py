from __future__ import annotations

import re
from typing import Iterable

from atlas_rag.core.utils import estimate_tokens
from atlas_rag.domain.models import Chunk, Document
from atlas_rag.ingest.parser import split_into_sections


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    windows: list[str] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                windows.append(current)
            current = sentence[:max_chars]
    if current:
        windows.append(current)
    return windows


def _window_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= max_chars:
            units.append(paragraph)
        else:
            units.extend(_split_long_paragraph(paragraph, max_chars=max_chars))

    windows: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}".strip() if current else unit
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            windows.append(current)
            overlap = current[-overlap_chars:] if overlap_chars > 0 else ""
            current = f"{overlap}\n\n{unit}".strip()
        else:
            windows.append(unit[:max_chars])
    if current:
        windows.append(current)
    return windows


class ParentChildChunker:
    def __init__(
        self,
        parent_chunk_size_chars: int = 2600,
        child_chunk_size_chars: int = 1000,
        overlap_chars: int = 160,
    ) -> None:
        self.parent_chunk_size_chars = parent_chunk_size_chars
        self.child_chunk_size_chars = child_chunk_size_chars
        self.overlap_chars = overlap_chars

    def chunk(self, document: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        order = 0
        parent_counter = 0

        for section_title, section_text in split_into_sections(document.text):
            parent_windows = _window_text(
                section_text,
                max_chars=self.parent_chunk_size_chars,
                overlap_chars=self.overlap_chars,
            )
            for parent_text in parent_windows:
                parent_id = f"{document.document_id}::p{parent_counter}"
                parent_chunk = Chunk(
                    chunk_id=parent_id,
                    document_id=document.document_id,
                    parent_id=None,
                    title=document.title,
                    section=section_title,
                    text=parent_text,
                    order=order,
                    token_count=estimate_tokens(parent_text),
                    metadata={
                        "level": "parent",
                        "indexable": False,
                    },
                )
                chunks.append(parent_chunk)
                order += 1

                child_windows = _window_text(
                    parent_text,
                    max_chars=self.child_chunk_size_chars,
                    overlap_chars=self.overlap_chars,
                )
                for child_counter, child_text in enumerate(child_windows):
                    child_id = f"{parent_id}::c{child_counter}"
                    child_chunk = Chunk(
                        chunk_id=child_id,
                        document_id=document.document_id,
                        parent_id=parent_id,
                        title=document.title,
                        section=section_title,
                        text=child_text,
                        order=order,
                        token_count=estimate_tokens(child_text),
                        metadata={
                            "level": "child",
                            "indexable": True,
                        },
                    )
                    chunks.append(child_chunk)
                    order += 1

                parent_counter += 1
        return chunks

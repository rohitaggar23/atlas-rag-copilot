from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field


class RetrievalExample(BaseModel):
    query: str
    expected_document_ids: list[str]
    notes: str | None = None


class AnswerExample(BaseModel):
    query: str
    reference_answer: str
    required_keywords: list[str] = Field(default_factory=list)
    notes: str | None = None


def _load_jsonl(path: str | Path) -> list[dict]:
    payloads = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            payloads.append(json.loads(line))
    return payloads


def load_retrieval_examples(path: str | Path) -> list[RetrievalExample]:
    return [RetrievalExample(**payload) for payload in _load_jsonl(path)]


def load_answer_examples(path: str | Path) -> list[AnswerExample]:
    return [AnswerExample(**payload) for payload in _load_jsonl(path)]

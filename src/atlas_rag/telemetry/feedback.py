from __future__ import annotations

from pathlib import Path

from atlas_rag.core.utils import append_jsonl, read_jsonl
from atlas_rag.domain.models import FeedbackRecord


class FeedbackStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, record: FeedbackRecord) -> None:
        append_jsonl(self.path, record.model_dump(mode="json"))

    def list_recent(self, limit: int = 50) -> list[FeedbackRecord]:
        payloads = read_jsonl(self.path)[-limit:]
        return [FeedbackRecord(**payload) for payload in payloads]

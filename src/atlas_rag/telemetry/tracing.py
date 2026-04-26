from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Any, Iterator

from atlas_rag.core.utils import append_jsonl, utcnow


class JsonlTraceStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def span(self, name: str, **metadata: Any) -> Iterator[dict[str, Any]]:
        start = perf_counter()
        mutable_state: dict[str, Any] = {}
        error: str | None = None
        try:
            yield mutable_state
        except Exception as exc:
            error = str(exc)
            raise
        finally:
            payload = {
                "timestamp": utcnow(),
                "span": name,
                "duration_ms": round((perf_counter() - start) * 1000, 2),
                "metadata": metadata,
                "state": mutable_state,
                "error": error,
            }
            append_jsonl(self.path, payload)

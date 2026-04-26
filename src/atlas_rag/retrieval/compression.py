from __future__ import annotations

from atlas_rag.core.utils import estimate_tokens
from atlas_rag.domain.models import Chunk, RetrievedChunk
from atlas_rag.indexing.registry import IndexRegistry


class ContextCompressor:
    def __init__(self, registry: IndexRegistry) -> None:
        self.registry = registry

    def compress(self, results: list[RetrievedChunk], max_context_tokens: int) -> list[RetrievedChunk]:
        selected: list[RetrievedChunk] = []
        consumed_tokens = 0
        seen_anchors: set[str] = set()

        for result in results:
            anchor_id = result.chunk.parent_id or result.chunk.chunk_id
            if anchor_id in seen_anchors:
                continue

            candidate_chunk = self._promote_if_possible(result.chunk, max_context_tokens - consumed_tokens)
            token_count = candidate_chunk.token_count or estimate_tokens(candidate_chunk.text)
            if consumed_tokens + token_count > max_context_tokens:
                continue

            selected_result = result.model_copy(deep=True)
            selected_result.chunk = candidate_chunk
            selected.append(selected_result)
            seen_anchors.add(anchor_id)
            consumed_tokens += token_count

        return selected

    def _promote_if_possible(self, chunk: Chunk, remaining_budget: int) -> Chunk:
        if not chunk.parent_id:
            return chunk
        parent = self.registry.get_parent_chunk(chunk)
        if parent and parent.token_count <= remaining_budget:
            return parent
        return chunk

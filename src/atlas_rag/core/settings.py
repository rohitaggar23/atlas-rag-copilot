from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from atlas_rag.core.utils import merge_dicts


class Settings(BaseModel):
    app_name: str = "AtlasRAG"
    config_name: str = "dev"

    workspace_dir: Path = Path(".atlas_rag")
    index_dir: Path = Path(".atlas_rag/index")
    log_dir: Path = Path(".atlas_rag/logs")
    feedback_path: Path = Path(".atlas_rag/feedback/feedback.jsonl")
    trace_path: Path = Path(".atlas_rag/logs/traces.jsonl")

    embedding_provider: str = "hash"
    embedding_dim: int = 768
    sentence_transformer_model: str = "BAAI/bge-large-en-v1.5"

    vector_store_backend: str = "local"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "atlas_rag_chunks"

    sparse_store_backend: str = "bm25"

    llm_provider: str = "extractive"
    llm_model: str = "offline-extractive"
    remote_base_url: str = "https://api.example.com/v1"
    remote_api_key: str | None = None

    reranker_provider: str = "lexical"
    cross_encoder_model: str = "BAAI/bge-reranker-large"

    default_top_k: int = 10
    dense_top_k: int = 24
    sparse_top_k: int = 24
    rerank_top_k: int = 12
    max_context_tokens: int = 2200

    parent_chunk_size_chars: int = 2600
    child_chunk_size_chars: int = 1000
    chunk_overlap_chars: int = 160

    response_max_citations: int = 6
    rrf_k: int = 60
    hybrid_alpha: float = 0.55
    default_multi_query: bool = True
    default_hyde: bool = False
    enable_query_decomposition: bool = True

    log_level: str = "INFO"

    model_config = {"arbitrary_types_allowed": True}

    def ensure_directories(self) -> "Settings":
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        return self


def _read_yaml(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    file_path = Path(path)
    if not file_path.exists():
        return {}
    with file_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _apply_env_overrides(payload: dict[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    for field_name, field_info in Settings.model_fields.items():
        env_key = f"ATLAS_{field_name.upper()}"
        if env_key not in os.environ:
            continue
        raw = os.environ[env_key]
        annotation = field_info.annotation
        if annotation in {int, int | None}:
            result[field_name] = int(raw)
        elif annotation in {float, float | None}:
            result[field_name] = float(raw)
        elif annotation in {bool, bool | None}:
            result[field_name] = raw.strip().lower() in {"1", "true", "yes", "on"}
        elif annotation in {Path, Path | None}:
            result[field_name] = Path(raw)
        else:
            result[field_name] = raw
    return result


def load_settings(config_path: str | None = None) -> Settings:
    explicit = _read_yaml(config_path)
    env_config_path = os.getenv("ATLAS_RAG_CONFIG")
    env_file = _read_yaml(env_config_path)
    merged = merge_dicts(explicit, env_file)
    merged = _apply_env_overrides(merged)
    settings = Settings(**merged)
    return settings.ensure_directories()

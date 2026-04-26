import os
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from atlas_rag.container import build_container


def _make_config(tmp_path: Path) -> Path:
    config = {
        "workspace_dir": str(tmp_path / ".atlas_rag"),
        "index_dir": str(tmp_path / ".atlas_rag" / "index"),
        "log_dir": str(tmp_path / ".atlas_rag" / "logs"),
        "feedback_path": str(tmp_path / ".atlas_rag" / "feedback" / "feedback.jsonl"),
        "trace_path": str(tmp_path / ".atlas_rag" / "logs" / "traces.jsonl"),
        "embedding_provider": "hash",
        "vector_store_backend": "local",
        "sparse_store_backend": "bm25",
        "llm_provider": "extractive",
        "reranker_provider": "lexical",
    }
    config_path = tmp_path / "test.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path


def test_pipeline_and_api_round_trip(tmp_path: Path, monkeypatch):
    config_path = _make_config(tmp_path)
    build_container.cache_clear()
    container = build_container(str(config_path))

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "policy.md").write_text(
        "# Policy\n\nA red-team review is mandatory before launch for externally facing systems.",
        encoding="utf-8",
    )
    summary = container.ingestion_pipeline.ingest([corpus_dir])
    assert summary.documents_ingested == 1
    assert summary.indexable_chunks >= 1

    monkeypatch.setenv("ATLAS_RAG_CONFIG", str(config_path))
    build_container.cache_clear()
    from atlas_rag.api.main import create_app

    app = create_app()
    client = TestClient(app)

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["documents"] == 1

    answer = client.post(
        "/api/v1/ask",
        json={"query": "When is a red-team review mandatory?", "top_k": 4},
    )
    assert answer.status_code == 200
    assert "red-team review" in answer.json()["answer"].lower()

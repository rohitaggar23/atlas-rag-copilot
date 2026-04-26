from __future__ import annotations

import json
import os
from pathlib import Path

import typer

from atlas_rag.container import build_container
from atlas_rag.domain.models import SearchOptions

app = typer.Typer(add_completion=False, no_args_is_help=True, help="AtlasRAG CLI")


def _print(payload) -> None:
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump(mode="json")
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


@app.command()
def ingest(
    paths: list[Path] = typer.Argument(..., help="One or more files or directories to ingest."),
    config: str = typer.Option("configs/dev.yaml", help="Path to YAML config."),
) -> None:
    build_container.cache_clear()
    container = build_container(config)
    summary = container.ingestion_pipeline.ingest(paths)
    _print(summary)


@app.command()
def ask(
    query: str = typer.Argument(..., help="User question."),
    config: str = typer.Option("configs/dev.yaml", help="Path to YAML config."),
    top_k: int = typer.Option(8, help="Number of context chunks to keep."),
    multi_query: bool = typer.Option(True, help="Enable multi-query expansion."),
    hyde: bool = typer.Option(False, help="Enable hypothetical answer retrieval."),
) -> None:
    build_container.cache_clear()
    container = build_container(config)
    result = container.generation_service.answer(
        query,
        options=SearchOptions(
            top_k=top_k,
            use_multi_query=multi_query,
            use_hyde=hyde,
        ),
    )
    _print(result)


@app.command()
def retrieve(
    query: str = typer.Argument(..., help="User question."),
    config: str = typer.Option("configs/dev.yaml", help="Path to YAML config."),
    top_k: int = typer.Option(10, help="How many candidates to return."),
) -> None:
    build_container.cache_clear()
    container = build_container(config)
    bundle = container.retrieval_service.retrieve(
        query,
        options=SearchOptions(top_k=top_k, compress_context=False),
    )
    payload = {
        "query": query,
        "query_variants": bundle.query_variants,
        "diagnostics": bundle.diagnostics,
        "results": [result.model_dump(mode="json") for result in bundle.candidates[:top_k]],
    }
    _print(payload)


@app.command(name="eval")
def evaluate(
    config: str = typer.Option("configs/dev.yaml", help="Path to YAML config."),
    retrieval_dataset: Path = typer.Option(
        Path("data/eval/retrieval_eval.jsonl"),
        help="Path to retrieval dataset JSONL.",
    ),
    answer_dataset: Path = typer.Option(
        Path("data/eval/answer_eval.jsonl"),
        help="Path to answer dataset JSONL.",
    ),
    top_k: int = typer.Option(5, help="k for retrieval metrics."),
) -> None:
    build_container.cache_clear()
    container = build_container(config)
    payload = container.evaluation_runner.run_all(
        retrieval_dataset_path=retrieval_dataset,
        answer_dataset_path=answer_dataset,
        top_k=top_k,
    )
    _print(payload)

@app.command()
def serve(
    config: str = typer.Option("configs/dev.yaml", help="Path to YAML config."),
    host: str = typer.Option("0.0.0.0", help="Bind host."),
    port: int = typer.Option(8000, help="Bind port."),
    reload: bool = typer.Option(False, help="Enable auto-reload."),
) -> None:
    os.environ["ATLAS_RAG_CONFIG"] = config
    import uvicorn

    uvicorn.run("atlas_rag.api.main:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()

from atlas_rag.container import build_container

if __name__ == "__main__":
    build_container.cache_clear()
    container = build_container("configs/dev.yaml")
    summary = container.ingestion_pipeline.ingest(["data/sample_corpus"])
    print(summary.model_dump_json(indent=2))

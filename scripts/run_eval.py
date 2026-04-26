from atlas_rag.container import build_container

if __name__ == "__main__":
    build_container.cache_clear()
    container = build_container("configs/dev.yaml")
    summary = container.evaluation_runner.run_all(
        retrieval_dataset_path="data/eval/retrieval_eval.jsonl",
        answer_dataset_path="data/eval/answer_eval.jsonl",
        top_k=5,
    )
    print(summary)

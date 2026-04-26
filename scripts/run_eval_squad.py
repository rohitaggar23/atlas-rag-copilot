#!/usr/bin/env python
import json
import sys
from pathlib import Path
import subprocess

repo = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo / "src"))

from atlas_rag.container import build_container
from atlas_rag.core.settings import Settings

settings = Settings(
    config_name="dev",
    workspace_dir=repo / ".atlas_rag",
    index_dir=repo / ".atlas_rag" / "index",
    log_dir=repo / ".atlas_rag" / "logs",
    feedback_path=repo / ".atlas_rag" / "feedback" / "feedback.jsonl",
    trace_path=repo / ".atlas_rag" / "logs" / "traces.jsonl",
)

container = build_container(settings)

retrieval_dataset = repo / "data" / "eval" / "squad_v2_subset_retrieval.jsonl"
answer_dataset = repo / "data" / "eval" / "squad_v2_subset_answer.jsonl"
output_file = repo / "data" / "eval" / "squad_v2_subset_results.json"

print(f"Running evaluation with:")
print(f"  Retrieval dataset: {retrieval_dataset}")
print(f"  Answer dataset: {answer_dataset}")
print(f"  Output file: {output_file}")

try:
    result = container.evaluation_runner.run_all(
        retrieval_dataset_path=retrieval_dataset,
        answer_dataset_path=answer_dataset,
        top_k=5,
    )
    
    output_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n✓ Evaluation complete. Results written to {output_file}")
    print(json.dumps(result, indent=2)[:2000])
except Exception as e:
    print(f"ERROR: {e}", file=sys.stderr)
    import traceback
    traceback.print_exc()
    sys.exit(1)

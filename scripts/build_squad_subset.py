import json
import re
from pathlib import Path
from datasets import load_dataset

repo = Path(__file__).resolve().parent.parent
corpus_dir = repo / "data" / "squad_v2_subset_corpus"
corpus_dir.mkdir(parents=True, exist_ok=True)
retrieval_file = repo / "data" / "eval" / "squad_v2_subset_retrieval.jsonl"
answer_file = repo / "data" / "eval" / "squad_v2_subset_answer.jsonl"

print("Loading SQuAD subset")
dataset = load_dataset("rajpurkar/squad_v2", split="train[:12000]")
print(f"Loaded {len(dataset)} examples")

answerable = dataset.filter(lambda example: len(example["answers"]["text"]) > 0)
print(f"Answerable examples: {len(answerable)}")

subset_size = min(2000, len(answerable))
selected = answerable.select(range(subset_size))
print(f"Using subset of {subset_size} answerable examples")

context_map = {}
retrieval_lines = []
answer_lines = []

for idx, example in enumerate(selected, start=1):
    context = example["context"].strip()
    if context not in context_map:
        doc_id = f"squad_context_{len(context_map) + 1:04d}"
        file_path = corpus_dir / f"{doc_id}.txt"
        file_path.write_text(context, encoding="utf-8")
        context_map[context] = doc_id
    else:
        doc_id = context_map[context]

    query = example["question"].replace("\n", " ").strip()
    answer = example["answers"]["text"][0].replace("\n", " ").strip()
    keywords = [w.lower() for w in re.findall(r"[A-Za-z0-9%+-]{4,}", answer)]
    if not keywords:
        keywords = [w.lower() for w in answer.split() if len(w) > 3]
    keywords = list(dict.fromkeys(keywords))[:5]

    retrieval_lines.append({"query": query, "expected_document_ids": [doc_id]})
    answer_lines.append({"query": query, "reference_answer": answer, "required_keywords": keywords})

print(f"Wrote {len(context_map)} unique context docs")

retrieval_file.write_text("\n".join(json.dumps(line, ensure_ascii=False) for line in retrieval_lines), encoding="utf-8")
answer_file.write_text("\n".join(json.dumps(line, ensure_ascii=False) for line in answer_lines), encoding="utf-8")
print(f"Wrote retrieval file: {retrieval_file}")
print(f"Wrote answer file: {answer_file}")

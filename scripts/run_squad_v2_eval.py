import subprocess
import sys
from pathlib import Path

repo = Path(__file__).resolve().parent.parent
python = Path(sys.executable)
result_path = repo / 'data' / 'eval' / 'squad_v2_subset_results_2.json'
err_path = repo / 'data' / 'eval' / 'squad_v2_subset_eval_err_2.txt'
cmd = [
    str(python),
    '-m',
    'atlas_rag.cli',
    'eval',
    '--config',
    'configs/dev.yaml',
    '--retrieval-dataset',
    'data/eval/squad_v2_subset_retrieval.jsonl',
    '--answer-dataset',
    'data/eval/squad_v2_subset_answer.jsonl',
]
print('Running:', ' '.join(cmd))
with result_path.open('w', encoding='utf-8') as out, err_path.open('w', encoding='utf-8') as err:
    result = subprocess.run(cmd, cwd=repo, stdout=out, stderr=err, text=True)
print('returncode', result.returncode)
print('result size', result_path.stat().st_size)
print('err size', err_path.stat().st_size)

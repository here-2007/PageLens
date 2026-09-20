"""Restored tools must accept configuration without importing optional GPU stacks."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = [
    'scripts/retrieval/data/batch_api.py',
    'scripts/retrieval/demo/retriever/query.py',
    *[f'scripts/retrieval/demo/ocr_pipeline/{mode}/demo.py'
      for mode in ['adjacent_merging', 'layout_preserving', 'pytesseract']],
    *[f'scripts/retrieval/file2img/{name}.py'
      for name in ['excel2pdf', 'pdf2img', 'ppt2pdf', 'txt2pdf', 'word2pdf']],
]


@pytest.mark.parametrize('tool', TOOLS)
def test_optional_tool_help_without_runtime_libraries(tool):
    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src')}
    result = subprocess.run([sys.executable, str(ROOT / tool), '--help'],
                            env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert 'usage:' in result.stdout


@pytest.mark.parametrize('launcher', [
    'scripts/training/run_grpo.sh',
    'third_party/rl_training/run_grpo.sh',
    'third_party/rl_training/examples/run_grpo.sh',
])
def test_grpo_launcher_resolves_paths_before_changing_directory(tmp_path, launcher):
    for filename in ['train.jsonl', 'validation.jsonl']:
        (tmp_path / filename).write_text('{}\n')
    model = tmp_path / 'model'
    model.mkdir()
    shim = tmp_path / 'python'
    shim.write_text(f'''#!{sys.executable}
import json, os, sys
if sys.argv[1:3] == ['-m', 'verl.trainer.main']:
    print(json.dumps({{'cwd': os.getcwd(), 'args': sys.argv[1:]}}))
else:
    os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])
''')
    shim.chmod(0o755)
    env = {**os.environ, 'PATH': str(tmp_path) + os.pathsep + os.environ['PATH'],
           'MODEL_PATH': str(model), 'TRAIN_FILE': str(tmp_path / 'train.jsonl'),
           'VAL_FILE': str(tmp_path / 'validation.jsonl'), 'IMAGE_DIR': str(tmp_path),
           'GPUS_PER_NODE': '2'}
    result = subprocess.run(['bash', str(ROOT / launcher)],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    call = json.loads(result.stdout)
    assert Path(call['cwd']) == ROOT / 'third_party/rl_training'
    assert f'data.train_files={tmp_path / "train.jsonl"}' in call['args']
    assert f'data.val_files={tmp_path / "validation.jsonl"}' in call['args']
    assert f'worker.actor.model.model_path={model}' in call['args']
    assert 'trainer.n_gpus_per_node=2' in call['args']


def test_sft_launcher_passes_configured_data_and_output(tmp_path):
    shim = tmp_path / 'llamafactory-cli'
    shim.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    shim.chmod(0o755)
    env = {**os.environ, 'PATH': str(tmp_path) + os.pathsep + os.environ['PATH'],
           'MODEL_PATH': 'example/model', 'TRAIN_DATA_DIR': str(tmp_path),
           'OUTPUT_DIR': str(tmp_path / 'output'), 'DATASET': 'my_documents'}
    result = subprocess.run(['bash', str(ROOT / 'scripts/training/full_sft.sh')],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    assert args[args.index('--model_name_or_path') + 1] == 'example/model'
    assert args[args.index('--dataset_dir') + 1] == str(tmp_path)
    assert args[args.index('--output_dir') + 1] == str(tmp_path / 'output')
    assert args[args.index('--dataset') + 1] == 'my_documents'

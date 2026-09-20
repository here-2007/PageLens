from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('module', ['pagelens.index', 'pagelens.answer', 'pagelens.evaluate', 'pagelens.predict'])
def test_help_does_not_load_models(module):
    result = subprocess.run([sys.executable, '-m', module, '--help'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'usage:' in result.stdout
    assert 'PageLens' in result.stdout


def test_prediction_refuses_existing_output_before_model_loading(tmp_path):
    output = tmp_path / 'predictions.jsonl'
    output.write_text('existing output\n')
    result = subprocess.run([
        sys.executable, '-m', 'pagelens.predict', '--input', str(tmp_path/'queries.jsonl'),
        '--image-dir', str(tmp_path), '--output', str(output)], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'Output already exists' in result.stderr
    assert output.read_text() == 'existing output\n'


def test_missing_pdf_directory_fails_before_model_loading(tmp_path):
    result = subprocess.run([
        sys.executable, '-m', 'pagelens.index', '--pdf-dir', str(tmp_path/'missing'),
        '--index', str(tmp_path/'index')], capture_output=True, text=True)
    assert result.returncode == 2
    assert 'existing --pdf-dir' in result.stderr
    assert 'torch' not in result.stderr


def test_evaluation_cli_writes_metrics(tmp_path):
    import json

    labels, predictions, metrics = [tmp_path/name for name in ['labels.jsonl', 'predictions.jsonl', 'metrics.json']]
    labels.write_text(json.dumps({'qid': 'q1', 'answer': ['ten'], 'is_sufficient': True}) + '\n')
    predictions.write_text(json.dumps({'qid': 'q1', 'pred': '<answer>ten</answer>'}) + '\n')
    result = subprocess.run([
        sys.executable, '-m', 'pagelens.evaluate', '--labels', str(labels),
        '--predictions', str(predictions), '--output', str(metrics)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(metrics.read_text())['global_em'] == 1.0

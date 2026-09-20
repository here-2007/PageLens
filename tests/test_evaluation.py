import json

import pytest

from pagelens.evaluate import evaluate_files, evaluate_predictions, load_records, run_evaluation
from pagelens.predict import parse_args


def write_jsonl(path, records):
    path.write_text(''.join(json.dumps(item) + '\n' for item in records))
    return path


@pytest.fixture
def labels(tmp_path):
    return write_jsonl(tmp_path / 'labels.jsonl', [
        {'qid': 'q1', 'answer': ['yes'], 'is_sufficient': True},
        {'qid': 'q2', 'answer': ['no'], 'is_sufficient': True}])


def test_missing_prediction_cannot_score_as_complete(labels, tmp_path):
    predictions = write_jsonl(tmp_path / 'predictions.jsonl', [{'qid': 'q1', 'pred': 'yes'}])
    with pytest.raises(ValueError, match='1 missing'):
        evaluate_files(labels, predictions)


def test_duplicate_prediction_is_rejected(labels, tmp_path):
    predictions = write_jsonl(tmp_path / 'predictions.jsonl', [{'qid': 'q1', 'pred': 'yes'}] * 2)
    with pytest.raises(ValueError, match='duplicate qid'):
        evaluate_files(labels, predictions)


def test_complete_predictions_join_by_id_and_keep_wrong_answers(labels, tmp_path):
    predictions = write_jsonl(tmp_path / 'predictions.jsonl', [
        {'qid': 'q2', 'pred': '<answer>yes</answer>'}, {'qid': 'q1', 'pred': 'yes'}])
    result = evaluate_files(labels, predictions)
    assert result['global_em'] == 0.5
    assert result['expected_queries'] == result['completed_queries'] == 2
    assert result['failed_queries'] == 0


def test_unknown_predictions_are_rejected(labels, tmp_path):
    predictions = write_jsonl(tmp_path / 'predictions.jsonl', [
        {'qid': 'q1', 'pred': 'yes'}, {'qid': 'q3', 'pred': 'no'}])
    with pytest.raises(ValueError, match='1 unexpected'):
        evaluate_files(labels, predictions)


def test_mismatched_sequence_lengths_are_rejected():
    with pytest.raises(ValueError, match='counts must match'):
        run_evaluation(['yes', 'yes'], [['yes']], [True, True])


def test_empty_exact_match_and_string_reference():
    assert evaluate_predictions('', [''])[0]['em'] == 1
    assert evaluate_predictions('the blue car', 'blue car')[0]['f1'] == 1


def test_custom_accuracy_is_distinguished_from_exact_match():
    metric, _ = evaluate_predictions('yes no', ['yes'])
    assert metric['acc'] == 1 and metric['em'] == 0


def test_prediction_defaults_are_valid_and_respect_gpu_selection(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    args = parse_args(['--input', 'queries.jsonl', '--image-dir', 'pages', '--output', 'predictions.jsonl'])
    import os
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '0'
    assert args.model_path == 'openbmb/EVisRAG-7B'
    assert args.method == 'evidence'


@pytest.mark.parametrize('topk', ['0', '6', '-1'])
def test_prediction_image_limit(topk):
    with pytest.raises(SystemExit):
        parse_args(['--input', 'queries.jsonl', '--image-dir', 'pages', '--output', 'predictions.jsonl', '--topk', topk])


@pytest.mark.parametrize('record', [[], {'qid': True}, {'qid': ''}])
def test_invalid_query_records_are_rejected(tmp_path, record):
    path = write_jsonl(tmp_path / 'invalid.jsonl', [record])
    with pytest.raises(ValueError):
        load_records(path)

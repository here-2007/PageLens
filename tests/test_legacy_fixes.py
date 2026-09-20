import argparse
import glob
import json
import logging
import os
import re
import string
from dataclasses import dataclass
from types import SimpleNamespace

import pytest


REWARD = 'third_party/rl_training/examples/reward_function/evidencecot.py'
GENERATE = 'scripts/retrieval/generate/generate.py'


@pytest.fixture
def rewards(source_definitions):
    names = ['normalize_answer_qa', 'f1_match', 'em_match', 'evidence_reward', 'accuracy_reward',
             'format_reward', 'soft_overlong_punishment', 'isObserve_punishment', 'isThink_punishment',
             'remove_evidence']
    return source_definitions(REWARD, names, {'re': re, 'string': string})


@pytest.mark.parametrize('prediction', ['1000', 'not 100', '100 and 200'])
def test_short_evidence_requires_exact_match(rewards, prediction):
    assert rewards['evidence_reward'](f'<evidence>[1]: {prediction}</evidence>',
                                     '<evidence>[1]: 100</evidence>') == 0


@pytest.mark.parametrize('count', [1, 3, 5, 6])
def test_evidence_reward_is_normalized(rewards, count):
    evidence = '<evidence>' + ' '.join(f'[{number}]: 100' for number in range(1, count + 1)) + '</evidence>'
    assert rewards['evidence_reward'](evidence, evidence) == 1


def test_reward_ablation_has_valid_signature(rewards):
    scores = rewards['remove_evidence']([{'response': '<answer>x</answer>',
                                        'ground_truth': '<answer>x</answer>', 'response_length': 300}])
    assert len(scores) == 1 and scores[0]['overlong'] == 0


@pytest.mark.parametrize('shards', [[{'weight': 1}, {}], [{'weight': 1}, None], [], [{}]])
def test_incomplete_checkpoint_shards_are_rejected(source_definitions, shards):
    fn = source_definitions('third_party/rl_training/scripts/model_merger.py', ['validate_shards'])['validate_shards']
    with pytest.raises(ValueError, match='shard'):
        fn(shards)


def test_complete_checkpoint_shards_are_accepted(source_definitions):
    fn = source_definitions('third_party/rl_training/scripts/model_merger.py', ['validate_shards'])['validate_shards']
    assert fn([{'weight': 1}, {'weight': 2}]) == {'weight'}


def test_local_parquet_directory_is_flat_and_empty_is_rejected(source_definitions, tmp_path):
    fn = source_definitions('src/pagelens_retrieval/driver/eval.py', ['setup_file'],
                            {'os': os, 'glob': glob, 'logger': logging.getLogger(__name__)})['setup_file']
    with pytest.raises(ValueError, match='does not contain'):
        fn(False, str(tmp_path))
    (tmp_path / 'a.parquet').touch()
    assert fn(False, str(tmp_path)) == [str(tmp_path / 'a.parquet')]


@pytest.mark.parametrize('value,expected', [('true', True), ('false', False)])
def test_legacy_oracle_flag_is_a_boolean(source_definitions, monkeypatch, value, expected):
    fn = source_definitions(GENERATE, ['parse_args'], {'argparse': argparse, 'os': os})['parse_args']
    monkeypatch.setattr('sys.argv', ['generate.py', '--model_name', 'MiniCPMV2.6', '--model_name_or_path', 'fixture',
                                    '--dataset_name', 'SlideVQA', '--rank', '0', '--world_size', '1',
                                    '--task_type', 'multi_image', '--use_positive_sample', value,
                                    '--slide-id-separator', '::'])
    assert fn().use_positive_sample is expected


@pytest.mark.parametrize('separator', ['::', '|', 'document-break'])
def test_slide_oracle_uses_explicit_separator(source_definitions, separator):
    fn = source_definitions(GENERATE, ['get_docid_and_doc_scores'])['get_docid_and_doc_scores']
    args = SimpleNamespace(use_positive_sample=True, dataset_name='SlideVQA',
                           task_type='weighted_selection', slide_id_separator=separator)
    query_id = separator.join(['deck_1', 'deck_2']) + 'query_number7'
    ids, scores = fn(args, query_id, {})
    assert ids == ['deck_1', 'deck_2']
    assert scores == [0.5, 0.5]


@pytest.mark.parametrize('separator', [None, ''])
def test_slide_oracle_rejects_missing_separator(source_definitions, separator):
    fn = source_definitions(GENERATE, ['get_docid_and_doc_scores'])['get_docid_and_doc_scores']
    args = SimpleNamespace(use_positive_sample=True, dataset_name='SlideVQA',
                           task_type='multi_image', slide_id_separator=separator)
    with pytest.raises(ValueError, match='slide-id-separator'):
        fn(args, 'deck_1query_number7', {})


@pytest.mark.parametrize('separator', [None, ''])
def test_slide_oracle_cli_requires_separator(source_definitions, monkeypatch, capsys, separator):
    fn = source_definitions(GENERATE, ['parse_args'], {'argparse': argparse, 'os': os})['parse_args']
    argv = ['generate.py', '--model_name', 'MiniCPMV2.6', '--model_name_or_path', 'fixture',
            '--dataset_name', 'SlideVQA', '--rank', '0', '--world_size', '1',
            '--task_type', 'multi_image', '--use_positive_sample', 'true']
    if separator is not None:
        argv += ['--slide-id-separator', separator]
    monkeypatch.setattr('sys.argv', argv)
    with pytest.raises(SystemExit) as error:
        fn()
    assert error.value.code == 2
    assert 'slide-id-separator' in capsys.readouterr().err


def test_retrieved_slide_documents_need_no_oracle_separator(source_definitions):
    fn = source_definitions(GENERATE, ['get_docid_and_doc_scores'])['get_docid_and_doc_scores']
    args = SimpleNamespace(use_positive_sample=False, dataset_name='SlideVQA', topk=2)
    ids, scores = fn(args, 'question', {'question': {'deck_2': 0.2, 'deck_1': 0.9}})
    assert ids == ['deck_1', 'deck_2']
    assert scores == [0.9, 0.2]


def test_default_checkpoint_directory_uses_pagelens(source_definitions, monkeypatch, tmp_path):
    namespace = source_definitions('third_party/rl_training/verl/trainer/config.py', ['TrainerConfig'],
                                   {'dataclass': dataclass, 'os': os})
    monkeypatch.chdir(tmp_path)
    config = namespace['TrainerConfig']()
    config.post_init()
    assert config.save_checkpoint_path == str(tmp_path / 'checkpoints/pagelens/demo')


def test_gpt_helper_receives_prepared_prompt(source_definitions):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='answer'))])

    fn = source_definitions(GENERATE, ['get_responds_text_gpt'])['get_responds_text_gpt']
    messages = [{'role': 'user', 'content': 'What does this page say?'}]
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert fn(client, messages, 20) == 'answer'
    assert calls[0]['messages'] == messages


def test_api_failures_remain_in_denominator(source_definitions, tmp_path):
    fn = source_definitions(GENERATE, ['write_results'], {'os': os, 'json': json})['write_results']
    fn(str(tmp_path), 'fixture', 1, 2, 1)
    result = json.loads((tmp_path / 'fixture_result.jsonl').read_text())
    assert result == {'Accuracy': 0.5, 'total_queries': 2, 'failed_queries': 1}

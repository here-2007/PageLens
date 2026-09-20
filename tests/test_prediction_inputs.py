import json

import pytest

from pagelens.predict import parse_args, prepare_messages


def prediction_args(tmp_path, records):
    path = tmp_path / 'queries.jsonl'
    path.write_text(''.join(json.dumps(record) + '\n' for record in records))
    return parse_args(['--input', str(path), '--image-dir', str(tmp_path),
                       '--output', str(tmp_path/'predictions.jsonl')])


def test_explicit_paths_preserve_external_model_and_prompt(tmp_path):
    (tmp_path / 'page.png').touch()
    args = prediction_args(tmp_path, [{'qid': 'q1', 'query': 'When is opening time?', 'image': ['page.png']}])
    messages, results = prepare_messages(args)
    assert args.model == 'evidence-7b'
    assert args.model_path == 'openbmb/EVisRAG-7B'
    assert results == [{'qid': 'q1', 'imgs': [str(tmp_path/'page.png')]}]
    assert 'When is opening time?' in messages[0][0]['content'][0]['text']


def test_duplicate_queries_are_rejected(tmp_path):
    (tmp_path / 'page.png').touch()
    record = {'qid': 'q1', 'query': 'Question', 'image': ['page.png']}
    args = prediction_args(tmp_path, [record, record])
    with pytest.raises(ValueError, match='Duplicate input qid'):
        prepare_messages(args)


@pytest.mark.parametrize('images', ['page.png', [123], [], ['missing.png']])
def test_invalid_image_inputs_are_rejected(tmp_path, images):
    args = prediction_args(tmp_path, [{'qid': 'q1', 'query': 'Question', 'image': images}])
    with pytest.raises(ValueError):
        prepare_messages(args)


def test_images_cannot_escape_declared_root(tmp_path):
    (tmp_path / 'outside.png').touch()
    image_dir = tmp_path / 'pages'
    image_dir.mkdir()
    args = prediction_args(image_dir, [{'qid': 'q1', 'query': 'Question', 'image': ['../outside.png']}])
    with pytest.raises(ValueError, match='missing page images'):
        prepare_messages(args)


def test_custom_checkpoint_path_is_not_renamed(tmp_path):
    args = parse_args(['--input', str(tmp_path/'queries.jsonl'), '--image-dir', str(tmp_path),
                       '--output', str(tmp_path/'predictions.jsonl'), '--model-path', 'owner/checkpoint'])
    assert args.model_path == 'owner/checkpoint'

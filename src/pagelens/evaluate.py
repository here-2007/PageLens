# Modified for PageLens: import-safe evaluation and strict prediction coverage.
"""Evaluate one complete PageLens prediction run without loading model libraries."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import string


def normalize_answer_qa(text):
    text = ''.join(ch for ch in text.lower() if ch not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def evaluate_predictions(output_info, labeled_answer, mode='qa'):
    if mode != 'qa':
        raise ValueError('Only qa scoring is supported.')
    if isinstance(labeled_answer, str):
        labeled_answer = [labeled_answer]
    if (not isinstance(labeled_answer, (list, tuple)) or not labeled_answer
            or not all(isinstance(value, str) for value in labeled_answer)):
        raise ValueError('Each query must have one or more string answers.')
    if not isinstance(output_info, str):
        raise ValueError('Predictions must be strings.')
    pred = normalize_answer_qa(output_info)
    metric = {'em': 0, 'acc': 0, 'f1': 0.0}
    for answer in labeled_answer:
        gold = normalize_answer_qa(answer)
        em = int(pred == gold)
        # Keep upstream token-subset accuracy for comparison; it is a custom metric.
        acc = int(set(gold.split()).issubset(pred.split())) if gold else em
        pred_tokens, gold_tokens = pred.split(), gold.split()
        common = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
        f1 = 2 * common / (len(pred_tokens) + len(gold_tokens)) if common else float(em)
        for key, value in [('em', em), ('acc', acc), ('f1', f1)]:
            metric[key] = max(metric[key], value)
    return metric, output_info


def run_evaluation(output_list, labeled_answer_list, is_sufficient_list):
    if not (len(output_list) == len(labeled_answer_list) == len(is_sufficient_list)):
        raise ValueError('Prediction, answer, and sufficiency counts must match.')
    if not output_list:
        raise ValueError('Cannot evaluate an empty run.')
    groups = {'global': [], 'issuff': [], 'unsuff': []}
    for output, answers, sufficient in zip(output_list, labeled_answer_list, is_sufficient_list):
        text = output if isinstance(output, str) else output.outputs[0].text
        if '<answer>' in text:
            text = text.split('<answer>', 1)[1].split('</answer>', 1)[0].strip()
        metric, _ = evaluate_predictions(text, answers)
        groups['global'].append(metric)
        groups['issuff' if sufficient else 'unsuff'].append(metric)
    result = {}
    for group, metrics in groups.items():
        result[f'cnt_{group}'] = len(metrics)
        for key in ['em', 'acc', 'f1']:
            result[f'{group}_{key}'] = sum(m[key] for m in metrics) / len(metrics) if metrics else 0.0
    result['accuracy_definition'] = 'custom normalized ground-truth token subset'
    return result


def load_records(path):
    records = {}
    with Path(path).open(encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f'{path}:{line_number}: each record must be a JSON object.')
            qid = item.get('qid')
            if not isinstance(qid, (str, int)) or isinstance(qid, bool) or qid == '':
                raise ValueError(f'{path}:{line_number}: qid must be a nonempty string or integer.')
            if qid in records:
                raise ValueError(f'{path}:{line_number}: duplicate qid {qid!r}.')
            records[qid] = item
    if not records:
        raise ValueError(f'{path}: no records found.')
    return records


def evaluate_files(labels_path, predictions_path):
    labels, predictions = load_records(labels_path), load_records(predictions_path)
    missing, unexpected = labels.keys() - predictions.keys(), predictions.keys() - labels.keys()
    if missing or unexpected:
        raise ValueError(f'Prediction coverage mismatch: {len(missing)} missing, {len(unexpected)} unexpected query IDs.')
    outputs, answers, sufficient = [], [], []
    for qid, label in labels.items():
        if not isinstance(label.get('is_sufficient'), bool):
            raise ValueError(f'Query {qid!r}: is_sufficient must be a Boolean.')
        prediction = predictions[qid]['pred']
        if not isinstance(prediction, str):
            raise ValueError(f'Query {qid!r}: prediction must be a string.')
        outputs.append(prediction)
        sufficient.append(label['is_sufficient'])
        answers.append(label['answer'] if label['is_sufficient'] else [
            'no relevant information', 'insufficient to answer', 'insufficient to answer the question'])
    result = run_evaluation(outputs, answers, sufficient)
    result.update(expected_queries=len(labels), completed_queries=len(predictions), failed_queries=0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, required=True, help='Benchmark label JSONL.')
    parser.add_argument('--predictions', type=Path, required=True, help='Prediction JSONL.')
    parser.add_argument('--output', type=Path, help='Write the complete metrics as JSON.')
    args = parser.parse_args()
    try:
        result = evaluate_files(args.labels, args.predictions)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'Evaluation failed: {error}\n')
    output = json.dumps(result, indent=2, allow_nan=False)
    print(output)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

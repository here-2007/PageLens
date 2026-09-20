# Modified for PageLens: portable arguments, validation, and unique prediction runs.
"""Generate PageLens benchmark predictions without appending duplicate runs."""

import argparse
import json
from pathlib import Path

from .prompts import evidence_prompt, evidence_prompt_oneshot, baseline, COCOT, CCOT, DDCOT

MODEL_PATHS = {
    'qwen3b': 'Qwen/Qwen2.5-VL-3B-Instruct',
    'qwen7b': 'Qwen/Qwen2.5-VL-7B-Instruct',
    'qwen32b': 'Qwen/Qwen2.5-VL-32B-Instruct',
    'qwen72b': 'Qwen/Qwen2.5-VL-72B-Instruct',
    'evidence-3b': 'openbmb/EVisRAG-3B',
    'evidence-7b': 'openbmb/EVisRAG-7B',
}
PROMPTS = {'COCOT': COCOT, 'CCOT': CCOT, 'DDCOT': DDCOT,
           'evidence-oneshot': evidence_prompt_oneshot, 'evidence': evidence_prompt}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='evidence-7b')
    parser.add_argument('--model-path', help='Explicit local checkpoint or Hugging Face model ID.')
    parser.add_argument('--revision', help='Pin the model and processor to a model commit.')
    parser.add_argument('--method', default='evidence', choices=['baseline', *PROMPTS])
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--topk', type=int, default=3)
    parser.add_argument('--input', type=Path, required=True, help='Query JSONL with qid, query, and image fields.')
    parser.add_argument('--image-dir', type=Path, required=True, help='Root directory containing benchmark images.')
    parser.add_argument('--output', type=Path, required=True, help='New prediction JSONL to create.')
    args = parser.parse_args(argv)
    args.model_path = args.model_path or MODEL_PATHS.get(args.model)
    if args.model_path is None:
        parser.error('This model alias needs --model-path.')
    if not 1 <= args.topk <= 5:
        parser.error('--topk must be between 1 and 5.')
    if args.temperature < 0:
        parser.error('--temperature must be nonnegative.')
    return args


def prepare_messages(args):
    data_dir = args.image_dir.resolve()
    messages, results, seen = [], [], set()
    with args.input.open(encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError('Each input query must be a JSON object.')
            qid = item['qid']
            if not isinstance(qid, (str, int)) or isinstance(qid, bool) or qid == '':
                raise ValueError('Each input query needs a nonempty string or integer qid.')
            if qid in seen:
                raise ValueError(f'Duplicate input qid {qid!r}.')
            seen.add(qid)
            image_names = item['image']
            if not isinstance(image_names, list) or not all(isinstance(image, str) for image in image_names):
                raise ValueError(f'Query {qid!r}: image must be a list of relative image paths.')
            images = [(data_dir / image).resolve() for image in image_names[:args.topk]]
            if not images or not all(image.is_relative_to(data_dir) and image.is_file() for image in images):
                raise ValueError(f'Query {qid!r}: missing page images.')
            images = [str(image) for image in images]
            prompt = baseline(item['query'], args.model) if args.method == 'baseline' else PROMPTS[args.method](item['query'])
            content = [{'type': 'text', 'text': prompt}]
            content.extend({'type': 'image', 'image': image} for image in images)
            messages.append([{'role': 'user', 'content': content}])
            results.append({'qid': qid, 'imgs': images})
    if not results:
        raise ValueError('No benchmark queries found.')
    return messages, results


def main():
    args = parse_args()
    if args.output.exists():
        raise SystemExit(f'Output already exists: {args.output}. Choose a fresh --output to avoid duplicate queries.')
    try:
        messages, results = prepare_messages(args)
    except (ValueError, KeyError, OSError) as error:
        raise SystemExit(f'Prediction input failed: {error}') from error
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from qwen_vl_utils import process_vision_info

    processor = AutoProcessor.from_pretrained(
        args.model_path, revision=args.revision, trust_remote_code=True, padding_side='left')
    llm = LLM(model=args.model_path, revision=args.revision, tensor_parallel_size=1,
              dtype='bfloat16', limit_mm_per_prompt={'image': 5, 'video': 0})
    sampling = SamplingParams(temperature=args.temperature, repetition_penalty=1.05, max_tokens=2048)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        for message, item in zip(messages, results):
            prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            images, _ = process_vision_info(message)
            output = llm.generate([{'prompt': prompt, 'multi_modal_data': {'image': images}}], sampling_params=sampling)
            item.update(pred=output[0].outputs[0].text, model=args.model_path,
                        revision=args.revision, method=args.method, temperature=args.temperature)
            handle.write(json.dumps(item, ensure_ascii=False) + '\n')
            handle.flush()
    print(f'Wrote {len(results)} PageLens predictions to {args.output}')


if __name__ == '__main__':
    main()

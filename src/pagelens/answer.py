# Modified for PageLens: cached retrieval, page citations, and noninteractive CLI.
"""Ask questions about a PageLens PDF index and save answers with page sources."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import tempfile

from .models import (DEFAULT_GENERATOR, DEFAULT_GENERATOR_REVISION, QUERY_INSTRUCTION,
                     encode, load_index, load_model, rank_pages)


def retrieve(knowledge_base_path, query, topk, model, tokenizer, *, index=None):
    if not query.strip():
        raise ValueError('Question must not be empty.')
    vectors, pages, _ = load_index(knowledge_base_path) if index is None else index
    query_rep = encode(model, tokenizer, [QUERY_INSTRUCTION + query])
    return rank_pages(vectors, pages, query_rep, topk)


def answer_question(images, question, gen_model, gen_tokenizer, sources):
    content = [
        'Answer using only the supplied document pages. Cite supporting pages with '
        '[1], [2], etc. If the pages are insufficient, say so.\nQuestion: ' + question]
    for number, (image, source) in enumerate(zip(images, sources), 1):
        content.extend([f"[{number}] {source['source']}, page {source['page']}", image])
    return gen_model.chat(image=None, msgs=[{'role': 'user', 'content': content}], tokenizer=gen_tokenizer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--question', help='Omit to ask questions interactively.')
    parser.add_argument('--top-k', type=int, default=3)
    parser.add_argument('--generator', default=DEFAULT_GENERATOR)
    parser.add_argument('--generator-revision', default=DEFAULT_GENERATOR_REVISION)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.top_k < 1 or (args.question is not None and not args.question.strip()):
        parser.error('Provide a nonempty question and a positive --top-k.')
    try:
        index = load_index(args.index)
        metadata = index[2]
        model, tokenizer = load_model(metadata['embedding_model'], metadata['embedding_revision'], args.device)
        gen_model, gen_tokenizer = load_model(args.generator, args.generator_revision, args.device)
        from PIL import Image

        while True:
            question = args.question if args.question is not None else input('PageLens question (blank to exit): ')
            if not question.strip():
                break
            sources = retrieve(args.index, question, args.top_k, model, tokenizer, index=index)
            images = []
            try:
                for source in sources:
                    images.append(Image.open(source['image']).convert('RGB'))
                answer = answer_question(images, question, gen_model, gen_tokenizer, sources)
            finally:
                for image in images:
                    image.close()
            print(answer)
            for number, source in enumerate(sources, 1):
                print(f"[{number}] {source['source']} — page {source['page']}")
            output_root = args.index / 'answers'
            output_root.mkdir(parents=True, exist_ok=True)
            output = Path(tempfile.mkdtemp(prefix=datetime.now().strftime('%Y%m%d-%H%M%S-'), dir=output_root))
            result = {'query': question, 'answer': answer, 'sources': sources,
                      'retriever': metadata['embedding_model'], 'retriever_revision': metadata['embedding_revision'],
                      'generator': args.generator, 'generator_revision': args.generator_revision}
            (output / 'answer.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
            print(f'Saved {output / "answer.json"}')
            if args.question is not None:
                break
    except (ValueError, KeyError, OSError, ImportError) as error:
        parser.exit(2, f'PageLens failed: {error}\n')


if __name__ == '__main__':
    main()

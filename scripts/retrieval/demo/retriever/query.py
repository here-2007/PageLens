# Modified for PageLens: explicit image inputs and pinned external model revision.
"""Compare a query with user-supplied page images."""

import argparse
from PIL import Image
from pagelens.models import DEFAULT_RETRIEVER, DEFAULT_RETRIEVER_REVISION, QUERY_INSTRUCTION, encode, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query', required=True)
    parser.add_argument('--images', nargs='+', required=True)
    parser.add_argument('--model', default=DEFAULT_RETRIEVER)
    parser.add_argument('--revision', default=DEFAULT_RETRIEVER_REVISION)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    images = []
    for name in args.images:
        with Image.open(name) as image:
            images.append(image.convert('RGB'))
    model, tokenizer = load_model(args.model, args.revision, args.device)
    query = encode(model, tokenizer, [QUERY_INSTRUCTION + args.query])
    pages = encode(model, tokenizer, images)
    for name, score in zip(args.images, (query @ pages.T)[0]):
        print(f'{score:.6f}\t{name}')


if __name__ == '__main__':
    main()

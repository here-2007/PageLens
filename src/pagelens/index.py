# Modified for PageLens: non-destructive PDF ingestion and atomic index publication.
"""Build a PageLens page-image index from a directory of PDF documents."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4

import numpy as np

from .models import DEFAULT_RETRIEVER, DEFAULT_RETRIEVER_REVISION, encode, load_model


def add_pdfs(pdf_dir, knowledge_base_path, encode_page, *, dpi=200,
             model_path=DEFAULT_RETRIEVER, revision=DEFAULT_RETRIEVER_REVISION):
    import pymupdf as fitz
    from PIL import Image

    pdf_dir, root = Path(pdf_dir).resolve(), Path(knowledge_base_path).resolve()
    if not pdf_dir.is_dir():
        raise ValueError('PDF input must be a directory.')
    files = sorted(path for path in pdf_dir.iterdir() if path.is_file() and path.suffix.lower() == '.pdf')
    if not files:
        raise ValueError('No PDF files found in the input directory.')
    if dpi < 1:
        raise ValueError('DPI must be positive.')
    root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.build-', dir=root))
    pointer = None
    try:
        vectors, pages = [], []
        for source in files:
            # The copy is always in a unique staging directory, even for input == output.
            copied = stage / source.name
            shutil.copyfile(source, copied)
            with fitz.open(copied) as document:
                if document.needs_pass or len(document) == 0:
                    raise ValueError(f'{source.name}: encrypted or empty PDF.')
                for page_number, page in enumerate(document, 1):
                    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
                    with Image.frombytes('RGB', [pix.width, pix.height], pix.samples) as image:
                        image_name = f'page-{len(pages):06d}.png'
                        image.save(stage / image_name)
                        rep = np.asarray(encode_page(image), dtype=np.float32)
                    if rep.ndim != 2 or rep.shape[0] != 1 or rep.shape[1] == 0 or not np.isfinite(rep).all():
                        raise ValueError('The encoder must return one finite embedding per page.')
                    if vectors and rep.shape[1] != vectors[0].shape[0]:
                        raise ValueError('Page embedding dimensions do not match.')
                    vectors.append(rep[0])
                    pages.append({'source': source.name, 'page': page_number, 'image': image_name})
        np.save(stage / 'reps.npy', np.stack(vectors), allow_pickle=False)
        manifest = {'version': 1, 'embedding_model': model_path, 'embedding_revision': revision,
                    'dpi': dpi, 'pages': pages}
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        generation = root / f'index-{uuid4().hex}'
        stage.rename(generation)
        with tempfile.NamedTemporaryFile(mode='w', prefix='.CURRENT-', dir=root, delete=False) as handle:
            pointer = Path(handle.name)
            handle.write(generation.name + '\n')
        os.replace(pointer, root / 'CURRENT')
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)
        if pointer is not None:
            pointer.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf-dir', type=Path, required=True)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--model', default=DEFAULT_RETRIEVER)
    parser.add_argument('--revision', default=DEFAULT_RETRIEVER_REVISION)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dpi', type=int, default=200)
    args = parser.parse_args()
    if args.dpi < 1 or not args.pdf_dir.is_dir():
        parser.error('Provide an existing --pdf-dir and a positive --dpi.')
    if not any(path.is_file() and path.suffix.lower() == '.pdf' for path in args.pdf_dir.iterdir()):
        parser.error('No PDF files found in --pdf-dir.')
    try:
        model, tokenizer = load_model(args.model, args.revision, args.device)
        manifest = add_pdfs(args.pdf_dir, args.index, lambda image: encode(model, tokenizer, [image]),
                            dpi=args.dpi, model_path=args.model, revision=args.revision)
    except (ValueError, OSError, ImportError) as error:
        parser.exit(2, f'Indexing failed: {error}\n')
    print(f"PageLens indexed {len(manifest['pages'])} pages in {args.index}")


if __name__ == '__main__':
    main()

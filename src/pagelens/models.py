# Modified for PageLens: validated indexes, page citations, and lazy model imports.
"""Shared model encoding and index validation for the PageLens PDF demo."""

import json
from pathlib import Path
import re

import numpy as np

DEFAULT_RETRIEVER = 'openbmb/VisRAG-Ret'
DEFAULT_RETRIEVER_REVISION = '95ef596df871b606167cb7e4b7215caf1bfdf761'
DEFAULT_GENERATOR = 'openbmb/MiniCPM-V-2_6'
DEFAULT_GENERATOR_REVISION = '6c04d9e3022bcff6e6738dfb1fc19a5cfd2a855f'
QUERY_INSTRUCTION = 'Represent this query for retrieving relevant documents: '


def weighted_mean_pooling(hidden, attention_mask):
    import torch

    weights = attention_mask * attention_mask.cumsum(dim=1)
    denominator = weights.sum(dim=1, keepdim=True).float()
    if torch.any(denominator == 0):
        raise ValueError('Cannot pool a sequence with no unmasked tokens.')
    return torch.sum(hidden * weights.unsqueeze(-1).float(), dim=1) / denominator


def encode(model, tokenizer, text_or_image_list):
    import torch
    import torch.nn.functional as functional

    if not text_or_image_list:
        raise ValueError('At least one text or image is required.')
    is_text = isinstance(text_or_image_list[0], str)
    if any(isinstance(item, str) != is_text for item in text_or_image_list):
        raise ValueError('Encode text and images in separate batches.')
    inputs = {
        'text': text_or_image_list if is_text else [''] * len(text_or_image_list),
        'image': [None] * len(text_or_image_list) if is_text else text_or_image_list,
        'tokenizer': tokenizer,
    }
    with torch.no_grad():
        outputs = model(**inputs)
        reps = weighted_mean_pooling(outputs.last_hidden_state, outputs.attention_mask)
        return functional.normalize(reps, p=2, dim=1).float().cpu().numpy()


def load_model(model_path, revision, device):
    if not Path(model_path).is_dir() and not re.fullmatch(r'[0-9a-f]{40}', revision or ''):
        raise ValueError('Remote models require a full commit hash for --revision.')
    import torch
    from transformers import AutoModel, AutoTokenizer

    if device.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('A CUDA GPU is required for this device. Select --device cpu only if sufficient RAM is available.')
    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=revision, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_path, revision=revision, trust_remote_code=True, attn_implementation='sdpa',
        torch_dtype=torch.bfloat16 if device.startswith('cuda') else torch.float32,
    )
    return model.eval().to(device), tokenizer


def load_index(knowledge_base_path):
    root = Path(knowledge_base_path).resolve()
    generation = root
    if (root / 'CURRENT').exists():
        name = (root / 'CURRENT').read_text(encoding='utf-8').strip()
        if not re.fullmatch(r'index-[0-9a-f]{32}', name):
            raise ValueError('Invalid index generation pointer.')
        generation = (root / name).resolve()
        if not generation.is_relative_to(root):
            raise ValueError('Index generation must remain inside the knowledge base.')
    manifest_path = generation / 'manifest.json'
    if manifest_path.exists():
        metadata = json.loads(manifest_path.read_text(encoding='utf-8'))
        if metadata.get('version') != 1 or not isinstance(metadata.get('pages'), list):
            raise ValueError('Unsupported index manifest.')
        pages = metadata['pages']
    elif generation == root:
        names = (root / 'index2img_filename.txt').read_text(encoding='utf-8').splitlines()
        pages = []
        for name in names:
            source, _, page = Path(name).stem.rpartition('_')
            if not source.lower().endswith('.pdf') or not page.isdigit():
                raise ValueError('Legacy index filenames must have the form document.pdf_0.png.')
            pages.append({'source': source, 'page': int(page) + 1, 'image': name})
        metadata = {'version': 1, 'pages': pages, 'embedding_model': DEFAULT_RETRIEVER,
                    'embedding_revision': DEFAULT_RETRIEVER_REVISION, 'legacy': True}
    else:
        raise ValueError('The selected index generation has no manifest.')
    vectors = np.load(generation / 'reps.npy', allow_pickle=False)
    if (vectors.ndim != 2 or min(vectors.shape) == 0 or len(pages) != len(vectors)
            or not np.issubdtype(vectors.dtype, np.floating) or not np.isfinite(vectors).all()):
        raise ValueError('Index vectors must be a finite, nonempty matrix matching the page manifest.')
    resolved_pages = []
    for page in pages:
        if (not isinstance(page, dict) or not isinstance(page.get('source'), str)
                or not page['source'] or type(page.get('page')) is not int or page['page'] < 1
                or not isinstance(page.get('image'), str)):
            raise ValueError('Each manifest page needs a source, positive page number, and image path.')
        image = (generation / page['image']).resolve()
        if not image.is_relative_to(generation) or not image.is_file():
            raise ValueError('Page image is missing or outside the index generation.')
        resolved_pages.append({**page, 'image': str(image)})
    return vectors, resolved_pages, metadata


def rank_pages(vectors, pages, query_rep, topk):
    if type(topk) is not int or topk < 1:
        raise ValueError('top-k must be a positive integer.')
    query_rep = np.asarray(query_rep)
    if query_rep.shape != (1, vectors.shape[1]) or not np.isfinite(query_rep).all():
        raise ValueError('Query embedding must be finite and match the index dimension.')
    scores = (query_rep @ vectors.T)[0]
    indices = np.argsort(-scores, kind='stable')[:min(topk, len(pages))]
    return [{**pages[index], 'score': float(scores[index])} for index in indices]

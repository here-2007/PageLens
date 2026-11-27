import gc
import glob
import logging
import os
import pickle
from types import SimpleNamespace

import numpy as np
import pytest


def test_shard_topk_is_bounded_by_actual_documents(source_definitions, tmp_path):
    class Tensor(np.ndarray):
        def clone(self):
            return self.copy()

    calls = []

    def topk(scores, k, dim):
        calls.append(k)
        if k > scores.shape[1]:
            raise RuntimeError('selected index k out of range')
        return scores[:, :k].view(Tensor), np.zeros((scores.shape[0], k), dtype=np.int64).view(Tensor)

    fake_torch = SimpleNamespace(tensor=lambda data, device: np.asarray(data), matmul=np.matmul, topk=topk)
    fn = source_definitions('src/pagelens_retrieval/retriever/dense_retriever.py', ['_retrieve_one_shard'],
                            {'pickle': pickle, 'torch': fake_torch, 'gc': gc})['_retrieve_one_shard']
    shard = tmp_path / 'shard'
    with shard.open('wb') as handle:
        pickle.dump((np.ones((2, 3)), ['d1', 'd2']), handle)
    scores, _, _ = fn(str(shard), np.ones((1, 3)), 10, 'cpu')
    assert calls == [2] and scores.shape == (1, 2)


@pytest.mark.parametrize('name', ['distributed_parallel_retrieve', 'distributed_parallel_self_retrieve'])
def test_empty_query_rank_returns_without_concatenation(source_definitions, tmp_path, name):
    from contextlib import nullcontext
    namespace = {'torch': SimpleNamespace(no_grad=nullcontext), 'os': os, 'glob': glob,
                 'logger': logging.getLogger(__name__), 'np': np, 'pickle': pickle}
    fn = source_definitions('src/pagelens_retrieval/retriever/dense_retriever.py', [name], namespace)[name]
    args = SimpleNamespace(output_dir=str(tmp_path), process_index=4)
    assert fn(args, 10) == {}

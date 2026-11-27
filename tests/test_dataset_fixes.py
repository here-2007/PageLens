"""Isolated loader contract checks without importing optional Torch/Transformers."""

from functools import lru_cache
import logging
import os
from types import SimpleNamespace

import pytest


class Records(list):
    def filter(self, predicate):
        return Records(item for item in self if predicate(item))

    @classmethod
    def from_list(cls, values):
        return cls(values)


@pytest.fixture
def loaders(source_definitions):
    records = Records([{'id': 'a', 'text': 'first'}, {'id': 'b', 'text': 'second'}])
    calls = []

    def load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return {'train': records}

    names = ['get_idx', 'InferenceDataset', 'StreamInferenceDataset', 'MappingInferenceDataset',
             'StreamParquetDataset', 'MappingParquetDataset', 'StreamTsvDataset', 'MappingTsvDataset',
             'StreamImageDataset', 'StreamInMemoryDataset']
    namespace = source_definitions('src/pagelens_retrieval/dataset/inference_dataset.py', names, {
        'os': os, 'lru_cache': lru_cache, 'logger': logging.getLogger(__name__),
        'IterableDataset': type('IterableDataset', (), {}), 'Dataset': type('Dataset', (), {}),
        'datasets': SimpleNamespace(Dataset=Records), 'load_dataset': load_dataset,
    })
    return namespace, calls


@pytest.mark.parametrize('predicate', [None, lambda item: item['id'] == 'b'])
def test_mapping_parquet_is_indexable_by_position(loaders, predicate):
    namespace, calls = loaders
    dataset = namespace['InferenceDataset'].load(
        data_files=['fixture.parquet'], stream=False, from_hf_repo=False, mode='raw', filter_fn=predicate)
    assert dataset[0]['id'] == ('a' if predicate is None else 'b')
    assert calls[0][0] == ('parquet',)
    assert calls[0][1]['streaming'] is False


def test_in_memory_data_reaches_loader_and_filter(loaders):
    namespace, _ = loaders
    dataset = namespace['InferenceDataset'].load(
        data=[{'id': 'x'}, {'id': 'y'}], mode='raw', filter_fn=lambda item: item['id'] == 'y')
    assert list(dataset) == [{'id': 'y'}]


def test_empty_in_memory_dataset_has_useful_error(loaders):
    namespace, _ = loaders
    with pytest.raises(ValueError, match='no records'):
        namespace['InferenceDataset'].load(data=[], mode='raw')


def test_empty_mapping_filter_is_rejected(loaders):
    namespace, _ = loaders
    with pytest.raises(ValueError, match='no records'):
        namespace['InferenceDataset'].load(
            data_files=['fixture.parquet'], stream=False, from_hf_repo=False, filter_fn=lambda item: False)


def test_mapping_tsv_accepts_no_filter(loaders):
    namespace, calls = loaders
    dataset = namespace['InferenceDataset'].load(
        data_files=['fixture.tsv'], stream=False, from_hf_repo=False, mode='raw', filter_fn=None)
    assert dataset[1]['id'] == 'b'
    assert calls[0][1]['streaming'] is False


@pytest.mark.parametrize('path,expected', [('fixture.parquet', 'parquet'), ('fixture.jsonl', 'json')])
def test_mapping_training_retains_json_and_reads_parquet(source_definitions, path, expected):
    calls = []

    class Base:
        def _prepare_data(self, *args):
            pass

    def load_dataset(builder, **kwargs):
        calls.append(builder)
        return {'train': [{'query': 'fixture'}]}

    namespace = source_definitions('src/pagelens_retrieval/dataset/train_dataset.py', ['MappingTrainDatasetMixin'],
                                   {'Dataset': Base, 'load_dataset': load_dataset})
    dataset = namespace['MappingTrainDatasetMixin']()
    dataset.data_files = [path]
    dataset.from_hf_repo = False
    dataset._prepare_data(None, None, None)
    assert calls == [expected]

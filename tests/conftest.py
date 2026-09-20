"""Offline helpers for legacy functions whose modules import optional GPU stacks."""

import ast
import __future__
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def source_definitions():
    def load(path, names, namespace=None):
        tree = ast.parse((ROOT / path).read_text(encoding='utf-8'))
        nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
        assert {node.name for node in nodes} == set(names)
        namespace = {} if namespace is None else namespace
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ROOT / path), 'exec',
                     flags=__future__.annotations.compiler_flag), namespace)
        return namespace
    return load

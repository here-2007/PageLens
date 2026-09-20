# Contributing to PageLens

Use this repository's issues and pull requests for changes to PageLens and its
bundled components: https://github.com/here-2007/PageLens.

Use Python 3.10 or 3.11 for the lightweight application checks:

```bash
python -m pip install -e '.[dev]' build
python -m pytest -q
ruff check --config pyproject.toml src/pagelens src/pagelens_retrieval scripts tests
python -m build
```

Describe the behavior being changed, provide a reproducible example, and record
the checks run. Keep model weights, private documents, credentials, generated
indexes, and run output outside Git.

For retrieval or training changes, use the matching environment in
[the workflow guide](../docs/workflows.md), run relevant component tests, and
record hardware and dependency versions. CPU checks do not establish GPU
correctness or benchmark performance.

Preserve applicable licenses, source credits, actual external model/dataset IDs,
and checkpoint identifiers. Verify compatibility before changing serialization
or model registries. Bundled-source attribution remains in
[THIRD_PARTY.md](../THIRD_PARTY.md).

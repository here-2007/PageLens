# PageLens development

Use Python 3.10 or 3.11 and run from the repository root:

~~~bash
python -m pip install -e '.[dev]'
python -m pytest -q
ruff check --config pyproject.toml src/pagelens src/pagelens_retrieval scripts tests
python -m build
~~~

The tests render actual PDFs and exercise index publication with a deterministic
encoder, including same-directory input, interrupted inference, and pointer-update
failure. Evaluation tests import the actual application code and verify complete,
unique query-ID coverage. CLI tests exercise the installed package's module paths
without loading GPU model libraries.

Application source is under src/pagelens and src/pagelens_retrieval. The root CPU
suite also checks restored dataset adapters, retrieval edge cases, reward functions,
and checkpoint-shard validation by extracting the relevant definitions without
importing optional GPU frameworks. These checks do not replace training runs.

Bundled component tests remain under third_party/vision/tests and
third_party/rl_training/tests. Run those in their matching optional GPU environments;
they are not collected by the lightweight root suite. See [workflows](workflows.md).

Before publishing model accuracy or performance results:

- Validate the exact external dependencies and model commits on the target GPU.
- Upgrade the legacy inference dependency pins as a compatible set and rerun
  dependency advisory checks.
- Run a real PDF retrieval/answering smoke test and a complete held-out benchmark.
- Record hardware, software and dataset revisions, query counts, decoding settings,
  failed queries, accuracy metrics, latency, and peak memory.

The inference and batch extras target different optional runtimes. Use separate
environments. External model loading may execute custom code from the selected
repository, so use trusted full model revisions.

Old index generations protect active readers and saved source paths. Keep
indexes and source documents private and outside Git. Local build output,
package metadata, caches, environment files, and editor/indexer artifacts are
ignored.

See [the validation record](validation.md) for observed local checks. Copyright
and source/model provenance remain in the root license and attribution document.

# PageLens validation

This document records software checks, not document-QA benchmark results.

The retained application is checked with:

- Real PDF rendering and deterministic page embeddings.
- Non-destructive same-directory indexing and recovery from interrupted rebuilds.
- Validated vector/page manifests and small-document retrieval.
- Complete, unique prediction-ID coverage and answer metrics.
- Importable PageLens modules and command-line help without model libraries.
- Package build/install, current-source branding scan, and secret scan.

Version 0.3.0 restores the retrieval/training regression suite alongside the
45 application checks from version 0.2.0. The root CPU tests exercise the real
application and extracted framework definitions; optional GPU libraries are not
loaded by those framework checks. Source syntax, shell syntax, package builds,
launcher help, and archive completeness are checked separately.

Local restoration checks on Python 3.11/macOS passed: 86 CPU tests (five PyMuPDF
SWIG deprecation warnings), targeted lint, syntax parsing of 397 Python files,
and shell syntax checks for 10 launchers. The publishable-file secret scan found
no leaks. All 730 publishable files were accounted for in the source archive;
the wheel contains 45 Python modules, the SigLIP processor configuration, and
the root and bundled component licenses. An isolated wheel installation passed
the four application help commands and the model-resource check.

The wheel includes pagelens and pagelens_retrieval. The source archive also includes
scripts, configuration, dependency profiles, bundled third-party source and licenses,
and component tests. Bundled timm and verl are separate optional installations.

GitHub Actions passed the root CPU checks, lint, package build, and application
help commands on Python 3.10 and 3.11 for the restored source.

The subsequent branding cleanup adds regression coverage for explicit SlideVQA
oracle separators, the default checkpoint directory, and both renamed training
wrapper paths. Component landing pages and contribution routing use PageLens;
technical source credits and compatibility-sensitive package/model names remain.
The cleanup suite passes 97 CPU tests with the same five PyMuPDF warnings; lint,
source/shell syntax, package builds, and the publishable-file secret scan pass.

GPU inference, training, numerical model/checkpoint equivalence, and benchmark scores
remain unverified. The optional inference
dependency pins need compatible security updates before public deployment.
The default generator's model API exposes its commit ID, but direct unauthenticated
configuration access returned HTTP 401 during inspection. Model downloads may
require appropriate account access and terms acceptance; no weights were downloaded.

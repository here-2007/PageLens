# PageLens changes

## 0.3.0 — 2026-11-29

- Finish PageLens launcher naming, default training project names, and component integration guides.
- Replace the SlideVQA oracle marker with an explicit dataset separator argument and regression checks.
- Remove upstream promotional and funding content while preserving technical references and attribution.
- Restore retrieval training, distributed inference, SFT/RL workflows, and their regression tests.
- Retain bundled vision and RL implementations under third_party with their licenses and package identities.
- Move application retrieval code to pagelens_retrieval and launchers to scripts.
- Replace machine-specific OCR paths, conversion examples, and training outputs with arguments and environment settings.
- Distribute the full research source in the source archive while keeping optional runtimes separate.

## 0.2.0 — 2026-11-29

- Moved the application into src/pagelens and added installed index, ask, predict,
  and evaluate commands.
- Updated repository metadata to https://github.com/here-2007/PageLens.
- Removed bundled training frameworks, framework-specific model implementations,
  unsupported legacy tools, copied research documentation, and promotional assets.
- Replaced benchmark-folder naming conventions with explicit input, image-directory,
  labels, predictions, and output arguments.
- Kept external model IDs, revision identifiers, license terms, and source attribution.
- Updated tests and automation for the retained application.

## 0.1.0 — 2026-11-29

- Added safe PDF copying and complete index generations with source/page manifests.
- Added cached retrieval, small-corpus handling, and fixed default model revisions.
- Made evaluation import-safe and strict about prediction coverage.
- Added application regression tests and a self-authored two-page sample PDF.

No GPU inference, training, or benchmark improvement is claimed by these releases.

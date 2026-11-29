# PageLens source and distribution checks

Application modules, installed commands, documentation, and the current checkout
directory use the PageLens identity. The publishing remote is
https://github.com/here-2007/PageLens.git.

Removed from the current source:

- Copied research documentation and its badges, announcements, and contacts.
- Presentation images, promotional assets, and inherited sample datasets.
- Author-specific machine paths and legacy application/package directories.

Functional retrieval and training source is included under src/pagelens_retrieval,
scripts, and third_party. The restored source retains third-party package names,
copyright notices, model architecture names, and reference documentation.
Bundled component landing pages and contribution instructions describe PageLens
integration; upstream promotional badges, social links, funding configuration,
and clone instructions have been removed. Training launchers use run_grpo.sh,
and the default logger/checkpoint project name is pagelens. Dataset separators
are supplied explicitly when the oracle generation mode requires one.

Retained upstream references have these purposes:

| Location | Purpose |
|---|---|
| LICENSE | Original copyright and license terms. |
| THIRD_PARTY.md | Source attribution, original project credits, and external model provenance. |
| src/pagelens/models.py | Actual remote retriever and generator repository IDs. |
| src/pagelens/predict.py | Actual remote batch-model repository IDs. |
| Prediction tests | Checks that the selected external checkpoint ID is unchanged. |
| src/pagelens_retrieval | External checkpoint class names, model IDs, and source notices. |
| third_party | Accurate package identities, notices, tests, and reference documentation for bundled components. |
| scripts/retrieval | Actual external model and dataset IDs used by generation/evaluation. |

Model identifiers are not application branding and have not been renamed inside
checkpoints. The published branch contains only PageLens commits; source
attribution remains in the license and provenance document. Local generated
artifacts, indexer caches, build files, environments, and package metadata are ignored.

The current-file scan excludes deleted files, ignored artifacts, and Git object
history. Literal absence across those excluded areas is not claimed.

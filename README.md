# PageLens

Visual document question answering with inspectable page sources.

PageLens renders PDF pages, embeds their visual content, retrieves the pages relevant to a question, and passes those pages to a vision-language model. It saves answers with document names, page numbers, and image paths.

## Features

- Safe PDF ingestion, including when the input and index directories are the same.
- Complete index generations: interrupted rebuilds leave the last completed index available.
- Source filenames, page numbers, and model revisions in a validated index manifest.
- Cached retrieval for repeated questions, with top-k bounded by the available pages.
- Strict prediction evaluation that rejects missing, duplicate, or unexpected query IDs.
- Four installed commands: pagelens-index, pagelens-ask, pagelens-predict, and pagelens-evaluate.

## Install

Use Python 3.10 or 3.11:

~~~bash
git clone https://github.com/here-2007/PageLens.git
cd PageLens
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
~~~

The base installation supports PDF processing, offline tests, and evaluation. To install the optional pretrained inference dependencies:

~~~bash
python -m pip install -e '.[inference]'
~~~

The application inference profile uses external packages. The complete retrieval and training source is also included; see [research workflows](docs/workflows.md) for its separate environments. Legacy dependency pins still need security updates and GPU validation. A successful offline test run does not establish model accuracy, GPU memory requirements, or latency.

## Build a page index

~~~bash
pagelens-index --pdf-dir ./docs/samples --index ./kb/demo
~~~

The self-authored sample contains two pages about a fictional library. Use your own permitted PDF directory for real questions.

Each rebuild writes a separate generation, then switches the CURRENT pointer. Existing generations stay available for active readers and saved page-image paths. Remove unused generations manually when those readers and results no longer need them.

## Ask a question

~~~bash
pagelens-ask \
  --index ./kb/demo \
  --question "What time does the library open on Saturday?" \
  --top-k 3
~~~

Omit --question for an interactive session. Answers and retrieved source records are saved as answer.json files under the index's answers directory. A record contains the original filename, page number, page-image path, and retrieval score.

Scores rank pages; they are not calibrated answer confidence. Source records identify the pages supplied to the generator and do not prove that every generated statement is supported.

Use --help on any command for model, revision, device, and input arguments. Remote model revisions must be full commit hashes for PDF indexing and answering. The default model IDs and revisions remain accurate external identifiers; PageLens does not claim to have trained those weights.

## Predict and evaluate

For batch prediction, use a separate environment with the optional batch dependencies:

~~~bash
python -m pip install -e '.[batch]'
pagelens-predict \
  --input ./data/queries.jsonl \
  --image-dir ./data/pages \
  --output ./outputs/predictions.jsonl
~~~

The inference and batch profiles use different model runtimes; install them in separate environments. Batch prediction needs a compatible NVIDIA GPU runtime and has not been executed during the offline cleanup.

Input records use this format:

~~~json
{"qid": "q1", "query": "When does the library open?", "image": ["library-page-2.png"]}
~~~

Image paths are relative to --image-dir. Use --model-path and --revision for a specific external checkpoint. Existing prediction files are rejected to prevent duplicated runs.

Evaluation works with the base installation:

~~~bash
pagelens-evaluate \
  --labels ./data/labels.jsonl \
  --predictions ./outputs/predictions.jsonl \
  --output ./outputs/metrics.json
~~~

Each label record contains qid, answer (a list of strings), and is_sufficient (a Boolean). Every expected query ID must have exactly one prediction. Incomplete runs are rejected. Metrics include normalized exact match, token F1, and custom token-subset accuracy. Check each benchmark's scoring protocol before comparing results with published scores.

All commands also work as modules, for example python -m pagelens.index --help.

## Development

See [development instructions](docs/development.md), the [workflow guide](docs/workflows.md), and the [validation record](docs/validation.md). This repository includes:

- `src/pagelens`: PDF indexing, question answering, prediction, and evaluation.
- `src/pagelens_retrieval`: dataset adapters, distributed retrieval, retriever training, and compatible model implementations.
- `scripts/retrieval`: retrieval launchers, generation, OCR, document conversion, and data tooling.
- `scripts/training`: supervised training and reinforcement learning launchers, plus prediction/evaluation wrappers.
- `third_party/vision`: bundled modified timm source, tests, and reference documentation.
- `third_party/rl_training`: the veRL-derived training framework, reward functions, checkpoint merger, and tests.

Application names and paths use PageLens. Third-party package names, checkpoint architecture identifiers, source notices, and actual remote model/dataset IDs remain accurate.

## Attribution and license

Source provenance and external model terms are recorded in [THIRD_PARTY.md](THIRD_PARTY.md). Retained code is distributed with its applicable notices and the [Apache-2.0 license](LICENSE). No model-training results or benchmark improvements are claimed.

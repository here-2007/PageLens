# PageLens research workflows

The complete functional source accompanies the four application commands. Use
separate environments for the retrieval runtime and the newer training/batch runtime.
Weights, private datasets, generated indexes, and checkpoints are not stored in Git.

## Retrieval training and evaluation

From the repository root, using Python 3.10 or 3.11 on a compatible CUDA host:

```bash
python -m pip install -r requirements/retrieval.txt
python -m pip install -e '.[research]'
python -m pip install -e ./third_party/vision
python -m pagelens_retrieval.driver.train --help
python -m pagelens_retrieval.driver.eval --help
```

The configurable launchers are scripts/retrieval/train_retriever/train.sh and
scripts/retrieval/eval_retriever/eval.sh. They preserve the original positional
argument order; read their argument guards before launch. OUTPUT_ROOT controls
evaluation output. Model/dataset repository IDs remain their external names.
Legacy retrieval dependencies are retained for compatibility and need a coordinated
security/runtime upgrade before deployment. GPU execution is not yet validated.

## Supervised and reinforcement learning training

Create a separate Linux CUDA environment. The exported dependency profile is
requirements/training.txt and includes the local RL package. Install from the root:

```bash
python -m pip install -r requirements/training.txt
python -m pip install -e .
MODEL_PATH=Qwen/Qwen2.5-VL-7B-Instruct \
  TRAIN_DATA_DIR=./data/Train \
  OUTPUT_DIR=./outputs/sft bash scripts/training/full_sft.sh
MODEL_PATH=./outputs/sft \
  TRAIN_FILE=./data/Train/train.jsonl \
  VAL_FILE=./data/Train/validation.jsonl \
  IMAGE_DIR=./data/Train bash scripts/training/run_grpo.sh
```

SFT needs a LLaMA-Factory dataset registration under TRAIN_DATA_DIR; DATASET selects
that registration (default evidencecot). RL JSONL records use prompt, answer, and
image fields configured in third_party/rl_training/examples/config.yaml. Supply
separate training and validation data. Neither training command is run by CI.
GPUS_PER_NODE defaults to 8; select a topology and batch sizes fitting your hardware.
The exported profile is a compatibility snapshot, not a portable environment lock.

Merge trained shards with the retained checkpoint tool:

```bash
python third_party/rl_training/scripts/model_merger.py \
  --local_dir ./outputs/checkpoints/actor
```

The trainer and checkpoint internals still use the verl module and original model
class names. Renaming those could break serialized checkpoints. Prediction and
evaluation wrappers under scripts/training call the current pagelens modules and
accept their explicit input/output arguments.
To resume a run saved under a different project name, supply
`trainer.load_checkpoint_path` explicitly.

## Optional tools

- scripts/retrieval/generate/generate.py retains the research generation modes.
  SlideVQA oracle runs require `--slide-id-separator` matching the separator in
  your query IDs. For example, IDs `deck_1::deck_2query_number7` use
  `--slide-id-separator '::'`. Set it to your dataset's actual separator; the
  application does not assume a personal marker or silently reinterpret IDs.
- scripts/retrieval/demo/retriever/query.py accepts a query and your image files.
- scripts/retrieval/demo/ocr_pipeline accepts image/model paths through arguments.
  Paddle examples need a compatible FastDeploy/Paddle runtime installed separately;
  the pytesseract example also needs the system Tesseract binary.
- scripts/retrieval/file2img provides converters with input/output arguments.
  Office conversion needs Windows, Microsoft Office, and pywin32. PDF conversion
  needs Poppler; text conversion needs fpdf2. Install the conversion extra as needed.
- scripts/retrieval/data/batch_api.py accepts directories and reads OPENAI_API_KEY
  and OPENAI_API_BASE from the environment. It contacts the selected API only when run.

Third-party reference docs and tests are retained under third_party. Original
promotional images and inherited sample datasets remain excluded; bring data you
have permission to use. The fictional library PDF remains available under docs/samples.

#!/usr/bin/env bash
# Modified for PageLens: portable paths and separate training/validation inputs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
: "${MODEL_PATH:?Set MODEL_PATH to your SFT checkpoint}"
: "${TRAIN_FILE:?Set TRAIN_FILE to training JSONL}"
: "${VAL_FILE:?Set VAL_FILE to a separate validation JSONL}"
: "${IMAGE_DIR:?Set IMAGE_DIR to the image directory}"
MODEL_PATH=$(python -c 'import pathlib,sys; p=pathlib.Path(sys.argv[1]); print(p.resolve() if p.exists() else sys.argv[1])' "$MODEL_PATH")
TRAIN_FILE=$(python -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve(strict=True))' "$TRAIN_FILE")
VAL_FILE=$(python -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve(strict=True))' "$VAL_FILE")
IMAGE_DIR=$(python -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve(strict=True))' "$IMAGE_DIR")
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
export VLLM_USE_V1="${VLLM_USE_V1:-0}"
cd third_party/rl_training
python -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files="$TRAIN_FILE" data.val_files="$VAL_FILE" data.image_dir="$IMAGE_DIR" \
    data.rollout_batch_size=32 worker.rollout.enable_chunked_prefill=false \
    worker.actor.model.model_path="$MODEL_PATH" worker.rollout.limit_images=5 \
    trainer.project_name=pagelens trainer.experiment_name=pagelens_evidence_grpo \
    trainer.n_gpus_per_node="${GPUS_PER_NODE:-8}" "$@"

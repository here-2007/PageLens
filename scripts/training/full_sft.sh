#!/usr/bin/env bash
# Modified for PageLens: configurable supervised training paths and output.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
: "${MODEL_PATH:?Set MODEL_PATH to the base model ID or local checkpoint}"
: "${TRAIN_DATA_DIR:?Set TRAIN_DATA_DIR to your registered dataset directory}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
llamafactory-cli train \
    --stage sft --do_train True \
    --model_name_or_path "$MODEL_PATH" \
    --preprocessing_num_workers 16 --finetuning_type full \
    --freeze_vision_tower true --template qwen2_vl --flash_attn fa2 \
    --dataset_dir "$TRAIN_DATA_DIR" --dataset "${DATASET:-evidencecot}" \
    --val_size 0.0 --image_max_pixels 3920000 --cutoff_len 32000 \
    --learning_rate 5e-7 --num_train_epochs 1.0 --max_samples 100000 \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 8 \
    --lr_scheduler_type cosine --max_grad_norm 1.0 --logging_steps 5 \
    --save_steps 100 --warmup_steps 200 --packing False \
    --output_dir "${OUTPUT_DIR:-./outputs/sft}" --bf16 True --plot_loss True \
    --trust_remote_code True --ddp_timeout 180000000 \
    --include_num_input_tokens_seen True --optim adamw_torch \
    --deepspeed config/ds_z3_config.json --report_to tensorboard "$@"

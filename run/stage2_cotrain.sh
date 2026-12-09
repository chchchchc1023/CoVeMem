#!/bin/bash
# Stage 2: co-train the memory reader.
set -eu
cd "$(dirname "$0")/.."
source run/datasets.sh "$1"

env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/train_and_evaluate.py \
  --config "$CONFIG" --dataset "$NAME" --data_dir "data/processed/$NAME" \
  --checkpoint "$PHASE1" \
  --user-memory "$MEMORY" \
  --scoring listwise --eval-scoring yes_no \
  --gate-warmup-steps 60 $CAP \
  --history-titles 5 --stage2_epochs 2 \
  --candidate-mask-prob 0.5 --soft-token-dropout 0.1 \
  --projector_lr_scale 20 --hinge-margin 1.0 \
  --projector-init "$ALIGNED" \
  --train_batch_size 16 --grad_accum 1 --device cuda:0 \
  --output_dir "$ARM"

echo "co-trained reader -> $ARM (projector.pt + lora_adapter/)"

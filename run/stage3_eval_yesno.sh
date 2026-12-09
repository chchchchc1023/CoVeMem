#!/bin/bash
# Stage 3: pointwise yes/no evaluation.
set -eu
cd "$(dirname "$0")/.."
source run/datasets.sh "$1"

env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/train_and_evaluate.py \
  --config "$CONFIG" --dataset "$NAME" --data_dir "data/processed/$NAME" \
  --eval-batch-size "$EVAL_BATCH" \
  --checkpoint "$PHASE1" \
  --user-memory "$MEMORY" \
  --scoring yes_no --eval-scoring yes_no \
  --projector-init "$ARM/projector.pt" --lora-adapter "$ARM/lora_adapter" \
  --gate-warmup-steps 60 \
  --history-titles 5 --instruction-position "$POS" \
  --stage2_epochs 0 --train_batch_size 16 --grad_accum 1 --device cuda:0 \
  --dump-scores "results/dump_${ARMKEY}.jsonl" \
  --output_dir "results/arm_${ARMKEY}_eval"

echo "score dump -> results/dump_${ARMKEY}.jsonl"
echo "recompute:   python scripts/compute_metrics.py results/dump_${ARMKEY}.jsonl"

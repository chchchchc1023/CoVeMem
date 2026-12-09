#!/bin/bash
# Stage 1: align collaborative states with item-title anchors.
set -eu
cd "$(dirname "$0")/.."
source run/datasets.sh "$1"

$PY -u scripts/align_projector.py \
  --dataset "$NAME" \
  --checkpoint "$PHASE1" \
  --model "$MODEL" \
  --out "$ALIGNED" \
  --epochs "$ALIGN_EPOCHS" --loss infonce --seed 42 --device cuda:0

echo "aligned projector -> $ALIGNED"

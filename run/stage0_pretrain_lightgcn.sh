#!/bin/bash
# Stage 0: construct the collaborative vector memory.
set -eu
cd "$(dirname "$0")/.."
source run/datasets.sh "$1"

$PY -u scripts/pretrain_lightgcn.py \
  --dataset "$NAME" \
  --output "$PHASE1" \
  --embed_dim 64 --n_layers 3 --epochs 50 \
  --batch_size 4096 --lr 1e-3 --weight_decay 1e-4 \
  --seed 42 --device cuda:0

echo "collaborative memory checkpoint -> $PHASE1"

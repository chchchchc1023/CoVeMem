#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path


parser = argparse.ArgumentParser(description="Recompute metrics from a score dump")
parser.add_argument("score_dump", type=Path)
path = parser.parse_args().score_dump
with path.open(encoding="utf-8") as handle:
    rows = [json.loads(line) for line in handle if line.strip()]
if not rows:
    raise SystemExit(f"score dump is empty: {path}")

user_ids = [int(row["user_id"]) for row in rows]
if len(user_ids) != len(set(user_ids)):
    raise SystemExit(f"score dump contains duplicate user ids: {path}")

positions = []
for row in rows:
    scores = row["scores"]
    candidates = list(map(int, row["candidates"]))
    target_index = candidates.index(int(row["target"]))
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    positions.append(order.index(target_index))


def hit_at(k: int) -> float:
    return sum(position < k for position in positions) / len(positions)


def ndcg_at(k: int) -> float:
    return sum(
        1.0 / math.log2(position + 2) for position in positions if position < k
    ) / len(positions)


print(
    f"n={len(positions)}  Hit@1={hit_at(1):.4f}  Hit@3={hit_at(3):.4f}  "
    f"Hit@5={hit_at(5):.4f}  NDCG@3={ndcg_at(3):.4f}  NDCG@5={ndcg_at(5):.4f}"
)

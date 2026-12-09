#!/usr/bin/env python3
"""
Pretrain LightGCN static states for CoVeMem.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import RecDataset
from src.models.lightgcn import LightGCN
from src.utils import set_seed, get_device


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pretrain LightGCN static states for CoVeMem"
    )
    parser.add_argument(
        "--dataset", required=True, help="Dataset name, e.g. instructrec-books"
    )
    parser.add_argument(
        "--data_dir", default=None, help="Directory containing <dataset>.inter"
    )
    parser.add_argument("--output", required=True, help="Output .pt checkpoint path")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embed_dim", type=int, default=64)
    parser.add_argument("--n_layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    data_dir = (
        Path(args.data_dir)
        if args.data_dir
        else PROJECT_ROOT / "data" / "processed" / args.dataset
    )
    data_file = data_dir / f"{args.dataset}.inter"
    if not data_file.exists():
        raise FileNotFoundError(f"Data file not found: {data_file}")

    dataset = RecDataset(str(data_file), seed=args.seed)
    user_emb, item_emb = LightGCN.pretrain(
        dataset,
        embed_dim=args.embed_dim,
        n_layers=args.n_layers,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        device=device,
        num_workers=args.num_workers,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "static_user": user_emb,
            "static_item": item_emb,
            "user_embeddings": user_emb,
            "item_embeddings": item_emb,
            "dataset": args.dataset,
            "embed_dim": args.embed_dim,
            "n_layers": args.n_layers,
            "seed": args.seed,
        },
        output,
    )
    print(f"Saved LightGCN static embeddings to {output}")


if __name__ == "__main__":
    main()

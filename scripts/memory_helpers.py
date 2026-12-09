"""Helpers for loading the collaborative vector memory."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional

import torch
from torch import Tensor

from src.data import RecDataset
from src.memory.vector_storage import VectorMemoryStorage


ROOT = Path(__file__).resolve().parent.parent


def resolve_path(path: Optional[str | Path]) -> Optional[Path]:
    if path is None:
        return None
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def torch_dtype_from_name(name: str, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    normalized = str(name).replace("torch.", "").lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    return torch.float32


def first_tensor(state: Dict, names: Iterable[str]) -> Optional[Tensor]:
    for name in names:
        value = state.get(name)
        if isinstance(value, Tensor):
            return value
    return None


def find_vecmem_checkpoint(explicit_path: Optional[str], glob_pattern: str) -> Path:
    if explicit_path:
        path = resolve_path(explicit_path)
        if path is None or not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {explicit_path}")
        return path
    candidates = sorted(ROOT.glob(glob_pattern)) or sorted(
        (ROOT / "results").glob("**/*_phase1.pt")
    )
    if not candidates:
        raise FileNotFoundError(
            "No collaborative-memory checkpoint found. Pass --checkpoint or place "
            "a *_phase1.pt checkpoint under results/."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_vecmem_modules(
    checkpoint_path: Path,
    dataset: RecDataset,
    device: torch.device,
    embed_dim: int,
) -> VectorMemoryStorage:
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")
    static_user = first_tensor(
        state, ("static_user", "user_embeddings", "user", "users")
    )
    static_item = first_tensor(
        state, ("static_item", "item_embeddings", "item", "items")
    )
    if static_user is None or static_item is None:
        raise ValueError(
            f"Checkpoint {checkpoint_path} does not contain user/item state tensors"
        )
    storage = VectorMemoryStorage(
        n_users=dataset.n_users,
        n_items=dataset.n_items,
        embed_dim=int(embed_dim),
        static_embeddings=(static_user, static_item),
    ).to(device)
    storage.eval()
    return storage

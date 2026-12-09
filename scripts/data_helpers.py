"""Dataset metadata, instruction, candidate-sampling, and metric helpers."""

from __future__ import annotations

import random
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.data import RecDataset


CATEGORY_RE = re.compile(r"categories:\s*([^|]+)", flags=re.IGNORECASE)
CATEGORY_SPLIT_RE = re.compile(r"[,;/>&]+")


def clean_text(text: object, max_chars: int) -> str:
    value = " ".join(str(text or "").replace("\n", " ").replace("\t", " ").split())
    return value[:max_chars]


def load_item_metadata(dataset: RecDataset) -> None:
    meta_path = dataset.data_path.parent / f"{dataset.data_path.stem}.meta"
    if not meta_path.exists():
        raise FileNotFoundError(f"Item metadata not found: {meta_path}")

    import pandas as pd

    metadata: Dict[int, Dict[str, str]] = {}
    for chunk in pd.read_csv(meta_path, sep="\t", chunksize=10000):
        if "item_id" not in chunk.columns:
            raise ValueError(f"Metadata file has no item_id column: {meta_path}")
        for _, row in chunk.iterrows():
            item_id = int(row["item_id"])
            entry: Dict[str, str] = {}
            for col, value in row.items():
                if col == "item_id" or value is None or pd.isna(value):
                    continue
                entry[str(col)] = str(value)
            metadata[item_id] = entry
    if not metadata:
        raise ValueError(f"Item metadata is empty: {meta_path}")
    dataset.item_metadata = metadata
    print(f"Loaded metadata for {len(metadata)} items")


def item_meta(dataset: RecDataset, item_id: int) -> Dict:
    return (getattr(dataset, "item_metadata", None) or {}).get(int(item_id), {}) or {}


def item_title(dataset: RecDataset, item_id: int, max_chars: int = 80) -> str:
    meta = item_meta(dataset, item_id)
    title = (
        meta.get("title")
        or meta.get("name")
        or meta.get("business_name")
        or f"Item {int(item_id)}"
    )
    return clean_text(title, max_chars) or f"Item {int(item_id)}"


def parse_categories_from_description(description: object) -> Tuple[str, ...]:
    match = CATEGORY_RE.search(str(description or ""))
    if not match:
        return ()
    categories: List[str] = []
    seen = set()
    for raw in CATEGORY_SPLIT_RE.split(match.group(1)):
        value = clean_text(raw, 80).strip().lower()
        if value and value not in seen:
            categories.append(value)
            seen.add(value)
    return tuple(categories)


def item_category_keys(dataset: RecDataset, item_id: int) -> Tuple[str, ...]:
    meta = item_meta(dataset, item_id)
    parsed = parse_categories_from_description(meta.get("description", ""))
    if parsed:
        return parsed

    fallback = (
        meta.get("categories")
        or meta.get("category")
        or meta.get("tags")
        or meta.get("genres")
        or ""
    )
    categories: List[str] = []
    seen = set()
    for raw in CATEGORY_SPLIT_RE.split(str(fallback)):
        value = clean_text(raw, 80).strip().lower()
        if value and value not in seen:
            categories.append(value)
            seen.add(value)
    return tuple(categories)


def item_categories(dataset: RecDataset, item_id: int, max_chars: int = 120) -> str:
    meta = item_meta(dataset, item_id)
    parsed = item_category_keys(dataset, item_id)
    if parsed:
        return clean_text(", ".join(parsed), max_chars)
    raw = meta.get("description") or "unknown"
    return clean_text(raw, max_chars) or "unknown"


def item_text_parts(
    dataset: RecDataset, item_id: int, text_mode: str
) -> Tuple[str, str]:
    title = item_title(dataset, int(item_id), max_chars=80)
    if text_mode == "title":
        return title, ""

    category = item_categories(dataset, int(item_id), max_chars=80)
    if text_mode == "title_cat":
        return title, category

    meta = item_meta(dataset, int(item_id))
    desc = clean_text(meta.get("description") or "", 240)
    return title, " | ".join(part for part in (category, desc) if part)


def full_sequence_candidate_set(
    dataset: RecDataset,
    user_id: int,
    target_item: int,
    rng: random.Random,
    n_candidates: int,
) -> Optional[List[int]]:
    exclude = set(map(int, dataset.get_user_all_items(int(user_id))))
    exclude.add(int(target_item))
    pool = [i for i in range(int(dataset.n_items)) if i not in exclude]
    need = max(int(n_candidates) - 1, 0)
    if len(pool) < need:
        return None
    candidates = [int(target_item)] + rng.sample(pool, need)
    rng.shuffle(candidates)
    return candidates


def metrics_from_positions(
    positions: Sequence[int], topk: Iterable[int] = (1, 3, 5, 10)
) -> Dict[str, float]:
    arr = np.asarray(list(positions), dtype=np.int64)
    out: Dict[str, float] = {}
    if arr.size == 0:
        for k in topk:
            out[f"Hit@{k}"] = 0.0
            out[f"NDCG@{k}"] = 0.0
        return out
    for k in topk:
        out[f"Hit@{k}"] = float(np.mean(arr < k))
        out[f"NDCG@{k}"] = float(
            np.mean(np.where(arr < k, 1.0 / np.log2(arr + 2), 0.0))
        )
    return out


def instruction_for_user(
    dataset: RecDataset, user_id: int, no_instruction: bool
) -> Optional[str]:
    if no_instruction:
        return None
    instructions = getattr(dataset, "instructions", None) or {}
    entry = instructions.get(int(user_id))
    if not isinstance(entry, dict):
        return None
    instruction = str(entry.get("instruction") or "").strip()
    return instruction or None

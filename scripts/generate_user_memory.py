#!/usr/bin/env python3
"""Generate domain-matched train-only textual profiles through a vLLM endpoint."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from src.data import RecDataset
from data_helpers import item_categories, item_title, load_item_metadata


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def find_inter_file(data_dir: Path) -> Path:
    inter_files = sorted(data_dir.glob("*.inter"))
    if not inter_files:
        raise FileNotFoundError(f"No .inter file found under {data_dir}")
    preferred = data_dir / f"{data_dir.name}.inter"
    return preferred if preferred.exists() else inter_files[0]


def clean_text(value: object, max_chars: int) -> str:
    text = " ".join(str(value or "").replace("\n", " ").replace("\t", " ").split())
    return text[:max_chars]


def load_reviews_robust(dataset: RecDataset) -> Dict[int, Dict[int, str]]:
    """csv.reader handles quoted multi-line review_text (pd.read_csv mis-parses it)."""
    path = dataset.data_path.parent / f"{dataset.data_path.stem}.text"
    reviews: Dict[int, Dict[int, str]] = defaultdict(dict)
    if not path.exists():
        raise FileNotFoundError(f"Review file not found: {path}")
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        try:
            next(reader)
        except StopIteration:
            return reviews
        for row in reader:
            if len(row) < 3:
                continue
            try:
                uid, iid = int(row[0]), int(row[1])
            except (ValueError, TypeError):
                continue
            text = str(row[2]).strip()
            if text:
                reviews[uid][iid] = text
    if not reviews:
        raise ValueError(f"Review file contains no usable reviews: {path}")
    return reviews


def build_prompt(
    dataset: RecDataset,
    user_id: int,
    train_items: List[int],
    user_reviews: Dict[int, str],
    max_items: int,
    max_review_chars: int,
    domain: str,
) -> str:
    lines = []
    for iid in train_items[-max_items:]:
        title = item_title(dataset, int(iid), max_chars=60)
        cats = item_categories(dataset, int(iid), max_chars=60)
        rev = clean_text(user_reviews.get(int(iid), ""), max_review_chars)
        if rev:
            lines.append(f'- {title} ({cats}) | the user wrote: "{rev}"')
        else:
            lines.append(f"- {title} ({cats})")
    visited = "\n".join(lines) if lines else "(no train history)"
    if domain == "yelp":
        return (
            "Summarize this user's dining/business preferences in 2-3 concise sentences, "
            "based on the places they visited and what they wrote. Mention cuisines, "
            "atmosphere, price sensitivity, and recurring themes. Be specific and objective; "
            "do not invent preferences not supported by the evidence; do not list raw item names.\n\n"
            f"User's visited places and their own reviews (train history only):\n{visited}\n\n"
            "User preference profile:"
        )
    if domain == "movietv":
        return (
            "Summarize this user's movie and TV taste in 2-3 concise sentences, "
            "based on the titles they watched and what they wrote. Mention preferred genres, "
            "tones (e.g., dark, comedic, slow-burn), eras, franchises or creators, and recurring "
            "themes. Be specific and objective; do not invent preferences not supported by the "
            "evidence; do not list raw item names.\n\n"
            f"User's watched titles and their own reviews (train history only):\n{visited}\n\n"
            "User preference profile:"
        )
    if domain in {"books", "goodreads"}:
        return (
            "Summarize this user's reading taste in 2-3 concise sentences, based on the books "
            "they read and what they wrote. Mention preferred genres, authors or series, themes, "
            "tone (e.g., literary, fast-paced, dark), and fiction vs non-fiction leanings. Be "
            "specific and objective; do not invent preferences not supported by the evidence; "
            "do not list raw item names.\n\n"
            f"User's read books and their own reviews (train history only):\n{visited}\n\n"
            "User preference profile:"
        )
    raise ValueError(f"Unsupported profile domain: {domain}")


def make_text_generate(base_url: str, model_name: str, max_tokens: int):
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key="EMPTY")

    def _generate(prompt: str) -> str:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=int(max_tokens),
        )
        return resp.choices[0].message.content or ""

    return _generate


def normalize(text: str) -> str:
    value = clean_text(text, 600).strip().strip('"').strip("'")
    value = re.sub(
        r"^(User preference profile\s*:|Profile\s*:|-\s*)",
        "",
        value,
        flags=re.IGNORECASE,
    ).strip()
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline batch synthesis of user memory from train reviews via vLLM Qwen"
    )
    parser.add_argument("--data-dir", required=True)
    parser.add_argument(
        "--output", required=True, help="Path to write user_memory.json"
    )
    parser.add_argument("--vllm-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--domain",
        required=True,
        choices=("yelp", "movietv", "books", "goodreads"),
        help="Domain-specific textual-profile prompt",
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--max-items",
        type=int,
        default=12,
        help="Max recent train items to include per user",
    )
    parser.add_argument(
        "--max-review-chars",
        type=int,
        default=300,
        help="Truncate each review to N chars",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=160,
        help="Max generated tokens for the profile",
    )
    parser.add_argument(
        "--max-users", type=int, default=None, help="Smoke: only first N users"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = resolve_path(args.data_dir)
    output_path = resolve_path(args.output)
    inter_path = find_inter_file(data_dir)

    dataset = RecDataset(str(inter_path), seed=42)
    load_item_metadata(dataset)
    reviews = load_reviews_robust(dataset)
    generate = make_text_generate(
        str(args.vllm_url), str(args.model), max_tokens=int(args.max_tokens)
    )

    user_ids = sorted(int(u) for u in dataset.train_data.keys())
    if args.max_users is not None:
        user_ids = user_ids[: int(args.max_users)]

    def process_user(user_id: int) -> Tuple[str, Dict]:
        train_items = [int(i) for i in dataset.get_user_train_items(int(user_id))]
        user_reviews = reviews.get(int(user_id), {})
        n_rev = sum(1 for i in train_items if user_reviews.get(int(i)))
        prompt = build_prompt(
            dataset,
            int(user_id),
            train_items,
            user_reviews,
            int(args.max_items),
            int(args.max_review_chars),
            str(args.domain),
        )
        try:
            raw = generate(prompt)
            memory = normalize(raw)
            error = None
        except Exception as exc:
            memory = ""
            error = str(exc)
        return str(int(user_id)), {
            "memory": memory,
            "n_train_reviews": int(n_rev),
            "n_train_items": len(train_items),
            "generation_error": error,
        }

    output: Dict[str, object] = {}

    workers = max(1, int(args.workers))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(process_user, uid): uid for uid in user_ids}
        for fut in tqdm(
            as_completed(futures), total=len(futures), desc="Synthesize user memory"
        ):
            key, payload = fut.result()
            output[key] = payload

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(user_ids)} user memories to {output_path}")
    empty = [
        user_id
        for user_id, entry in output.items()
        if not str(entry.get("memory") or "").strip()
    ]
    errors = [
        user_id for user_id, entry in output.items() if entry.get("generation_error")
    ]
    print(
        f"Profile quality: users={len(output)} empty={len(empty)} errors={len(errors)}"
    )
    if empty or errors:
        raise RuntimeError(
            f"Profile synthesis incomplete: empty={len(empty)}, errors={len(errors)}; "
            f"inspect {output_path} and rerun"
        )


if __name__ == "__main__":
    main()

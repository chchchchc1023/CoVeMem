#!/usr/bin/env python3
"""Convert one official InstructRec domain to CoVeMem's tabular files."""

import argparse
from pathlib import Path

import pandas as pd


def load_source(pkl_path: str, mapping_path: str):
    df = pd.read_pickle(pkl_path)
    mapping = pd.read_csv(mapping_path)
    if "asin" not in df.columns:
        raise ValueError(f"Missing asin column: {pkl_path}")
    return df, mapping


def convert_interactions(df, output_dir: Path, dataset_name: str):
    interactions = []
    for user_id, (_, row) in enumerate(df.iterrows()):
        for timestamp, item_id in enumerate(row["asin"], start=1):
            interactions.append(
                {
                    "user_id": user_id,
                    "item_id": item_id,
                    "rating": 5.0,
                    "timestamp": timestamp,
                }
            )
    inter_df = pd.DataFrame(
        interactions, columns=["user_id", "item_id", "rating", "timestamp"]
    )
    inter_df.to_csv(output_dir / f"{dataset_name}.inter", sep="\t", index=False)
    return inter_df


def text_or_empty(value) -> str:
    return "" if value is None or pd.isna(value) else str(value)


def convert_full(df, mapping, output_dir: Path, dataset_name: str):
    inter_df = convert_interactions(df, output_dir, dataset_name)

    reviews = []
    for user_id, (_, row) in enumerate(df.iterrows()):
        item_ids = row["asin"]
        review_texts = row.get("reviewText")
        if not isinstance(review_texts, (list, tuple)):
            review_texts = [None] * len(item_ids)
        for item_id, review_text in zip(item_ids, review_texts):
            text = text_or_empty(review_text)
            if text:
                reviews.append(
                    {"user_id": user_id, "item_id": item_id, "review_text": text}
                )
    pd.DataFrame(
        reviews, columns=["user_id", "item_id", "review_text"]
    ).to_csv(output_dir / f"{dataset_name}.text", sep="\t", index=False)

    meta_df = mapping.copy()
    if "index" in meta_df.columns and "item_id" not in meta_df.columns:
        meta_df = meta_df.rename(columns={"index": "item_id"})
    missing = {"item_id", "asin", "title"}.difference(meta_df.columns)
    if missing:
        raise ValueError(f"Mapping file is missing columns: {sorted(missing)}")
    if "description" not in meta_df.columns:
        meta_df["description"] = ""
    meta_df.to_csv(output_dir / f"{dataset_name}.meta", sep="\t", index=False)

    instructions = []
    for user_id, (_, row) in enumerate(df.iterrows()):
        instructions.append(
            {
                "user_id": user_id,
                "instruction": text_or_empty(row.get("instruction")),
                "persona": text_or_empty(row.get("persona")),
            }
        )
    pd.DataFrame(
        instructions, columns=["user_id", "instruction", "persona"]
    ).to_csv(output_dir / f"{dataset_name}.instruction", sep="\t", index=False)
    return inter_df


def write_statistics(df, output_dir: Path) -> None:
    n_users = int(df["user_id"].nunique())
    n_items = int(df["item_id"].nunique())
    n_interactions = len(df)
    density = n_interactions / (n_users * n_items)
    lines = [
        f"Users: {n_users}",
        f"Items: {n_items}",
        f"Interactions: {n_interactions}",
        f"Density: {density:.6f}",
        f"Avg items/user: {n_interactions / n_users:.2f}",
        f"Avg users/item: {n_interactions / n_items:.2f}",
    ]
    (output_dir / "statistics.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert one InstructRec domain to CoVeMem input files"
    )
    parser.add_argument("--input", required=True, help="InstructRec pickle file")
    parser.add_argument("--mapping", required=True, help="Item-mapping CSV file")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument(
        "--domain", required=True, choices=("books", "movietv", "goodreads", "yelp")
    )
    parser.add_argument("--mode", choices=("basic", "full"), default="full")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_name = f"instructrec-{args.domain}"
    df, mapping = load_source(args.input, args.mapping)
    if args.mode == "basic":
        inter_df = convert_interactions(df, output_dir, dataset_name)
    else:
        inter_df = convert_full(df, mapping, output_dir, dataset_name)
    write_statistics(inter_df, output_dir)
    print(
        f"Converted {dataset_name}: users={inter_df['user_id'].nunique()} "
        f"items={inter_df['item_id'].nunique()} interactions={len(inter_df)}"
    )


if __name__ == "__main__":
    main()

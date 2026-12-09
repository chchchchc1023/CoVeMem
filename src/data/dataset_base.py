"""
Base dataset class for recommendation systems
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict


class RecDataset:
    """Base recommendation dataset with leave-one-out split"""

    def __init__(self, data_path: str, seed: int = 42):
        """
        Args:
            data_path: Path to .inter file (TSV format)
            seed: Random seed
        """
        self.data_path = Path(data_path)
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        self.df = pd.read_csv(data_path, sep="\t")

        self.n_users = self.df["user_id"].max() + 1
        self.n_items = self.df["item_id"].max() + 1
        self.n_interactions = len(self.df)

        self.user_items = defaultdict(list)
        for _, row in self.df.iterrows():
            self.user_items[int(row["user_id"])].append(int(row["item_id"]))

        self._sort_by_timestamp()

        self.train_data, self.valid_data, self.test_data = self._leave_one_out_split()

        self.user_positive_items = {
            int(user_id): frozenset(self.get_user_all_items(int(user_id)))
            for user_id in self.train_data
        }

        self.instructions = None
        self.item_metadata = None

    def _sort_by_timestamp(self):
        """Sort interactions by timestamp for each user"""
        sorted_user_items = {}
        for user_id, items in self.user_items.items():
            user_df = self.df[self.df["user_id"] == user_id].sort_values("timestamp")
            sorted_user_items[user_id] = user_df["item_id"].tolist()

        self.user_items = sorted_user_items

    def _leave_one_out_split(self) -> Tuple[Dict, Dict, Dict]:
        """
        Leave-one-out split per user
        - Test: last item
        - Valid: second last item
        - Train: all remaining items

        Returns:
            train_data: {user_id: [item_ids]}
            valid_data: {user_id: item_id}
            test_data: {user_id: item_id}
        """
        train_data = {}
        valid_data = {}
        test_data = {}

        for user_id, items in self.user_items.items():
            if len(items) < 3:
                continue

            train_data[user_id] = items[:-2]
            valid_data[user_id] = items[-2]
            test_data[user_id] = items[-1]

        return train_data, valid_data, test_data

    def get_train_interactions(self) -> List[Tuple[int, int]]:
        """Get all training interactions as (user, item) pairs"""
        interactions = []
        for user_id, items in self.train_data.items():
            for item_id in items:
                interactions.append((user_id, item_id))
        return interactions

    def get_user_train_items(self, user_id: int) -> List[int]:
        """Get training items for a user"""
        return self.train_data.get(user_id, [])

    def get_user_all_items(self, user_id: int) -> List[int]:
        """Get all items interacted by a user (train + valid + test)"""
        items = self.train_data.get(user_id, []).copy()
        if user_id in self.valid_data:
            items.append(self.valid_data[user_id])
        if user_id in self.test_data:
            items.append(self.test_data[user_id])
        return items

    def sample_negative_items(self, user_id: int, n_samples: int) -> List[int]:
        """
        Sample negative items for a user (items not interacted)

        Args:
            user_id: User ID
            n_samples: Number of negative items to sample
        """

        positives = self.user_positive_items.get(int(user_id), frozenset())
        all_negatives = np.setdiff1d(
            np.arange(self.n_items),
            np.fromiter(positives, dtype=np.int64, count=len(positives)),
            assume_unique=False,
        )

        if len(all_negatives) < n_samples:
            negatives = all_negatives.tolist()
            if negatives:
                negatives.extend([negatives[-1]] * (n_samples - len(negatives)))
            else:
                negatives = [0] * n_samples
        else:
            negatives = self.rng.choice(
                all_negatives, size=n_samples, replace=False
            ).tolist()

        return negatives

    def get_stats(self) -> Dict:
        """Get dataset statistics"""
        return {
            "n_users": self.n_users,
            "n_items": self.n_items,
            "n_interactions": self.n_interactions,
            "n_train_users": len(self.train_data),
            "n_train_interactions": sum(
                len(items) for items in self.train_data.values()
            ),
            "density": self.n_interactions / (self.n_users * self.n_items),
        }

    def __repr__(self):
        stats = self.get_stats()
        return (
            f"RecDataset(users={stats['n_users']}, items={stats['n_items']}, "
            f"interactions={stats['n_interactions']}, "
            f"density={stats['density']:.6f})"
        )

    def load_instructions(self):
        """Load user instructions and personas."""
        instruction_path = self.data_path.parent / f"{self.data_path.stem}.instruction"
        if not instruction_path.exists():
            raise FileNotFoundError(f"Instruction file not found: {instruction_path}")

        df = pd.read_csv(instruction_path, sep="\t")
        required = {"user_id", "instruction"}
        missing_columns = required.difference(df.columns)
        if missing_columns:
            raise ValueError(
                f"Instruction file is missing columns {sorted(missing_columns)}: {instruction_path}"
            )
        self.instructions = {}
        for _, row in df.iterrows():
            instruction = (
                "" if pd.isna(row["instruction"]) else str(row["instruction"]).strip()
            )
            self.instructions[int(row["user_id"])] = {
                "instruction": instruction,
                "persona": ""
                if "persona" not in row or pd.isna(row["persona"])
                else str(row["persona"]),
            }
        if not self.instructions:
            raise ValueError(f"Instruction file is empty: {instruction_path}")
        print(f"Loaded instructions for {len(self.instructions)} users")

"""BPR sampling for LightGCN memory construction."""

import random
from collections import defaultdict

import torch
from torch.utils.data import Dataset


class BPRSampler(Dataset):
    def __init__(self, rec_dataset, n_negatives: int = 1):
        self.interactions = rec_dataset.get_train_interactions()
        user_interaction_indices = defaultdict(list)
        for index, (user_id, _) in enumerate(self.interactions):
            user_interaction_indices[user_id].append(index)

        print("Pre-sampling negative items...")
        self.presampled_negatives = {}
        n_users = len(user_interaction_indices)
        processed = 0
        for user_index, (user_id, indices) in enumerate(
            user_interaction_indices.items()
        ):
            chunk_size = int(n_negatives) * 10
            negatives = rec_dataset.sample_negative_items(
                user_id, len(indices) * chunk_size
            )
            for offset, interaction_index in enumerate(indices):
                start = offset * chunk_size
                self.presampled_negatives[interaction_index] = negatives[
                    start : start + chunk_size
                ]
            processed += len(indices)
            if (user_index + 1) % 500 == 0:
                print(
                    f"  Processed {user_index + 1}/{n_users} users "
                    f"({processed}/{len(self.interactions)} interactions)"
                )
        print(f"Pre-sampled negatives for {len(self.interactions)} interactions")

    def __len__(self) -> int:
        return len(self.interactions)

    def __getitem__(self, index: int):
        user_id, positive_item = self.interactions[index]
        candidates = self.presampled_negatives[index]
        negative_item = random.choice(candidates) if candidates else 0
        return {
            "user": user_id,
            "pos_item": positive_item,
            "neg_items": negative_item,
        }


def bpr_collate_fn(batch):
    return {
        "users": torch.LongTensor([row["user"] for row in batch]),
        "pos_items": torch.LongTensor([row["pos_item"] for row in batch]),
        "neg_items": torch.LongTensor([row["neg_items"] for row in batch]),
    }

"""Read-only collaborative state tables."""

from __future__ import annotations

from typing import Tuple, Union

import torch
from torch import Tensor, nn


NodeId = Union[int, list[int], Tensor]


class VectorMemoryStorage(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        embed_dim: int,
        static_embeddings: Tuple[Tensor, Tensor],
    ) -> None:
        super().__init__()
        user_states, item_states = static_embeddings
        user_states = torch.as_tensor(user_states, dtype=torch.float32).detach()
        item_states = torch.as_tensor(item_states, dtype=torch.float32).detach()
        if user_states.shape != (int(n_users), int(embed_dim)):
            raise ValueError(
                f"static user shape {tuple(user_states.shape)} != {(int(n_users), int(embed_dim))}"
            )
        if item_states.shape != (int(n_items), int(embed_dim)):
            raise ValueError(
                f"static item shape {tuple(item_states.shape)} != {(int(n_items), int(embed_dim))}"
            )
        self.n_users = int(n_users)
        self.n_items = int(n_items)
        self.embed_dim = int(embed_dim)
        self.static_user = nn.Embedding.from_pretrained(user_states, freeze=True)
        self.static_item = nn.Embedding.from_pretrained(item_states, freeze=True)

    @property
    def device(self) -> torch.device:
        return self.static_user.weight.device

    def get_memory(self, node_type: str, node_id: NodeId) -> Tensor:
        ids = torch.as_tensor(node_id, dtype=torch.long, device=self.device)
        if node_type == "user":
            return self.static_user(ids)
        if node_type == "item":
            return self.static_item(ids)
        raise ValueError("node_type must be 'user' or 'item'")

"""
LightGCN implementation for CoVeMem static-state pretraining.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data.samplers import BPRSampler, bpr_collate_fn


class LightGCN(nn.Module):
    """LightGCN on a user-item bipartite graph."""

    def __init__(
        self, n_users: int, n_items: int, embed_dim: int = 64, n_layers: int = 3
    ) -> None:
        super().__init__()
        if n_users <= 0 or n_items <= 0 or embed_dim <= 0:
            raise ValueError("n_users, n_items, and embed_dim must be positive")
        self.n_users = int(n_users)
        self.n_items = int(n_items)
        self.embed_dim = int(embed_dim)
        self.n_layers = int(n_layers)
        self.user_embedding = nn.Embedding(n_users, embed_dim)
        self.item_embedding = nn.Embedding(n_items, embed_dim)
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)

    @staticmethod
    def edge_index_from_dataset(
        dataset, device: Optional[torch.device] = None
    ) -> Tensor:
        interactions = dataset.get_train_interactions()
        if not interactions:
            return torch.empty(2, 0, dtype=torch.long, device=device)
        users = torch.tensor(
            [u for u, _ in interactions], dtype=torch.long, device=device
        )
        items = torch.tensor(
            [i for _, i in interactions], dtype=torch.long, device=device
        )
        return torch.stack([users, items], dim=0)

    def forward(self, edge_index: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Run normalized bipartite graph convolution.

        edge_index shape is (2, E): row 0 user ids, row 1 item ids.
        """
        device = self.user_embedding.weight.device
        edge_index = edge_index.to(device=device, dtype=torch.long)
        x0 = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        embeddings = [x0]

        if edge_index.numel() == 0 or self.n_layers == 0:
            out = x0
            return out[: self.n_users], out[self.n_users :]

        user_nodes = edge_index[0]
        item_nodes = edge_index[1] + self.n_users
        src = torch.cat([user_nodes, item_nodes], dim=0)
        dst = torch.cat([item_nodes, user_nodes], dim=0)
        n_nodes = self.n_users + self.n_items
        deg = torch.zeros(n_nodes, dtype=x0.dtype, device=device)
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=x0.dtype))
        deg = deg.clamp_min(1.0)
        norm = deg[src].pow(-0.5) * deg[dst].pow(-0.5)

        x = x0
        for _ in range(self.n_layers):
            msg = x[src] * norm.unsqueeze(-1)
            next_x = torch.zeros_like(x)
            next_x.index_add_(0, dst, msg)
            x = next_x
            embeddings.append(x)

        out = torch.stack(embeddings, dim=0).mean(dim=0)
        return out[: self.n_users], out[self.n_users :]

    def score(self, users: Tensor, items: Tensor, edge_index: Tensor) -> Tensor:
        user_emb, item_emb = self.forward(edge_index)
        return (user_emb[users] * item_emb[items]).sum(dim=-1)

    def bpr_loss(
        self,
        users: Tensor,
        pos_items: Tensor,
        neg_items: Tensor,
        edge_index: Tensor,
        reg_weight: float = 1e-4,
    ) -> Tensor:
        user_emb, item_emb = self.forward(edge_index)
        u = user_emb[users]
        pos = item_emb[pos_items]
        neg = item_emb[neg_items]
        pos_scores = (u * pos).sum(dim=-1)
        neg_scores = (u * neg).sum(dim=-1)
        ranking_loss = -F.logsigmoid(pos_scores - neg_scores).mean()
        reg = (
            self.user_embedding(users).pow(2).sum(dim=-1)
            + self.item_embedding(pos_items).pow(2).sum(dim=-1)
            + self.item_embedding(neg_items).pow(2).sum(dim=-1)
        ).mean()
        return ranking_loss + reg_weight * reg

    @staticmethod
    def pretrain(
        dataset,
        embed_dim: int = 64,
        n_layers: int = 3,
        lr: float = 1e-3,
        epochs: int = 100,
        batch_size: int = 4096,
        weight_decay: float = 1e-4,
        device: Optional[torch.device] = None,
        num_workers: int = 0,
    ) -> Tuple[Tensor, Tensor]:
        """Pretrain LightGCN with BPR and return detached user/item embeddings."""
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = LightGCN(dataset.n_users, dataset.n_items, embed_dim, n_layers).to(
            device
        )
        edge_index = LightGCN.edge_index_from_dataset(dataset, device=device)
        sampler = BPRSampler(dataset, n_negatives=1)
        loader = DataLoader(
            sampler,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=bpr_collate_fn,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        model.train()
        for epoch in range(epochs):
            total = 0.0
            n_batches = 0
            for batch in tqdm(
                loader, desc=f"LightGCN epoch {epoch + 1}/{epochs}", leave=False
            ):
                users = batch["users"].to(device)
                pos = batch["pos_items"].to(device)
                neg = batch["neg_items"].to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = model.bpr_loss(
                    users, pos, neg, edge_index, reg_weight=weight_decay
                )
                loss.backward()
                optimizer.step()
                total += float(loss.detach().item())
                n_batches += 1
            print(f"LightGCN epoch {epoch + 1}: loss={total / max(n_batches, 1):.4f}")

        model.eval()
        with torch.no_grad():
            user_emb, item_emb = model(edge_index)
        return user_emb.detach().cpu(), item_emb.detach().cpu()

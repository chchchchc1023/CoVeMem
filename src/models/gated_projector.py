"""
Gated vector-to-LLM projector for CoVeMem.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class _GatedProjectionBlock(nn.Module):
    """SwiGLU-style projection block used inside the shared vector projector."""

    def __init__(self, input_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.up_proj = nn.Linear(input_dim, output_dim)
        self.gate_proj = nn.Linear(input_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(float(dropout))

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)
        nn.init.xavier_uniform_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

    def forward(self, x: Tensor) -> Tensor:
        hidden = F.silu(self.up_proj(x)) * torch.sigmoid(self.gate_proj(x))
        hidden = self.norm(hidden)
        return self.dropout(hidden)


class GatedMLPProjector(nn.Module):
    """Shared 64d vector projector for history, user, collaborative, and item memories.

    Default path: 64 -> 256 -> 1024 -> 3584.
    """

    def __init__(
        self,
        input_dim: int = 64,
        bottleneck_dim: int = 256,
        hidden_dim: int = 1024,
        output_dim: int = 3584,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or bottleneck_dim <= 0 or hidden_dim <= 0 or output_dim <= 0:
            raise ValueError(
                "input_dim, bottleneck_dim, hidden_dim, and output_dim must be positive"
            )
        self.input_dim = int(input_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.hidden_dim = int(hidden_dim)
        self.output_dim = int(output_dim)
        self.dropout_p = float(dropout)

        self.input_block = _GatedProjectionBlock(
            self.input_dim, self.bottleneck_dim, dropout=self.dropout_p
        )
        self.hidden_block = _GatedProjectionBlock(
            self.bottleneck_dim, self.hidden_dim, dropout=self.dropout_p
        )
        self.output_proj = nn.Linear(self.hidden_dim, self.output_dim)
        self.output_norm = nn.LayerNorm(self.output_dim)

        self.out_gate = nn.Parameter(torch.ones(1))
        self.reset_parameters()

    @property
    def hidden_dims(self) -> tuple[int, int]:
        return self.bottleneck_dim, self.hidden_dim

    def reset_parameters(self) -> None:
        self.input_block.reset_parameters()
        self.hidden_block.reset_parameters()
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, x: Tensor) -> Tensor:
        if x.size(-1) != self.input_dim:
            raise ValueError(
                f"Expected last dimension {self.input_dim}, got {x.size(-1)}"
            )
        hidden = self.input_block(x)
        hidden = self.hidden_block(hidden)
        return self.output_norm(self.output_proj(hidden))

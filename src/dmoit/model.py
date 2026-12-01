"""Four-branch DMOIT classifier.

Each learned token is a projection of an entire omics vector. This provides a
bounded attention sequence and avoids the original script's cross-patient
attention caused by passing a (batch, embedding) tensor to MultiheadAttention.
"""

from dataclasses import dataclass
from collections.abc import Sequence
import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    embed_dim: int = 64
    num_heads: int = 4
    num_blocks: int = 2
    num_tokens: int = 8
    dense_dim: int = 128
    dropout: float = 0.1

    def __post_init__(self):
        if min(self.embed_dim, self.num_heads, self.num_blocks, self.num_tokens, self.dense_dim) < 1:
            raise ValueError("model dimensions and block count must be positive")
        if self.embed_dim % self.num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


class _Branch(nn.Module):
    def __init__(self, input_dim: int, config: ModelConfig):
        super().__init__()
        self.projection = nn.Linear(input_dim, config.num_tokens * config.embed_dim)
        self.tokens = config.num_tokens
        self.width = config.embed_dim
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=config.embed_dim,
                nhead=config.num_heads,
                dim_feedforward=config.dense_dim,
                dropout=config.dropout,
                batch_first=True,
                norm_first=False,
            ) for _ in range(config.num_blocks)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.projection(x).reshape(x.shape[0], self.tokens, self.width)
        for block in self.blocks:
            x = block(x)
        return x.mean(dim=1)


class DMOITClassifier(nn.Module):
    """Independent omics branches plus a branch over their raw concatenation.

    Inputs are a sequence of 2-D tensors with the same batch size, in the same
    order as ``input_dims``. At least two omics are required for integration.
    """

    def __init__(self, input_dims: Sequence[int], num_classes: int = 2,
                 config: ModelConfig | None = None):
        super().__init__()
        self.input_dims = tuple(int(d) for d in input_dims)
        if len(self.input_dims) < 2 or any(d < 1 for d in self.input_dims):
            raise ValueError("input_dims must contain at least two positive dimensions")
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        self.config = config or ModelConfig()
        self.branches = nn.ModuleList(_Branch(d, self.config) for d in self.input_dims)
        self.joint_branch = _Branch(sum(self.input_dims), self.config)
        self.classifier = nn.Sequential(
            nn.LayerNorm((len(self.input_dims) + 1) * self.config.embed_dim),
            nn.Dropout(self.config.dropout),
            nn.Linear((len(self.input_dims) + 1) * self.config.embed_dim, num_classes),
        )

    def forward(self, omics: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(omics) != len(self.input_dims):
            raise ValueError(f"expected {len(self.input_dims)} omics tensors")
        batch = omics[0].shape[0]
        for x, width in zip(omics, self.input_dims):
            if x.ndim != 2 or x.shape != (batch, width):
                raise ValueError(f"each tensor must have shape (batch, {width})")
        representations = [branch(x) for branch, x in zip(self.branches, omics)]
        representations.append(self.joint_branch(torch.cat(tuple(omics), dim=1)))
        return self.classifier(torch.cat(representations, dim=1))

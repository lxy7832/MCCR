"""PyTorch adaptation of pl8787/SetRank's permutation-equivariant scorer.

The official TensorFlow 1.x code is retained unmodified under
NEW_EXPERIMENTS/setrank/source/setrank_official.  This adapter preserves its
functional blocks used by the official Istella command: 100-kernel Gaussian
mapping, multi-abstract pointwise projection, six induced masked self-attention
blocks, residual/feed-forward normalization, and a shared per-item scalar head.
The unused source `sigma` variable and legacy TensorFlow input-index plumbing
are omitted; candidate scores remain aligned to the input set order.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _init_linear(module: nn.Linear) -> None:
    nn.init.xavier_uniform_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


class SetRankAttention(nn.Module):
    """The official SetRank masked multi-head attention + residual + norm."""

    def __init__(self, hidden: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden size must be divisible by attention heads")
        self.hidden = hidden
        self.heads = heads
        self.head_dim = hidden // heads
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden, eps=1e-8)
        for layer in (self.q, self.k, self.v):
            _init_linear(layer)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        b, nq, _ = queries.shape
        nk = keys.shape[1]
        q = F.relu(self.q(queries)).view(b, nq, self.heads, self.head_dim).transpose(1, 2)
        k = F.relu(self.k(keys)).view(b, nk, self.heads, self.head_dim).transpose(1, 2)
        v = F.relu(self.v(keys)).view(b, nk, self.heads, self.head_dim).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        # All lists here have fixed length 20 and no padding, matching the
        # official masked path with all-one query/key masks.
        weights = self.dropout(torch.softmax(attn, dim=-1))
        mixed = torch.matmul(weights, v).transpose(1, 2).contiguous().view(b, nq, self.hidden)
        return self.norm(queries + mixed)


class InducedSetBlock(nn.Module):
    """SetRank's two-stage induced self-attention block (ISAB)."""

    def __init__(self, hidden: int, heads: int, num_induced: int,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.inducing = nn.Parameter(torch.empty(num_induced, hidden))
        nn.init.normal_(self.inducing, mean=0.0, std=0.1)
        self.induce_to_set = SetRankAttention(hidden, heads, dropout)
        self.set_to_induce = SetRankAttention(hidden, heads, dropout)
        self.ff1 = nn.Linear(hidden, 4 * hidden)
        self.ff1_norm = nn.LayerNorm(4 * hidden, eps=1e-8)
        self.ff2 = nn.Linear(4 * hidden, hidden)
        self.ff_norm = nn.LayerNorm(hidden, eps=1e-8)
        _init_linear(self.ff1)
        _init_linear(self.ff2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        induced = self.inducing.unsqueeze(0).expand(x.shape[0], -1, -1)
        h = self.induce_to_set(induced, x)
        x = self.set_to_induce(x, h)
        ff = self.ff1_norm(F.relu(self.ff1(x)))
        ff = self.ff2(ff)
        return self.ff_norm(x + ff)


class SetRank(nn.Module):
    """Permutation-equivariant candidate-list scorer; output shape [B, K]."""

    def __init__(self, input_dim: int = 16, hidden: int = 256, heads: int = 8,
                 blocks: int = 6, num_induced: int = 20,
                 gaussian_kernels: int = 100, dropout: float = 0.0) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden = int(hidden)
        self.heads = int(heads)
        self.blocks_count = int(blocks)
        self.num_induced = int(num_induced)
        self.gaussian_kernels = int(gaussian_kernels)
        self.gaussian_centers = nn.Parameter(torch.empty(1, 1, input_dim, gaussian_kernels))
        nn.init.uniform_(self.gaussian_centers, -1.0, 1.0)
        mapped_dim = input_dim * gaussian_kernels
        self.proj1 = nn.Linear(mapped_dim, 4 * hidden)
        self.proj1_norm = nn.LayerNorm(4 * hidden, eps=1e-8)
        self.proj2 = nn.Linear(4 * hidden, hidden)
        self.proj2_norm = nn.LayerNorm(hidden, eps=1e-8)
        self.input_dropout = nn.Dropout(dropout)
        _init_linear(self.proj1)
        _init_linear(self.proj2)
        self.blocks = nn.ModuleList(
            InducedSetBlock(hidden, heads, num_induced, dropout)
            for _ in range(blocks)
        )
        self.score = nn.Linear(hidden, 1)
        _init_linear(self.score)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != self.input_dim:
            raise ValueError(f"expected [B,K,{self.input_dim}], got {tuple(features.shape)}")
        x = torch.exp(-((features.unsqueeze(-1) - self.gaussian_centers) ** 2) / 0.01)
        x = x.flatten(start_dim=-2)
        x = self.proj1_norm(F.relu(self.proj1(x)))
        x = self.proj2_norm(self.proj2(x))
        x = self.input_dropout(x)
        for block in self.blocks:
            x = block(x)
        return self.score(x).squeeze(-1)


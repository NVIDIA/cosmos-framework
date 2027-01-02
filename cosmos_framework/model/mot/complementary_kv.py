# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Key and value projections with learned low-rank corrections for generation attention."""

import hashlib
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.tensor import DTensor, distribute_tensor

from cosmos_framework.model.mot.kv_head_expansion import GEN_KV_PROJECTION_SUFFIXES

_GEN_KV_PROJECTION_NAMES: frozenset[str] = frozenset(
    suffix.removesuffix(".weight") for suffix in GEN_KV_PROJECTION_SUFFIXES if suffix.endswith(".weight")
)


def complementary_basis(weight: torch.Tensor, heads: int, rank: int, seed: int) -> torch.Tensor:
    """FP64 SVD of the *full* original GQA projection, followed by per-head thin QR.

    Use the standard matrix-rank tolerance max(shape) * eps64 * largest singular value.
    A private generator makes conversion identical across ranks without changing training RNG.
    """
    if isinstance(weight, DTensor):
        weight = weight.full_tensor()
    w = weight.to(dtype=torch.float64)
    _, s, vh = torch.linalg.svd(w, full_matrices=False)
    tolerance = max(w.shape) * torch.finfo(w.dtype).eps * s.max()
    q = vh[s > tolerance].T
    if not 0 < rank <= w.shape[1] - q.shape[1]:
        raise ValueError(f"delta rank {rank} exceeds complementary dimension {w.shape[1] - q.shape[1]}")
    generator = torch.Generator(device=w.device).manual_seed(seed)
    residual_atol = 1e-10 * max(1.0, w.norm().item())
    bases: list[torch.Tensor] = []
    for _ in range(heads):
        z = torch.randn(w.shape[1], rank, dtype=w.dtype, device=w.device, generator=generator)
        # Reproject once to reduce cancellation when the source has a large row space.
        z = z - q @ (q.T @ z)
        z = z - q @ (q.T @ z)
        basis = torch.linalg.qr(z, mode="reduced").Q.T
        if rank == w.shape[1] - q.shape[1]:
            # At full complementary rank the last QR vector can amplify roundoff in the row space.
            # Remove that component without rotating the sampled basis or drawing more random values.
            basis = basis - (basis @ q) @ q.T
        torch.testing.assert_close(basis @ basis.T, torch.eye(rank, device=w.device, dtype=w.dtype))
        torch.testing.assert_close(
            w @ basis.T,
            torch.zeros(w.shape[0], rank, device=w.device, dtype=w.dtype),
            atol=residual_atol,
            rtol=0,
        )
        bases.append(basis)
    return torch.stack(bases)


def delta_seed(name: str) -> int:
    """Stable across workers/processes; distinct per layer and K/V projection."""
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little") % (2**63 - 1)


def like_target(value: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cast a full initialized tensor and restore the target's FSDP layout."""
    value = value.to(device=target.device, dtype=target.dtype)
    if isinstance(target, DTensor):
        return distribute_tensor(value, target.device_mesh, target.placements, src_data_rank=None)
    return value


def complementary_basis_for_target(
    weight: torch.Tensor,
    target: torch.Tensor,
    heads: int,
    seed: int,
    *,
    intermediate_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Initialize independently sampled head bases in concatenated storage."""
    if target.ndim != 2 or target.shape[0] % heads:
        raise ValueError("Delta B must have concatenated [H*r,D] shape")
    rank = target.shape[0] // heads
    basis = complementary_basis(weight, heads, rank, seed).reshape(target.shape)
    if intermediate_dtype is not None and intermediate_dtype != target.dtype:
        basis = basis.to(dtype=intermediate_dtype)
    return like_target(basis, target)


def split_kv_delta_name(name: str) -> tuple[str, str] | None:
    """Return the owning gen K/V projection prefix and factor kind for Linear factors."""
    for kind in ("a", "b"):
        suffix = f"delta_{kind}.weight"
        if name.endswith("." + suffix):
            prefix = name.removesuffix(suffix)
            if prefix.removesuffix(".").rpartition(".")[2] in _GEN_KV_PROJECTION_NAMES:
                return prefix, kind
    return None


class ComplementaryKVLinear(nn.Linear):
    """Apply a linear projection with effective weight ``weight + delta_lambda * (A @ B)``.

    For H heads of width d, per-head rank r and input width D, A has shape [H*d,H*r]
    and B has shape [H*r,D]. Each output head can use all rows of B. Checkpoints store
    the base projection as ``weight`` and the factors as ``delta_a.weight`` and ``delta_b.weight``.
    """

    head_dim: int
    delta_rank: int
    delta_lambda: float
    delta_a: nn.Linear
    delta_b: nn.Linear

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        head_dim: int,
        rank: int,
        delta_lambda: float,
        bias: bool = False,
    ) -> None:
        if not isinstance(rank, int) or isinstance(rank, bool) or not 0 < rank <= in_features:
            raise ValueError("delta rank must be a positive integer no larger than input width")
        if not math.isfinite(delta_lambda) or delta_lambda == 0:
            raise ValueError("delta lambda must be finite and nonzero")
        if out_features % head_dim:
            raise ValueError("output width must be divisible by head_dim")
        super().__init__(in_features, out_features, bias=bias)
        self.head_dim = head_dim
        self.delta_rank = rank
        self.delta_lambda = delta_lambda
        heads = out_features // head_dim
        self.delta_a = nn.Linear(
            heads * rank, out_features, bias=False, device=self.weight.device, dtype=self.weight.dtype
        )
        self.delta_b = nn.Linear(
            in_features, heads * rank, bias=False, device=self.weight.device, dtype=self.weight.dtype
        )
        nn.init.zeros_(self.delta_a.weight)
        nn.init.zeros_(self.delta_b.weight)

    @property
    def delta_a_weight(self) -> torch.Tensor:  # [H*d,H*r]
        return self.delta_a.weight

    @property
    def delta_b_weight(self) -> torch.Tensor:  # [H*r,D]
        return self.delta_b.weight

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # [...,D] -> [...,H*d]
        delta = self.delta_a_weight @ self.delta_b_weight  # [H*d,D]
        effective_weight = self.weight + self.delta_lambda * delta  # [H*d,D]
        return F.linear(input, effective_weight, self.bias)  # [...,H*d]


def pool_kv_heads(weight: torch.Tensor, head_dim: int, pooled_heads: int) -> torch.Tensor:
    """Mean contiguous sibling heads in FP64, retaining the source row order."""
    if isinstance(weight, DTensor):
        weight = weight.full_tensor()
    if weight.ndim != 2 or head_dim <= 0 or weight.shape[0] % head_dim:
        raise ValueError("Invalid K/V projection shape or head_dim")
    heads = weight.shape[0] // head_dim
    if isinstance(pooled_heads, bool) or not isinstance(pooled_heads, int) or not 0 < pooled_heads < heads:
        raise ValueError("pooled_num_kv_heads must be a positive integer smaller than the MHA head count")
    if heads % pooled_heads:
        raise ValueError("MHA head count must be divisible by pooled_num_kv_heads")
    return weight.to(torch.float64).reshape(pooled_heads, heads // pooled_heads, head_dim, -1).mean(1).flatten(0, 1)

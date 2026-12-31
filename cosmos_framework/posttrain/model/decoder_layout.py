# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Shape information shared by packed training and the CPU cost planner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DecoderLayout:
    depth: int
    heads: int
    kv_heads: int
    head_dim: int
    window: int
    full_layers: tuple[int, ...]

    @classmethod
    def from_config(cls, config: Any) -> DecoderLayout:
        depth = config.num_hidden_layers
        heads = config.num_attention_heads
        kv = config.num_key_value_heads
        dim = config.head_dim
        if min(depth, heads, kv, dim) < 1 or heads % kv:
            raise ValueError("Invalid decoder attention geometry")
        types = getattr(config, "layer_types", None)
        if types is None:
            # Unresolved export dictionaries may only describe an interval.
            interval = config.full_attention_interval
            if interval < 1:
                raise ValueError("Expected a positive full-attention interval")
            full = tuple(range(interval - 1, depth, interval))
        else:
            if len(types) != depth or any(t not in ("full_attention", "sliding_attention") for t in types):
                raise ValueError("Invalid decoder layer types")
            full = tuple(i for i, t in enumerate(types) if t == "full_attention")
        return cls(depth, heads, kv, dim, config.sliding_window, full)

    def _projections(self, config: Any) -> int:
        """Active decoder weights per token, with only the requested experts."""
        dense_ids = getattr(config, "mlp_only_layers", None)
        dense = len(set([0] if dense_ids is None else dense_ids))
        width = config.hidden_size
        projections = 2 * self.depth * width * (self.heads + self.kv_heads) * self.head_dim
        projections += dense * 3 * width * config.intermediate_size
        latent = config.moe_latent_size
        projections += (self.depth - dense) * (
            config.num_experts * width
            + 2 * width * latent
            + 3 * width * config.num_shared_experts * config.shared_expert_intermediate_size
            + 3 * latent * config.num_experts_per_tok * config.moe_intermediate_size
        )
        return projections

    def forward_flops(self, config: Any, lengths: list[int], scored: int) -> int:
        """Use logical documents, causal attention pairs and only supervised vocabulary rows."""
        channels = self.heads * self.head_dim
        full = len(self.full_layers)
        result = 2 * self._projections(config) * sum(lengths)
        for length in lengths:
            width = min(self.window, length)
            sliding_pairs = width * (width + 1) // 2 + (length - width) * width
            result += 2 * channels * full * length * (length + 1)
            result += 4 * channels * (self.depth - full) * sliding_pairs
        return result + 2 * config.hidden_size * config.vocab_size * scored

    def work_weight(self, config: Any) -> int:
        """Linear projection and sliding-attention FLOPs in units of the full attention L² coefficient."""
        projections = self._projections(config)
        channels = self.heads * self.head_dim
        full = len(self.full_layers)
        if not full:
            raise ValueError("A quadratic balance weight requires full attention")
        return (2 * projections + (self.depth - full) * 4 * channels * self.window) // (2 * full * channels) + 1

    def supports_cp4(self, degree: int) -> bool:
        return (
            degree == 4
            and self.heads % degree == 0
            and self.kv_heads == degree
            and self.head_dim == 128
            and self.window == 512
        )

    def validate_full_layers(self, actual: tuple[int, ...]) -> None:
        if not actual or self.full_layers != actual:
            raise ValueError("Configured full attention does not match the assembled decoder")

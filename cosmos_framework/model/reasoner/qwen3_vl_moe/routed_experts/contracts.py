# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Backend configuration, compatibility errors and backend-neutral preparation protocols for routed experts."""

from dataclasses import dataclass
from typing import Protocol

import torch

# Grouped GEMMs of the native experts: "torch" (``torch._grouped_mm``) or "quack_dynamic"
# (``quack_grouped_mm``: dynamically scheduled, so a concurrent NCCL kernel costs only the SMs it holds).
GROUPED_GEMMS = ("torch", "quack_dynamic")


@dataclass(frozen=True)
class MoEBackendConfig:
    """Routed-expert kernel policy.

    ``backend`` and ``precision`` are the inference policy; training always runs the native experts.
    ``grouped_gemm`` (one of :data:`GROUPED_GEMMS`) selects the grouped GEMM those native experts run,
    forward and backward: in training, and in inference whenever the native path runs (``backend``
    "native", or a fallback to it). The training and inference loaders set it from ``MoEConfig.grouped_gemm``
    through ``interface.configure_moe_grouped_gemm``.
    """

    backend: str = "native"
    precision: str = "bf16"
    grouped_gemm: str = "torch"

    def __post_init__(self) -> None:
        if self.backend not in {
            "native",
            "auto",
            "deep_gemm",
            "flash_infer_cutedsl",
            "flash_infer_cutlass",
            "flash_infer_hopper_mega_moe",
        }:
            raise ValueError(f"Unsupported MoE backend: {self.backend}")
        if self.precision not in {"bf16", "nvfp4"}:
            raise ValueError(f"Unsupported MoE precision: {self.precision}")
        if self.precision == "nvfp4" and self.backend != "flash_infer_cutlass":
            raise ValueError("NVFP4 requires explicit flash_infer_cutlass selection")
        if self.grouped_gemm not in GROUPED_GEMMS:
            raise ValueError(f"Unsupported MoE grouped GEMM {self.grouped_gemm!r}; expected one of {GROUPED_GEMMS}")


class BackendUnavailable(ValueError):
    """A known dependency, hardware, or shape constraint excludes a backend."""


class PreparedMoE(Protocol):
    """Backend-private prepared weights and scratch; never checkpointed."""

    name: str

    def forward(
        self,
        hidden_states: torch.Tensor,  # [T,D]
        scores: torch.Tensor,  # [T,K]
        indices: torch.Tensor,  # [T,K]
    ) -> torch.Tensor: ...  # [T,D]

    def close(self) -> None: ...


class PackedMoE(Protocol):
    """Shape-independent derived weights; workspaces have a separate lifetime."""

    name: str

    def prepare(self, num_tokens: int) -> PreparedMoE: ...

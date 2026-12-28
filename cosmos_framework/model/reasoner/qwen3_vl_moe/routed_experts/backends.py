# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Inference backend selection and lazy construction of packed expert weights."""

import torch

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import (
    BackendUnavailable,
    MoEBackendConfig,
    PackedMoE,
)


def backend_candidates(config: MoEBackendConfig) -> tuple[str, ...]:
    """Preserve explicit selection and the established automatic preference order.

    Hopper MegaMoE is never automatic: it runs only on experts whose rows the inference loader reordered.
    """
    if config.backend != "auto":
        return (config.backend,)
    return ("deep_gemm", "flash_infer_cutedsl", "flash_infer_cutlass")


def validate_accelerated_weights(gate_up_proj: torch.Tensor, activation: str) -> None:  # [E,2I,D]
    """Check common constraints before entering a CUDA context or importing kernels."""
    if gate_up_proj.device.type != "cuda" or gate_up_proj.dtype != torch.bfloat16:
        raise BackendUnavailable("Accelerated experts require CUDA BF16 parameters")
    if activation != "silu":
        raise BackendUnavailable("Accelerated experts require SiLU/SwiGLU")


def pack_weights(
    backend: str,
    gate_up_proj: torch.Tensor,  # [E,2I,D], output-first storage
    down_proj: torch.Tensor,  # [E,D,I]
    top_k: int,
    precision: str,
) -> PackedMoE:
    """Load only the selected implementation; each backend owns its weight layout."""
    if backend == "deep_gemm":
        from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.deep_gemm import (
            pack_weights as pack,
        )

        kernel = "mega"
    else:
        from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.flash_infer import (
            pack_weights as pack,
        )

        kernel = "cutedsl" if backend == "flash_infer_cutedsl" else "cutlass"
    return pack(gate_up_proj, down_proj, top_k, kernel, precision)

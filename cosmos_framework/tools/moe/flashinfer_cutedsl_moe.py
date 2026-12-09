# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Compatibility imports for the model-owned MoE adapter used by benchmarks."""

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.flash_infer import (
    flashinfer_cutedsl_moe,
    prepare_flashinfer_cutedsl_moe,
    release_flashinfer_cutedsl_moe,
)

__all__ = ["flashinfer_cutedsl_moe", "prepare_flashinfer_cutedsl_moe", "release_flashinfer_cutedsl_moe"]

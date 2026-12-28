# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Routed MoE expert options, shared by the reasoner and generator pipelines (training and inference)."""

import attrs


@attrs.define(slots=False)
class MoEConfig:
    # Grouped GEMM the native routed MoE experts run, forward and backward: "torch"
    # (``torch._grouped_mm``) or "quack_dynamic" (quack CuTe-DSL kernels with a dynamic tile
    # scheduler, SM100 only). ``torch._grouped_mm`` schedules tiles statically over every SM, so a
    # concurrent NCCL kernel (FSDP all-gather or reduce-scatter) holding even a few SMs slows it
    # ~1.4-1.7x; the dynamic scheduler loses only the SMs that are taken. The training pipelines and
    # the inference loaders apply it to their model's experts (``MoEBackendConfig.grouped_gemm``)
    # before compiling. Inference uses it whenever the native experts run (MoE backend "native", or a
    # fallback to it); where quack cannot run (not SM100, or quack-kernels missing) training and
    # inference keep ``torch._grouped_mm`` with a warning.
    grouped_gemm: str = "torch"

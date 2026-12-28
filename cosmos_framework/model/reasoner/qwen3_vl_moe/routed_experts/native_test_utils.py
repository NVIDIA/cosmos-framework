# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Opt-in CPU hardware substitutes for native-expert and MoT integration tests."""

import pytest
import torch
from triton.runtime.interpreter import InterpretedFunction

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import native_kernels


def _cpu_grouped_mm(
    inputs: torch.Tensor,  # [T,D]
    weights: torch.Tensor,  # [E,D,O]
    *,
    offs: torch.Tensor,  # [E]
) -> torch.Tensor:  # [T,O]
    outputs: list[torch.Tensor] = []
    start = 0
    for expert, end in enumerate(offs.tolist()):
        outputs.append(inputs[start:end] @ weights[expert])  # [T_expert,O]
        start = end
    # Grouped-MM callers may reserve unused alignment capacity after the final expert.
    outputs.append(inputs.new_zeros((inputs.shape[0] - start, weights.shape[-1])))  # [T-start,O]
    return torch.cat(outputs)  # [T,O]


@pytest.fixture
def cpu_native_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    # Substitute hardware-specific GEMMs and interpret the real Triton index kernel;
    # routing, padding, dispatch/combine, DTensor parameters and autograd are production code.
    monkeypatch.setattr(torch, "_grouped_mm", _cpu_grouped_mm)
    monkeypatch.setattr(
        native_kernels, "_fill_indices_kernel", InterpretedFunction(native_kernels._fill_indices_kernel.fn)
    )

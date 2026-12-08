# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the sm120 cuBLAS workaround in the neighborhood-attention block (``contiguous_for_sm120_linear``)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest
import torch

from cosmos_framework.model.tokenizer.lidar.network.transformer_vae import (
    CircularNeighborhoodSelfAttentionBlock,
    contiguous_for_sm120_linear,
)


def _block(dim: int = 128, num_heads: int = 4) -> CircularNeighborhoodSelfAttentionBlock:
    return CircularNeighborhoodSelfAttentionBlock(dim=dim, num_heads=num_heads, kernel_size=[5, 45])


def _is_sm120() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] == 12


@pytest.mark.L0
@pytest.mark.CPU
def test_after_attn_on_cpu_returns_the_cropped_view_unchanged() -> None:
    x = torch.randn(2, 6, 8 + 44, 3)
    out = _block().after_attn(x)
    assert out.data_ptr() == x[:, :, 22:-22].data_ptr()
    assert not out.is_contiguous()
    assert torch.equal(out, x[:, :, 22:-22])
    assert contiguous_for_sm120_linear(x[:, :, 22:-22]).data_ptr() == x[:, :, 22:-22].data_ptr()


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_after_attn_copies_only_on_sm120() -> None:
    x = torch.randn(2, 6, 8 + 44, 3, device="cuda", dtype=torch.bfloat16)
    out = _block().after_attn(x)
    assert torch.equal(out, x[:, :, 22:-22])
    if _is_sm120():
        assert out.is_contiguous()
    else:
        # Other architectures keep the existing view, so their GEMM kernels and numerics are unchanged.
        assert not out.is_contiguous()
        assert out.data_ptr() == x[:, :, 22:-22].data_ptr()


# Reproduces the decoder's 512-row level (8 frames x 512 rows, 512 + 2 * 22 columns, 128 channels, bf16) with the
# out_proj weight placed at the very end of its own 2 MiB device allocation (caching allocator off, so the allocation
# boundary is a real mapping boundary). Without the workaround, cuBLAS's sm120 kernel reads past the weight and the
# Linear faults with "an illegal memory access".
_SM120_REPRO = textwrap.dedent(
    """
    import torch
    from cosmos_framework.model.tokenizer.lidar.network.transformer_vae import (
        CircularNeighborhoodSelfAttentionBlock,
    )

    torch.manual_seed(0)
    block = CircularNeighborhoodSelfAttentionBlock(dim=128, num_heads=4, kernel_size=[5, 45])
    attn = torch.randn(8, 512, 512 + 44, 128, device="cuda", dtype=torch.bfloat16)
    n = (2 << 20) // 2
    buf = torch.zeros(n, device="cuda", dtype=torch.bfloat16)
    weight = buf[n - 128 * 128 :].view(128, 128)
    weight.copy_(torch.randn(128, 128, device="cuda", dtype=torch.bfloat16) * 0.05)
    h = block.after_attn(attn)
    out = torch.nn.functional.linear(h, weight)
    torch.cuda.synchronize()
    ref = h[-1, -1].float() @ weight.float().T
    assert (out[-1, -1].float() - ref).abs().max().item() < 0.05
    print("SM120_REPRO_OK")
    """
)


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.skipif(not _is_sm120(), reason="regression test for an sm120-only cuBLAS kernel")
def test_cropped_attention_linear_does_not_fault_on_sm120() -> None:
    env = {**os.environ, "PYTORCH_NO_CUDA_MEMORY_CACHING": "1", "CUDA_LAUNCH_BLOCKING": "1"}
    result = subprocess.run(
        [sys.executable, "-c", _SM120_REPRO], env=env, capture_output=True, text=True, timeout=300, check=False
    )
    assert result.returncode == 0 and "SM120_REPRO_OK" in result.stdout, result.stderr[-2000:]

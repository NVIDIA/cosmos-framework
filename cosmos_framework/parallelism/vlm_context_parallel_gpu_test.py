# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""NCCL/fullgraph validation for the Reasoner decoder's compiled CP exchange.

Run the exchange test on two or four GPUs. Use eight or sixteen ranks for the GQA test:

    torchrun --standalone --nproc_per_node=2 -m pytest \
        cosmos_framework/parallelism/vlm_context_parallel_gpu_test.py --L1 -q -s
"""

import os
from datetime import timedelta
from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from cosmos_framework.parallelism.vlm_context_parallel import (
    sequence_all_to_all,
    sequence_all_to_all_dtensor,
)

pytestmark = [pytest.mark.L1, pytest.mark.GPU]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_compiled_cp_exchange_matches_eager_nccl(dtype: torch.dtype) -> None:
    """Check the paired attention exchanges and their gradients on real NCCL ranks."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if not torch.cuda.is_available() or world_size not in (2, 4):
        pytest.skip("Requires torchrun with two or four GPUs")

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    initialized_here = not dist.is_initialized()
    if initialized_here:
        dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    assert dist.get_backend() == "nccl"
    try:
        rank = dist.get_rank()
        mesh = init_device_mesh("cuda", (world_size,))
        group = mesh.get_group()
        torch.manual_seed(1207 + rank)
        local = torch.randn(1, 8, 8, 16, device="cuda", dtype=dtype)  # [B,H,T_cp,D]
        reference_input = local.detach().clone().requires_grad_()  # [B,H,T_cp,D]
        compiled_input = local.detach().clone().requires_grad_()  # [B,H,T_cp,D]

        def reference_exchange(
            x: torch.Tensor,  # [B,H,T_cp,D]
        ) -> tuple[torch.Tensor, torch.Tensor]:  # [B,H_cp,T,D], [B,T_cp,H,D]
            heads = sequence_all_to_all(x, group, scatter_dim=1, gather_dim=2)  # [B,H_cp,T,D]
            attended = heads.sin().transpose(1, 2)  # [B,T,H_cp,D]
            output = sequence_all_to_all(attended, group, scatter_dim=1, gather_dim=2)  # [B,T_cp,H,D]
            return heads, output

        def compiled_exchange(
            x: torch.Tensor,  # [B,H,T_cp,D]
        ) -> tuple[torch.Tensor, torch.Tensor]:  # [B,H_cp,T,D], [B,T_cp,H,D]
            heads = sequence_all_to_all_dtensor(x, mesh, scatter_dim=1, gather_dim=2)  # [B,H_cp,T,D]
            attended = heads.sin().transpose(1, 2)  # [B,T,H_cp,D]
            output = sequence_all_to_all_dtensor(attended, mesh, scatter_dim=1, gather_dim=2)  # [B,T_cp,H,D]
            return heads, output

        expected_heads, expected_output = reference_exchange(reference_input)  # [B,H_cp,T,D], [B,T_cp,H,D]
        compiled = torch.compile(compiled_exchange, backend="inductor", dynamic=True, fullgraph=True)
        actual_heads, actual_output = compiled(compiled_input)  # [B,H_cp,T,D], [B,T_cp,H,D]
        tolerance = 2e-2 if dtype == torch.bfloat16 else 1e-5
        torch.testing.assert_close(actual_heads, expected_heads, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(actual_output, expected_output, atol=tolerance, rtol=tolerance)

        (expected_heads.float().square().mean() + expected_output.float().square().mean()).backward()
        (actual_heads.float().square().mean() + actual_output.float().square().mean()).backward()
        torch.testing.assert_close(compiled_input.grad, reference_input.grad, atol=tolerance, rtol=tolerance)
    finally:
        if initialized_here:
            dist.destroy_process_group()


def test_cp_above_kv_heads_matches_unsplit_attention() -> None:
    """Compare Ultra-shaped GQA outputs and each input gradient against the dense CUDA path."""
    from types import SimpleNamespace

    from cosmos_framework.model.attention.hf_attention_cosmos import hf_attention_cosmos
    from cosmos_framework.model.reasoner.parallelize import apply_cp

    size = int(os.environ.get("WORLD_SIZE", "1"))
    if size not in (8, 16) or not torch.cuda.is_available():
        pytest.skip("Requires torchrun with eight or sixteen GPUs")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    initialized_here = not dist.is_initialized()
    if initialized_here:
        dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    try:
        mesh = init_device_mesh("cuda", (size,))
        rank = dist.get_rank()
        for dtensor_exchange in (False, True):
            module = torch.nn.Module()
            setattr(module, "is_causal", True)
            text = SimpleNamespace(_attn_implementation="cosmos", num_attention_heads=64, num_key_value_heads=4)
            spec = SimpleNamespace(
                fused_ce_enabled=False,
                external_objective=True,
                text_config=text,
                require_default_rope=False,
                attention_modules=(module,),
                requires_packed=False,
                position_axes=3,
                keep_full_inputs=False,
                fusion_module=None,
            )
            torch.manual_seed(734)
            inputs = [
                torch.randn(2, h, 256, 128, device="cuda", dtype=torch.bfloat16).requires_grad_()  # [B,H,T,D]
                for h in (64, 4, 4)
            ]
            ref, _ = hf_attention_cosmos(module, *inputs, attention_mask=None)  # [B,T,H,D]
            upstream = torch.randn_like(ref)  # [B,T,H,D]
            ref.backward(upstream)
            model: Any = SimpleNamespace(model=module, context_parallel_spec=lambda: spec)
            apply_cp(model, mesh.get_group(), compile_cp_mesh=mesh if dtensor_exchange else None)
            shard = slice(rank * 256 // size, (rank + 1) * 256 // size)
            local = [x.detach()[:, :, shard].contiguous().requires_grad_() for x in inputs]  # each [B,H,T_cp,D]
            actual, _ = hf_attention_cosmos(module, *local, attention_mask=None)  # [B,T_cp,H,D]
            actual.backward(upstream[:, shard].contiguous())
            pairs = [(actual, ref[:, shard])]  # [B,T_cp,H,D]
            for x, y in zip(local, inputs, strict=True):
                assert x.grad is not None and y.grad is not None
                pairs.append((x.grad, y.grad[:, :, shard]))  # [B,H,T_cp,D]
            for measured, expected in pairs:
                # Gradient norms also catch summing only one of the replicated K/V head contributions.
                relative_error = (measured.float() - expected.float()).norm() / expected.float().norm()  # []
                assert relative_error.item() < 0.012
    finally:
        if initialized_here:
            dist.destroy_process_group()

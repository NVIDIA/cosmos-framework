#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Run Nano schedule checks and rank-local Flash kernels from a vLLM-Omni source checkout."""

import json
import os
from itertools import product
from pathlib import Path

import torch
import torch.distributed as dist

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def check_recipe(name, rank):
    from vllm_omni.diffusion.attention.strategy import AttentionOperation, ForwardStrategyPlan
    from vllm_omni.diffusion.data import BlockSparseAttentionSpec, OmniDiffusionConfig
    from vllm_omni.diffusion.forward_context import ForwardContext, override_forward_context

    recipe = json.loads((ASSETS / f"{name}.json").read_text())
    config = OmniDiffusionConfig(model=str(ASSETS), diffusion_attention_config=recipe)
    strategy = config.diffusion_attention_config.strategy
    operations = [AttentionOperation(f"gen.{i}", i, "cosmos3.gen", "self", component="transformer") for i in range(36)]
    backend = "FLASH_ATTN" if name == "flash" else "SAGE_ATTN"
    for mode, tokens, step in product((None, "transfer"), (6143, 6144), (9, 10)):
        plan = ForwardStrategyPlan.from_strategy(strategy, schedule_name=mode)
        context = ForwardContext(generation_tokens=tokens, denoise_step_idx=step, total_denoise_steps=35)
        with override_forward_context(context):
            layout = plan.current_layout()
        for op in operations:
            method = strategy.assignments(op)[layout]
            sparse = mode is None and tokens == 6144 and step == 10 and op.layer not in {1, 2, 22, 31, 32, 33}
            is_sparse = isinstance(method, BlockSparseAttentionSpec)
            expected_backend = "FLASH_ATTN" if sparse else backend
            if is_sparse != sparse or method.backend != expected_backend:
                raise RuntimeError(f"Unexpected routing: {name} {mode} {tokens} {step} {op.layer}")
    print("ROUTING PASS", rank, name, flush=True)
    return config, operations[0], plan.layout_names


@torch.inference_mode()
def check_flash(rank, config, operation, names):
    from vllm_omni.diffusion.attention.layer import build_attention
    from vllm_omni.diffusion.config import set_current_diffusion_config

    from tests.helpers.block_sparse import make_attention_inputs, selected_attention_reference

    with set_current_diffusion_config(config):
        layer = build_attention(
            operation=operation,
            role="cosmos3.gen",
            role_category="self",
            num_heads=4,
            num_kv_heads=2,
            head_size=128,
            causal=False,
            softmax_scale=128**-0.5,
        )
        q, k, v = make_attention_inputs(q_len=513, kv_len=2049)
        q.add_(rank * 0.01)
        dense = layer.for_layout(names.index("dense"))(q, k, v)
        if not torch.isfinite(dense).all():
            raise RuntimeError("Non-finite dense output")
        executor = layer.for_layout(names.index("mixed60"))
        impl = executor.attention
        result = executor(q, k, v)
        selection = impl.selector.select(q, k, impl.scale, 0)
        expected = selected_attention_reference(q, k, v, selection, impl.scale, impl.block_size)
        torch.testing.assert_close(result.float(), expected, atol=0.004, rtol=0.02)
        print("FA4 PASS", rank, "max_abs", (result.float() - expected).abs().max().item(), flush=True)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        if dist.get_world_size() != 4:
            raise RuntimeError("Launch four local ranks")
        check_flash(rank, *check_recipe("flash", rank))
        check_recipe("sage", rank)
        count = torch.ones(1, device="cuda")
        dist.all_reduce(count)
        if count.item() != 4:
            raise RuntimeError("Unexpected reduction")
        if rank == 0:
            print("PASS 4 ranks", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

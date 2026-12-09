# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""GPU contract and fullgraph regression for the single-rank BF16 Mega adapter."""

import tempfile

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("deep_gemm")
import deep_gemm

from cosmos_framework.tools.moe.deepgemm_bf16 import bf16_mega_moe


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="DeepGEMM BF16 Mega requires an SM10x GPU",
)
def test_fullgraph_and_replay() -> None:
    if dist.is_initialized():
        pytest.skip("Run this single-rank test in its own process")
    torch.cuda.set_device(0)
    torch.manual_seed(1234)
    tokens, hidden, intermediate, experts, topk = 128, 2048, 768, 128, 8
    with tempfile.TemporaryDirectory() as rendezvous:
        dist.init_process_group("gloo", init_method=f"file://{rendezvous}/store", rank=0, world_size=1)
        buffer = None
        try:
            buffer = deep_gemm.SymmBuffer(
                dist.group.WORLD, experts, tokens, topk, hidden, intermediate, mma_type="bf16xbf16"
            )
            w1 = torch.randn(experts, 2 * intermediate, hidden, device="cuda", dtype=torch.bfloat16) * 0.02  # [E,2I,D]
            w2 = torch.randn(experts, hidden, intermediate, device="cuda", dtype=torch.bfloat16) * 0.02  # [E,D,I]
            w1, w2 = deep_gemm.transform_weights_for_mega_moe(w1, w2)  # [E,2I,D], [E,D,I]
            x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)  # [T,D]
            ids = torch.rand(tokens, experts, device="cuda").topk(topk).indices  # [T,K]
            scores = torch.softmax(torch.randn(tokens, topk, device="cuda"), dim=-1).bfloat16()  # [T,K]

            def adapted(
                value: torch.Tensor, routes: torch.Tensor, weights: torch.Tensor, workspace: torch.Tensor
            ) -> torch.Tensor:  # [T,D], [T,K], [T,K], [bytes] -> [T,D]
                return bf16_mega_moe(value, routes, weights, w1, w2, workspace, buffer.num_max_tokens_per_rank)  # [T,D]

            def reference(
                value: torch.Tensor, routes: torch.Tensor, weights: torch.Tensor
            ) -> torch.Tensor:  # [T,D], [T,K], [T,K] -> [T,D]
                buffer.x[:tokens].copy_(value)  # [T,D]
                buffer.topk_idx[:tokens].copy_(routes)  # [T,K]
                buffer.topk_weights[:tokens].copy_(weights)  # [T,K]
                result = torch.empty_like(value)  # [T,D]
                deep_gemm.bf16_mega_moe(result, w1, w2, buffer, fast_math=False)  # result: [T,D]
                return result  # [T,D]

            # Opcheck exercises schema, fake output metadata, and AOT functionalization.
            torch.library.opcheck(
                bf16_mega_moe, (x, ids, scores, w1, w2, buffer.buffer, buffer.num_max_tokens_per_rank, False)
            )
            with torch.inference_mode():
                compiled = torch.compile(adapted, fullgraph=True, dynamic=False)
                expected = reference(x, ids, scores)  # [T,D]
                actual = compiled(x, ids, scores, buffer.buffer)  # [T,D]
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                saved_output = actual.clone()  # [T,D]
                # Use a distinct workspace allocation: stale captured pointers would fail this check.
                other_workspace = buffer.buffer.clone()  # [bytes]
                for _ in range(3):
                    x.normal_()  # [T,D]
                    ids.copy_(torch.rand(tokens, experts, device="cuda").topk(topk).indices)  # [T,K]
                    scores.copy_(torch.softmax(torch.randn(tokens, topk, device="cuda"), dim=-1))  # [T,K]
                    expected = reference(x, ids, scores)  # [T,D]
                    changed = compiled(x, ids, scores, other_workspace)  # [T,D]
                    torch.testing.assert_close(changed, expected, rtol=0, atol=0)
                    torch.testing.assert_close(actual, saved_output, rtol=0, atol=0)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    replayed = compiled(x, ids, scores, other_workspace)  # [T,D]
                for _ in range(3):
                    x.normal_()  # [T,D]
                    ids.copy_(torch.rand(tokens, experts, device="cuda").topk(topk).indices)  # [T,K]
                    scores.copy_(torch.softmax(torch.randn(tokens, topk, device="cuda"), dim=-1))  # [T,K]
                    expected = reference(x, ids, scores)  # [T,D]
                    graph.replay()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(replayed, expected, rtol=0, atol=0)
        finally:
            if buffer is not None:
                buffer.destroy()
            dist.destroy_process_group()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""GPU schema, functionalization, fullgraph, and replay checks for FlashInfer BF16."""

import os

import pytest
import torch

pytest.importorskip("flashinfer")
try:
    from flashinfer.moe_ep.backends.mega.kernel.sm100.bf16_bf16_bf16_cutedsl.weights import preprocess_mega_weights
    from flashinfer.moe_ep.kernel_src.sm100.cutedsl_megamoe import (
        bf16_mega_moe as direct_bf16_mega_moe,
    )
    from flashinfer.moe_ep.kernel_src.sm100.cutedsl_megamoe import get_symm_buffer_for_bf16_mega_moe
    from flashinfer.moe_ep.kernel_src.sm100.cutedsl_megamoe.shim import bf16 as bf16_shim
    from flashinfer.moe_ep.kernel_src.sm100.cutedsl_megamoe.shim import comm as comm_shim
    from flashinfer.moe_ep.weights import MoEWeightPack

    # The adapter also imports private shim modules absent from some FlashInfer releases.
    _adapter_api = (
        bf16_shim.MegaMoEBf16Frontend,
        bf16_shim.MegaMoEBf16Inputs,
        bf16_shim.MegaMoEBf16SymmBuffer,
        comm_shim._CompiledMega,
    )
except (ImportError, AttributeError) as error:
    pytest.skip(
        f"Requires the private CuTeDSL MegaMoE API from FlashInfer a31c725: {error}",
        allow_module_level=True,
    )

from cosmos_framework.tools.moe.flashinfer_cutedsl_moe import (
    flashinfer_cutedsl_moe,
    prepare_flashinfer_cutedsl_moe,
    release_flashinfer_cutedsl_moe,
)


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="FlashInfer SM100 BF16 Mega requires an SM10x GPU",
)
def test_fullgraph_and_replay() -> None:
    if os.environ.get("MEGA_NO_DIST") != "1":
        pytest.skip("Run this test with MEGA_NO_DIST=1 in its own process")
    torch.cuda.set_device(0)
    torch.manual_seed(1234)
    tokens, hidden, intermediate, experts, topk = 128, 2048, 768, 128, 8
    buffer = get_symm_buffer_for_bf16_mega_moe(experts, tokens, topk, hidden, intermediate, 0, 1)
    handle: int | None = None
    try:
        w1 = torch.randn(experts, 2 * intermediate, hidden, device="cuda", dtype=torch.bfloat16) * 0.02  # [E,2I,D]
        w2 = torch.randn(experts, hidden, intermediate, device="cuda", dtype=torch.bfloat16) * 0.02  # [E,D,I]
        packed1, packed2 = preprocess_mega_weights(
            MoEWeightPack(w13=w1, w2=w2), intermediate_size=intermediate, hidden_size=hidden
        )  # ([E,D,2I],None), ([E,I,D],None)
        x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)  # [T,D]
        ids = torch.rand(tokens, experts, device="cuda").topk(topk).indices  # [T,K]
        scores = torch.softmax(torch.randn(tokens, topk, device="cuda"), dim=-1)  # [T,K]

        def reference() -> torch.Tensor:  # returns [T,D]
            buffer.x.copy_(x)  # [T,D]
            buffer.topk_idx.copy_(ids)  # [T,K]
            buffer.topk_weights.copy_(scores)  # [T,K]
            output = torch.empty_like(x)  # [T,D]
            direct_bf16_mega_moe(output, packed1, packed2, buffer, num_tokens=tokens)  # output: [T,D]
            return output  # [T,D]

        reference()  # [T,D]; warm the external kernel before preparing its handle
        handle = prepare_flashinfer_cutedsl_moe(buffer)
        mega = buffer._frontend._mega
        assert mega is not None
        scratch = (
            buffer.x,
            buffer.topk_idx,
            buffer.topk_weights,
            buffer.combine_output,
            mega.local_workspace,
            mega.shared_workspace,
        )  # ([T,D],[T,K],[T,K],[T,K,D],[local_bytes],[shared_bytes])

        # Opcheck exercises declared mutations, fake metadata, and AOT functionalization.
        checks = torch.library.opcheck(
            flashinfer_cutedsl_moe, (x, ids, scores, packed1[0], packed2[0], *scratch, handle)
        )
        assert all(value == "SUCCESS" for value in checks.values()), checks

        def adapted(
            value: torch.Tensor,  # [T,D]
            routes: torch.Tensor,  # [T,K]
            weights: torch.Tensor,  # [T,K]
            workspaces: tuple[torch.Tensor, ...],  # six workspace shapes as above
        ) -> torch.Tensor:  # [T,D]
            return flashinfer_cutedsl_moe(value, routes, weights, packed1[0], packed2[0], *workspaces, handle)  # [T,D]

        with torch.inference_mode():
            compiled = torch.compile(adapted, fullgraph=True, dynamic=False)
            expected = reference()  # [T,D]
            actual = compiled(x, ids, scores, scratch)  # [T,D]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            saved = actual.clone()  # [T,D]
            # Clone every mutable tensor to catch stale pointers retained by the external launcher.
            other_scratch = tuple(tensor.clone() for tensor in scratch)  # same six workspace shapes
            for _ in range(3):
                x.normal_()  # [T,D]
                ids.copy_(torch.rand(tokens, experts, device="cuda").topk(topk).indices)  # [T,K]
                scores.copy_(torch.softmax(torch.randn(tokens, topk, device="cuda"), dim=-1))  # [T,K]
                expected = reference()  # [T,D]
                changed = compiled(x, ids, scores, other_scratch)  # [T,D]
                torch.testing.assert_close(changed, expected, rtol=0, atol=0)
                torch.testing.assert_close(actual, saved, rtol=0, atol=0)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                replayed = compiled(x, ids, scores, other_scratch)  # [T,D]
            for _ in range(3):
                x.normal_()  # [T,D]
                ids.copy_(torch.rand(tokens, experts, device="cuda").topk(topk).indices)  # [T,K]
                scores.copy_(torch.softmax(torch.randn(tokens, topk, device="cuda"), dim=-1))  # [T,K]
                expected = reference()  # [T,D]
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(replayed, expected, rtol=0, atol=0)
    finally:
        torch.cuda.synchronize()
        if handle is not None:
            release_flashinfer_cutedsl_moe(handle)
        buffer.destroy()

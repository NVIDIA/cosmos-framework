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

import gc
import re
import weakref
from functools import partial

import pytest
import torch
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

from cosmos_framework.configs.base.defaults.activation_checkpointing import ATTENTION_FORWARD_OPS_REGEX
from cosmos_framework.model.attention.flex.cudnn import (
    FlexCudnnPlan,
    _register_plan,
    _runtime,
    create_flex_cudnn_plan,
    flex_cudnn_attention,
    flex_cudnn_attention_with_sinks,
    flex_cudnn_unavailable_reason,
)


@pytest.mark.L0
@pytest.mark.CPU
def test_default_save_ops_regex_selects_the_flex_cudnn_forward() -> None:
    """Selective activation checkpointing saves the native forward, with or without sinks, by default."""
    op = torch.ops.cosmos3_flex_cudnn.flex_cudnn_fwd.default
    name = getattr(op, "__name__", str(op))  # the name the checkpoint policies match
    assert any(re.search(pattern, name) for pattern in ATTENTION_FORWARD_OPS_REGEX), name


@pytest.mark.L0
@pytest.mark.CPU
def test_plan_lifetime_follows_saved_storage_aliases() -> None:
    """Saved tensor aliases keep native plans alive without retaining completed batches."""
    native_plan = object()
    plan = _register_plan(native_plan, q_seq_len=1, kv_seq_len=1)
    saved = plan.handle.detach()  # [1] CPU int64; mirrors save_for_backward's storage ownership
    runtime_ref = weakref.ref(_runtime(saved))
    del plan
    gc.collect()
    assert _runtime(saved).native_plan is native_plan
    del saved
    gc.collect()
    assert runtime_ref() is None


def _checkpointed_attention(
    q: torch.Tensor,  # [1,Q,Hq,D]
    k: torch.Tensor,  # [1,K,Hkv,D]
    v: torch.Tensor,  # [1,K,Hkv,D]
    plan: FlexCudnnPlan,
) -> torch.Tensor:  # [1,Q,Hq,D]
    return checkpoint(flex_cudnn_attention, q, k, v, plan, use_reentrant=False)  # [1,Q,Hq,D]


def _selective_checkpointed_attention(
    q: torch.Tensor,  # [1,Q,Hq,D]
    k: torch.Tensor,  # [1,K,Hkv,D]
    v: torch.Tensor,  # [1,K,Hkv,D]
    plan: FlexCudnnPlan,
) -> torch.Tensor:  # [1,Q,Hq,D]
    context_fn = partial(create_selective_checkpoint_contexts, [torch.ops.cosmos3_flex_cudnn.flex_cudnn_fwd.default])
    return checkpoint(flex_cudnn_attention, q, k, v, plan, use_reentrant=False, context_fn=context_fn)  # [1,Q,Hq,D]


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.parametrize(
    "mode", ["eager", "compiled_checkpoint", "compiled_selective_checkpoint", "compiled_reduce_overhead"]
)
def test_native_attention_matches_dense_reference_and_releases_plan(mode: str) -> None:
    """Rectangular GQA and changing disjoint intervals work through compiled checkpoint backward."""
    device = torch.device("cuda")
    unavailable = flex_cudnn_unavailable_reason(device)
    if unavailable is not None:
        pytest.skip(unavailable)
    if mode == "compiled_checkpoint":
        attention = torch.compile(_checkpointed_attention, fullgraph=True)
    elif mode == "compiled_selective_checkpoint":
        attention = torch.compile(_selective_checkpointed_attention, fullgraph=True)
    elif mode == "compiled_reduce_overhead":
        attention = torch.compile(_checkpointed_attention, fullgraph=True, mode="reduce-overhead")
    else:
        attention = flex_cudnn_attention
    torch.manual_seed(23)
    q_len, kv_len, q_heads, kv_heads, head_dim = 96, 160, 4, 2, 64
    for mask_shift in (0, 8):
        q = torch.randn(
            (1, q_len, q_heads, head_dim), device=device, dtype=torch.bfloat16, requires_grad=True
        )  # [1,Q,Hq,D]
        k = torch.randn(
            (1, kv_len, kv_heads, head_dim), device=device, dtype=torch.bfloat16, requires_grad=True
        )  # [1,K,Hkv,D]
        v = torch.randn_like(k, requires_grad=True)  # [1,K,Hkv,D]
        rows = torch.tensor([17, 33 + mask_shift, 81, 111, 145], device=device, dtype=torch.int32)  # [5]
        endpoints = rows[None, :, None].expand(1, 5, q_len).contiguous()  # [1,5,Q]
        plan = create_flex_cudnn_plan(
            endpoints,
            kv_seq_len=kv_len,
            num_q_heads=q_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            dtype=q.dtype,
        )
        runtime_ref = weakref.ref(_runtime(plan.handle))
        out = attention(q, k, v, plan)  # [1,Q,Hq,D]
        del plan
        gc.collect()
        assert runtime_ref() is not None
        grad_out = torch.randn_like(out)  # [1,Q,Hq,D]
        grads = torch.autograd.grad(out, (q, k, v), grad_out)  # [1,Q,Hq,D], [1,K,Hkv,D], [1,K,Hkv,D]

        q_ref = q.detach().float().requires_grad_(True)  # [1,Q,Hq,D]
        k_ref = k.detach().float().requires_grad_(True)  # [1,K,Hkv,D]
        v_ref = v.detach().float().requires_grad_(True)  # [1,K,Hkv,D]
        key_index = torch.arange(kv_len, device=device)  # [K]
        visible = (key_index < 17) | ((key_index >= 33 + mask_shift) & (key_index < 81))  # [K]
        visible |= (key_index >= 111) & (key_index < 145)  # [K]
        ref = torch.nn.functional.scaled_dot_product_attention(
            q_ref.transpose(1, 2),
            k_ref.transpose(1, 2),
            v_ref.transpose(1, 2),
            attn_mask=visible[None, None, None, :],
            enable_gqa=True,
        ).transpose(1, 2)  # [1,Q,Hq,D]
        ref_grads = torch.autograd.grad(
            ref, (q_ref, k_ref, v_ref), grad_out.float()
        )  # [1,Q,Hq,D], [1,K,Hkv,D], [1,K,Hkv,D]
        torch.testing.assert_close(out.float(), ref, atol=0.006, rtol=0.02)
        for grad, reference in zip(grads, ref_grads, strict=True):
            torch.testing.assert_close(grad.float(), reference, atol=0.008, rtol=0.04)
        del out
        gc.collect()
        assert runtime_ref() is None


def _checkpointed_sink_attention(
    q: torch.Tensor,  # [1,Q,Hq,D]
    k: torch.Tensor,  # [1,K,Hkv,D]
    v: torch.Tensor,  # [1,K,Hkv,D]
    plan: FlexCudnnPlan,
    sinks: torch.Tensor,  # [Hq]
) -> torch.Tensor:  # [1,Q,Hq,D]
    return checkpoint(flex_cudnn_attention_with_sinks, q, k, v, plan, sinks, use_reentrant=False)  # [1,Q,Hq,D]


def _selective_checkpointed_sink_attention(
    q: torch.Tensor,  # [1,Q,Hq,D]
    k: torch.Tensor,  # [1,K,Hkv,D]
    v: torch.Tensor,  # [1,K,Hkv,D]
    plan: FlexCudnnPlan,
    sinks: torch.Tensor,  # [Hq]
) -> torch.Tensor:  # [1,Q,Hq,D]
    context_fn = partial(create_selective_checkpoint_contexts, [torch.ops.cosmos3_flex_cudnn.flex_cudnn_fwd.default])
    return checkpoint(
        flex_cudnn_attention_with_sinks, q, k, v, plan, sinks, use_reentrant=False, context_fn=context_fn
    )  # [1,Q,Hq,D]


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.parametrize("mode", ["eager", "compiled_checkpoint", "compiled_selective_checkpoint"])
def test_sink_attention_matches_dense_reference_and_releases_plan(mode: str) -> None:
    """The sink renormalization and its gradients, outside the native op, through compiled checkpoint backward."""
    device = torch.device("cuda")
    unavailable = flex_cudnn_unavailable_reason(device)
    if unavailable is not None:
        pytest.skip(unavailable)
    torch._dynamo.reset()
    if mode == "compiled_checkpoint":
        attention = torch.compile(_checkpointed_sink_attention, fullgraph=True)
    elif mode == "compiled_selective_checkpoint":
        attention = torch.compile(_selective_checkpointed_sink_attention, fullgraph=True)
    else:
        attention = flex_cudnn_attention_with_sinks
    torch.manual_seed(29)
    q_len, kv_len, q_heads, kv_heads, head_dim = 96, 160, 4, 2, 64
    for mask_shift in (0, 8):
        q = torch.randn(
            (1, q_len, q_heads, head_dim), device=device, dtype=torch.bfloat16, requires_grad=True
        )  # [1,Q,Hq,D]
        k = torch.randn(
            (1, kv_len, kv_heads, head_dim), device=device, dtype=torch.bfloat16, requires_grad=True
        )  # [1,K,Hkv,D]
        v = torch.randn_like(k, requires_grad=True)  # [1,K,Hkv,D]
        sinks = (torch.randn(q_heads, device=device) * 2).requires_grad_(True)  # [Hq]
        rows = torch.tensor([17, 33 + mask_shift, 81, 111, 145], device=device, dtype=torch.int32)  # [5]
        endpoints = rows[None, :, None].expand(1, 5, q_len).contiguous()  # [1,5,Q]
        plan = create_flex_cudnn_plan(
            endpoints,
            kv_seq_len=kv_len,
            num_q_heads=q_heads,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            dtype=q.dtype,
        )
        runtime_ref = weakref.ref(_runtime(plan.handle))
        out = attention(q, k, v, plan, sinks)  # [1,Q,Hq,D]
        del plan
        gc.collect()
        assert runtime_ref() is not None
        grad_out = torch.randn_like(out)  # [1,Q,Hq,D]
        grads = torch.autograd.grad(out, (q, k, v, sinks), grad_out)  # [1,Q,Hq,D], [1,K,Hkv,D], [1,K,Hkv,D], [Hq]

        q_ref = q.detach().float().requires_grad_(True)  # [1,Q,Hq,D]
        k_ref = k.detach().float().requires_grad_(True)  # [1,K,Hkv,D]
        v_ref = v.detach().float().requires_grad_(True)  # [1,K,Hkv,D]
        sinks_ref = sinks.detach().clone().requires_grad_(True)  # [Hq]
        key_index = torch.arange(kv_len, device=device)  # [K]
        visible = (key_index < 17) | ((key_index >= 33 + mask_shift) & (key_index < 81))  # [K]
        visible |= (key_index >= 111) & (key_index < 145)  # [K]
        groups = q_heads // kv_heads
        logits = (
            torch.einsum("qhd,khd->hqk", q_ref[0], k_ref[0].repeat_interleave(groups, dim=1)) * head_dim**-0.5
        )  # [Hq,Q,K]
        logits = logits.masked_fill(~visible, float("-inf"))  # [Hq,Q,K]
        sink_column = sinks_ref.view(q_heads, 1, 1).expand(q_heads, q_len, 1)  # [Hq,Q,1]
        probabilities = torch.softmax(torch.cat([logits, sink_column], dim=-1), dim=-1)[..., :kv_len]  # [Hq,Q,K]
        ref = torch.einsum("hqk,khd->qhd", probabilities, v_ref[0].repeat_interleave(groups, dim=1))[None]
        ref_grads = torch.autograd.grad(
            ref, (q_ref, k_ref, v_ref, sinks_ref), grad_out.float()
        )  # [1,Q,Hq,D], [1,K,Hkv,D], [1,K,Hkv,D], [Hq]
        torch.testing.assert_close(out.float(), ref, atol=0.006, rtol=0.02)
        for grad, reference in zip(grads, ref_grads, strict=True):
            torch.testing.assert_close(grad.float(), reference, atol=0.008, rtol=0.04)
        del out
        gc.collect()
        assert runtime_ref() is None


@pytest.mark.L1
@pytest.mark.GPU
def test_cuda_graph_replays_forward_and_backward_with_changed_inputs() -> None:
    """A captured plan stays fixed while new Q/K/V values produce new outputs and gradients."""
    device = torch.device("cuda")
    unavailable = flex_cudnn_unavailable_reason(device)
    if unavailable is not None:
        pytest.skip(unavailable)
    q = torch.randn((1, 96, 2, 64), device=device, dtype=torch.bfloat16, requires_grad=True)  # [1,Q,Hq,D]
    k = torch.randn((1, 128, 1, 64), device=device, dtype=torch.bfloat16, requires_grad=True)  # [1,K,Hkv,D]
    v = torch.randn_like(k, requires_grad=True)  # [1,K,Hkv,D]
    grad_out = torch.randn_like(q)  # [1,Q,Hq,D]
    rows = torch.tensor([32, 64, 96], device=device, dtype=torch.int32)  # [3]
    endpoints = rows[None, :, None].expand(1, 3, q.shape[1]).contiguous()  # [1,3,Q]
    plan = create_flex_cudnn_plan(
        endpoints, kv_seq_len=k.shape[1], num_q_heads=2, num_kv_heads=1, head_dim=64, dtype=q.dtype
    )

    # Compile kernels and initialize autograd outside capture, on its warmup stream.
    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        warmup_out = flex_cudnn_attention(q, k, v, plan)  # [1,Q,Hq,D]
        torch.autograd.grad(warmup_out, (q, k, v), grad_out)  # [1,Q,Hq,D], [1,K,Hkv,D], [1,K,Hkv,D]
        del warmup_out
    torch.cuda.current_stream().wait_stream(warmup_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = flex_cudnn_attention(q, k, v, plan)  # [1,Q,Hq,D]
        grads = torch.autograd.grad(out, (q, k, v), grad_out)  # [1,Q,Hq,D], [1,K,Hkv,D], [1,K,Hkv,D]

    # Keep plan alive through every replay: captured kernels access its native metadata directly.
    for _ in range(2):
        with torch.no_grad():
            q.copy_(torch.randn_like(q))  # [1,Q,Hq,D]
            k.copy_(torch.randn_like(k))  # [1,K,Hkv,D]
            v.copy_(torch.randn_like(v))  # [1,K,Hkv,D]
        graph.replay()
        q_eager = q.detach().requires_grad_(True)  # [1,Q,Hq,D]
        k_eager = k.detach().requires_grad_(True)  # [1,K,Hkv,D]
        v_eager = v.detach().requires_grad_(True)  # [1,K,Hkv,D]
        eager_out = flex_cudnn_attention(q_eager, k_eager, v_eager, plan)  # [1,Q,Hq,D]
        eager_grads = torch.autograd.grad(
            eager_out, (q_eager, k_eager, v_eager), grad_out
        )  # [1,Q,Hq,D], [1,K,Hkv,D], [1,K,Hkv,D]
        torch.testing.assert_close(out, eager_out, atol=0.002, rtol=0.01)
        for grad, reference in zip(grads, eager_grads, strict=True):
            torch.testing.assert_close(grad, reference, atol=0.002, rtol=0.01)

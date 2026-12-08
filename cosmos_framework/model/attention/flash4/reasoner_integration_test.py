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

"""Focused Qwen3-VL regressions for packed decoder and vision FA4 training."""

from __future__ import annotations

import copy
import os
from collections.abc import Callable, Iterator
from datetime import timedelta
from types import ModuleType
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe import Qwen3VLMoeVisionConfig
from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeVisionModel

from cosmos_framework.model.attention import hf_attention_cosmos as adapter
from cosmos_framework.model.attention.flash4 import FLASH4_SUPPORTED, FLASH4_VERSION
from cosmos_framework.model.attention.flash4.meta import backward_head_dims_supported
from cosmos_framework.model.attention.support import get_arch_tag
from cosmos_framework.runtime.manifests.reasoner_patches import (
    patch_qwen3_vl_vision_varlen_attention,
)


@pytest.fixture
def attention_owner() -> ModuleType:
    return adapter


@pytest.fixture
def attention_impl() -> Callable[..., Any]:
    return adapter.hf_attention_cosmos


@pytest.fixture
def vision_patcher() -> Callable[..., int]:
    return patch_qwen3_vl_vision_varlen_attention


@pytest.fixture
def backend_owner() -> Iterator[ModuleType]:
    from cosmos_framework.model.attention import backends

    try:
        yield backends
    finally:
        backends.choose_backend.cache_clear()
        torch._dynamo.reset()


@pytest.fixture(scope="module")
def cp_mesh() -> Iterator[DeviceMesh]:
    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        pytest.skip("Requires torchrun with four GPUs")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    mesh = init_device_mesh("cuda", (4,))
    try:
        yield mesh
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _vision_tower() -> Qwen3VLMoeVisionModel:
    config = Qwen3VLMoeVisionConfig(
        depth=1,
        hidden_size=144,
        intermediate_size=288,
        num_heads=2,
        patch_size=2,
        temporal_patch_size=1,
        spatial_merge_size=2,
        out_hidden_size=32,
        deepstack_visual_indexes=[],
    )
    config._attn_implementation = "eager"
    return Qwen3VLMoeVisionModel(config)


def _decoder_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, boundaries: list[int], scale: float
) -> torch.Tensor:
    ratio = q.shape[1] // k.shape[1]
    return (
        torch.cat(
            [
                F.scaled_dot_product_attention(
                    q[:, :, start:end].double(),
                    k[:, :, start:end].double().repeat_interleave(ratio, 1),
                    v[:, :, start:end].double().repeat_interleave(ratio, 1),
                    is_causal=True,
                    scale=scale,
                )
                for start, end in zip(boundaries[:-1], boundaries[1:])
            ],
            dim=2,
        )
        .transpose(1, 2)
        .to(q.dtype)
    )


def _require_flash4(backend_owner: ModuleType, head_dim: int, heads_q: int, heads_kv: int, *, is_causal: bool) -> None:
    if is_causal and get_arch_tag() not in (100, 103):
        pytest.skip("Packed decoder FA4 routing is qualified only on data-center Blackwell")
    if not FLASH4_SUPPORTED or not backward_head_dims_supported(head_dim, head_dim, get_arch_tag(), FLASH4_VERSION):
        pytest.skip("Installed FA4 does not support this training head width")
    shape_q = torch.Size((1, 20, heads_q, head_dim))
    shape_kv = torch.Size((1, 20, heads_kv, head_dim))
    backend_owner.choose_backend.cache_clear()
    assert (
        backend_owner.choose_backend(
            query_shape=shape_q,
            key_shape=shape_kv,
            value_shape=shape_kv,
            dtype=torch.bfloat16,
            device=torch.device("cuda"),
            requires_grad=True,
            is_causal=is_causal,
            causal_type=backend_owner.CausalType.DontCare if is_causal else None,
            is_varlen=True,
            raise_error=True,
        )
        == "flash4"
    )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("blackwell_dc", [False, True])
def test_packed_decoder_causal_alignment_matches_gpu_qualification(
    monkeypatch: pytest.MonkeyPatch, attention_owner: ModuleType, attention_impl: Callable[..., Any], blackwell_dc: bool
) -> None:
    calls: list[dict[str, Any]] = []

    def record(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        calls.append(kwargs)
        return q

    monkeypatch.setattr(attention_owner, "imag_attention", record)
    monkeypatch.setattr(attention_owner, "is_blackwell_dc", lambda device: blackwell_dc)
    module = torch.nn.Module()
    module.is_causal = True
    q = torch.zeros(1, 16, 3, 128, dtype=torch.bfloat16)
    kv = torch.zeros(1, 1, 3, 128, dtype=torch.bfloat16)
    cu = torch.tensor([0, 2, 3], dtype=torch.int32)  # Includes a length-one segment.
    attention_impl(module, q, kv, kv, None, cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=2, max_length_k=2)
    expected = attention_owner.CausalType.DontCare if blackwell_dc else attention_owner.CausalType.TopLeft
    assert calls[-1]["causal_type"] is expected
    assert calls[-1]["cumulative_seqlen_Q"] is calls[-1]["cumulative_seqlen_KV"] is cu
    assert "backend" not in calls[-1]

    attention_impl(module, q[:, :, :1], kv, kv, None)
    assert calls[-1]["causal_type"] is attention_owner.CausalType.TopLeft
    with pytest.raises(NotImplementedError, match="q_len == k_len == v_len"):
        attention_impl(
            module,
            q[:, :, :1],
            kv,
            kv,
            None,
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=2,
            max_length_k=2,
        )
    assert len(calls) == 2


@pytest.mark.L0
@pytest.mark.CPU
def test_vision_adapter_keeps_native_72_width_and_one_packed_call(
    monkeypatch: pytest.MonkeyPatch, attention_owner: ModuleType, vision_patcher: Callable[..., int]
) -> None:
    calls: list[tuple[torch.Size, list[int]]] = []

    def record(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        cu = kwargs["cumulative_seqlen_Q"]
        assert cu is kwargs["cumulative_seqlen_KV"]
        calls.append((q.shape, cu.tolist()))
        return v

    monkeypatch.setattr(attention_owner, "imag_attention", record)
    tower = _vision_tower()
    assert vision_patcher(tower) == 1
    pixels = torch.randn(20, 12, requires_grad=True)
    output, _ = tower(pixels, torch.tensor([[1, 2, 2], [2, 2, 4]]))
    output.square().sum().backward()
    assert calls == [(torch.Size((1, 20, 2, 72)), [0, 4, 12, 20])]
    assert pixels.grad is not None and torch.isfinite(pixels.grad).all()


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA and installed FA4 kernels")
def test_compiled_packed_decoder_gqa_forward_backward(
    monkeypatch: pytest.MonkeyPatch, attention_impl: Callable[..., Any], backend_owner: ModuleType
) -> None:
    monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "flash4")
    _require_flash4(backend_owner, 128, 16, 1, is_causal=True)
    torch.manual_seed(41)
    inputs = [torch.randn(1, h, 17, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for h in (16, 1, 1)]
    refs = [tensor.detach().clone().requires_grad_() for tensor in inputs]
    cu = torch.tensor([0, 7, 8, 17], device="cuda", dtype=torch.int32)
    module = torch.nn.Module()
    module.is_causal = True

    def forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return checkpoint(
            lambda q, k, v: attention_impl(
                module,
                q,
                k,
                v,
                None,
                scaling=128**-0.5,
                cu_seq_lens_q=cu,
                cu_seq_lens_k=cu,
                max_length_q=9,
                max_length_k=9,
            )[0],
            q,
            k,
            v,
            use_reentrant=False,
        )

    actual = torch.compile(forward, fullgraph=True, dynamic=True)(*inputs)
    expected = _decoder_reference(*refs, [0, 7, 8, 17], 128**-0.5)
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    for tensor, reference in zip(inputs, refs):
        torch.testing.assert_close(tensor.grad, reference.grad, rtol=0.04, atol=0.04)


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA and installed FA4 kernels")
def test_cp4_compiled_packed_decoder_matches_global_attention(
    cp_mesh: DeviceMesh, attention_impl: Callable[..., Any], backend_owner: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "flash4")
    _require_flash4(backend_owner, 128, 16, 1, is_causal=True)
    rank = dist.get_rank()
    torch.manual_seed(67)
    full = [torch.randn(1, h, 16, 128, device="cuda", dtype=torch.bfloat16) for h in (64, 4, 4)]
    refs = [tensor.detach().clone().requires_grad_() for tensor in full]
    inputs = [tensor[:, :, rank * 4 : (rank + 1) * 4].clone().requires_grad_() for tensor in full]
    cu = torch.tensor([0, 9, 10, 16], device="cuda", dtype=torch.int32)
    module = torch.nn.Module()
    module.is_causal = True
    module._cosmos_cp_mesh = cp_mesh
    module._cosmos_cp_group = cp_mesh.get_group()

    def forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return checkpoint(
            lambda q, k, v: attention_impl(
                module,
                q,
                k,
                v,
                None,
                scaling=128**-0.5,
                cu_seq_lens_q=cu,
                cu_seq_lens_k=cu,
                max_length_q=9,
                max_length_k=9,
            )[0],
            q,
            k,
            v,
            use_reentrant=False,
        )

    actual = torch.compile(forward, fullgraph=True, dynamic=True)(*inputs)
    expected = _decoder_reference(*refs, [0, 9, 10, 16], 128**-0.5)
    torch.testing.assert_close(actual, expected[:, rank * 4 : (rank + 1) * 4], rtol=0.02, atol=0.02)
    actual.sum().backward()
    expected.sum().backward()
    for tensor, reference in zip(inputs, refs):
        torch.testing.assert_close(tensor.grad, reference.grad[:, :, rank * 4 : (rank + 1) * 4], rtol=0.05, atol=0.05)


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA and installed FA4 kernels")
def test_compiled_vision_tower_native_72_forward_backward(
    monkeypatch: pytest.MonkeyPatch, vision_patcher: Callable[..., int], backend_owner: ModuleType
) -> None:
    monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "flash4")
    _require_flash4(backend_owner, 72, 2, 2, is_causal=False)
    torch.manual_seed(19)
    tower = _vision_tower().to(device="cuda", dtype=torch.bfloat16)
    reference_tower = copy.deepcopy(tower)
    vision_patcher(tower)
    tower.blocks[0] = torch.compile(tower.blocks[0], fullgraph=True)
    pixels = torch.randn(20, 12, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    reference_pixels = pixels.detach().clone().requires_grad_()
    grid = torch.tensor([[1, 2, 2], [2, 2, 4]], device="cuda")
    actual, _ = tower(pixels, grid)
    expected, _ = reference_tower(reference_pixels, grid)
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)
    torch.testing.assert_close(pixels.grad, reference_pixels.grad, rtol=0.05, atol=0.05)
    qkv_grad = tower.blocks[0]._orig_mod.attn.qkv.weight.grad
    reference_qkv_grad = reference_tower.blocks[0].attn.qkv.weight.grad
    torch.testing.assert_close(qkv_grad, reference_qkv_grad, rtol=0.08, atol=0.05)

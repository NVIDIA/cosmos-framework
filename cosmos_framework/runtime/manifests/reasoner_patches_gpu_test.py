# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""After the vision attention warm-up, no packed vision call makes FA4 compile another kernel."""

from collections.abc import Iterator

import pytest
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

from cosmos_framework.model.attention.backends import choose_backend
from cosmos_framework.model.attention.flash4.checks import flash4_attention_check
from cosmos_framework.model.attention.hf_attention_cosmos import hf_attention_cosmos
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.runtime.manifests.reasoner_patches import (
    _VISION_ATTENTION_WARMUP_SHAPES,
    patch_qwen3_vl_vision_varlen_attention,
    warm_up_qwen3_vl_vision_attention,
)

pytestmark = [
    pytest.mark.L1,
    pytest.mark.GPU,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"),
]


@pytest.fixture
def flash4_only(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Select FA4 as training does (COSMOS_ATTN_BACKENDS=flash4) without leaking the cached choice to other tests."""
    monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "flash4")
    choose_backend.cache_clear()
    yield
    choose_backend.cache_clear()


def test_warm_up_compiles_every_fa4_variant_of_the_vision_attention(flash4_only: None) -> None:
    fa4 = pytest.importorskip("flash_attn.cute.interface")
    # The vision attention shape on this device, as backend selection checks it: skip GPUs or FA4 builds that
    # cannot run it rather than fail on the runner.
    shape = torch.Size([1, 256, 16, 72])
    if not flash4_attention_check(
        query_shape=shape,
        key_shape=shape,
        value_shape=shape,
        dtype=torch.bfloat16,
        device=torch.device("cuda", torch.cuda.current_device()),
        requires_grad=True,
        is_causal=False,
        causal_type=CausalType.TopLeft,
        is_varlen=True,
    ):
        pytest.skip("FA4 does not support the vision attention shape on this GPU")
    caches = [
        fa4._flash_attn_fwd.compile_cache,
        fa4._flash_attn_bwd.compile_cache,
        fa4._bwd_preprocess.compile_cache,
        fa4._bwd_postprocess_convert.compile_cache,
        # Helpers of the batch-lookup aid FA4 adds above BIN_BATCH_SEARCH_THRESH (256) frames.
        fa4._compute_tile_cumsum.compile_cache,
        fa4._compute_blocks_to_batch.compile_cache,
    ]
    # The warm-up reads only module geometry, so the tower stays on the meta device.
    with torch.device("meta"):
        tower = Qwen3VLVisionModel(
            Qwen3VLVisionConfig(
                depth=1, hidden_size=1152, num_heads=16, out_hidden_size=1152, deepstack_visual_indexes=[]
            )
        )
    patch_qwen3_vl_vision_varlen_attention(torch.nn.ModuleList([tower]))
    attention = tower.blocks[0].attn
    device = torch.device("cuda", torch.cuda.current_device())
    rng_state = torch.cuda.get_rng_state(device)
    assert warm_up_qwen3_vl_vision_attention(torch.nn.ModuleList([tower]), device) == len(
        _VISION_ATTENTION_WARMUP_SHAPES
    )
    assert torch.equal(torch.cuda.get_rng_state(device), rng_state), "the warm-up consumed the default CUDA RNG"
    compiled = [set(cache.cache) for cache in caches]

    # Frame lengths on both sides of each kernel boundary, single and packed, as text-only, image and video packs
    # produce them, forward and backward; and the same longest frames in packs of 256 and over 256 frames (FA4's
    # BIN_BATCH_SEARCH_THRESH), as a long video in one rank's span produces them.
    many = [[64] * 256, [64] * 257, [4] * 299 + [128], [4] * 299 + [129], [256] + [16] * 300] + [
        [4] * 299 + [257],
        [1024] + [64] * 400,
        [4096] + [4] * 299,
    ]
    for lengths in ([256], [100], [128], [129], [200, 150], [257], [1024, 576], [4096], [64] * 20, [1], *many):
        total = sum(lengths)
        query, key, value = (
            torch.randn(1, 16, total, 72, device=device, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)
        )  # [1,H,N,D] each
        cu_seqlens = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device=device, dtype=torch.int32)
        output, _ = hf_attention_cosmos(
            attention,
            query,
            key,
            value,
            attention_mask=None,
            scaling=attention.scaling,
            dropout=0.0,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=max(lengths),
            max_length_k=max(lengths),
            is_causal=False,
        )  # [1,N,H,D]
        output.float().sum().backward()
        assert [set(cache.cache) for cache in caches] == compiled, f"frames {lengths} compiled a new FA4 kernel"

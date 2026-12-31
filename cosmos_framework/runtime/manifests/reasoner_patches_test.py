# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The vision attention warm-up runs a backward only where training will, and leaves the default RNG alone."""

import pytest
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

from cosmos_framework.model.attention import hf_attention_cosmos
from cosmos_framework.runtime.manifests.reasoner_patches import (
    _VISION_ATTENTION_WARMUP_SHAPES,
    patch_qwen3_vl_vision_attention,
    patch_qwen3_vl_vision_varlen_attention,
    warm_up_qwen3_vl_vision_attention,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _tower(*, patched: bool = True) -> Qwen3VLVisionModel:
    config = Qwen3VLVisionConfig(
        depth=2, hidden_size=32, intermediate_size=64, num_heads=2, patch_size=4, deepstack_visual_indexes=[0]
    )
    with torch.device("meta"):
        tower = Qwen3VLVisionModel(config)
    if patched:
        patch_qwen3_vl_vision_varlen_attention(torch.nn.ModuleList([tower]))
    return tower


def _record_calls(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Replace the attention adapter with one that records whether each call's query requires grad."""
    calls: list[bool] = []

    def attend(module, query, key, value, **kwargs):  # query/key/value: [1,H,N,D]
        calls.append(query.requires_grad)
        return (query + key + value).transpose(1, 2), None  # [1,N,H,D]

    monkeypatch.setattr(hf_attention_cosmos, "hf_attention_cosmos", attend)
    return calls


def test_a_trainable_tower_warms_up_forward_and_backward(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _record_calls(monkeypatch)
    rng_state = torch.get_rng_state()
    assert warm_up_qwen3_vl_vision_attention(torch.nn.ModuleList([_tower()]), torch.device("cpu")) == len(
        _VISION_ATTENTION_WARMUP_SHAPES
    )
    assert calls == [True] * len(_VISION_ATTENTION_WARMUP_SHAPES)
    assert torch.equal(torch.get_rng_state(), rng_state), "the warm-up consumed the default RNG"


@pytest.mark.parametrize(
    "trainable", ["merger.", "deepstack_merger_list.", "blocks.1.attn.proj.", "blocks.1.mlp.", "blocks.1.norm2.", None]
)
def test_a_tower_trained_only_after_its_blocks_warms_up_forward_only(
    monkeypatch: pytest.MonkeyPatch, trainable: str | None
) -> None:
    """Training only the mergers or what follows the last attention kernel, or nothing, never runs its backward."""
    tower = _tower()
    for name, parameter in tower.named_parameters():
        parameter.requires_grad_(trainable is not None and name.startswith(trainable))
    calls = _record_calls(monkeypatch)
    assert warm_up_qwen3_vl_vision_attention(torch.nn.ModuleList([tower]), torch.device("cpu")) == len(
        _VISION_ATTENTION_WARMUP_SHAPES
    )
    assert calls == [False] * len(_VISION_ATTENTION_WARMUP_SHAPES)


@pytest.mark.parametrize(
    "trainable", ["patch_embed.", "blocks.0.mlp.", "blocks.0.attn.proj.", "blocks.1.attn.qkv.", "blocks.1.norm1."]
)
def test_a_trainable_parameter_upstream_of_an_attention_output_needs_the_backward(
    monkeypatch: pytest.MonkeyPatch, trainable: str
) -> None:
    tower = _tower()
    for name, parameter in tower.named_parameters():
        parameter.requires_grad_(name.startswith(trainable))
    calls = _record_calls(monkeypatch)
    warm_up_qwen3_vl_vision_attention(torch.nn.ModuleList([tower]), torch.device("cpu"))
    assert calls == [True] * len(_VISION_ATTENTION_WARMUP_SHAPES)


def test_the_warm_up_packs_each_kernel_selecting_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each call packs the frame count and longest frame of one entry: at most and over 256 frames, each with a
    longest frame on either side of the 128- and 256-patch kernel boundaries."""
    shapes: list[tuple[int, int]] = []

    def attend(module, query, key, value, *, cu_seq_lens_q, cu_seq_lens_k, max_length_q, max_length_k, **kwargs):
        lengths = cu_seq_lens_q[1:] - cu_seq_lens_q[:-1]  # [F]
        assert torch.equal(cu_seq_lens_q, cu_seq_lens_k) and max_length_q == max_length_k
        assert int(cu_seq_lens_q[-1]) == query.shape[2], "the packed frames must cover the query rows"
        assert int(lengths.max()) == max_length_q
        shapes.append((max_length_q, lengths.shape[0]))
        return (query + key + value).transpose(1, 2), None  # [1,N,H,D]

    monkeypatch.setattr(hf_attention_cosmos, "hf_attention_cosmos", attend)
    warm_up_qwen3_vl_vision_attention(torch.nn.ModuleList([_tower()]), torch.device("cpu"))
    assert shapes == list(_VISION_ATTENTION_WARMUP_SHAPES)
    assert {frames > 256 for _, frames in shapes} == {False, True}
    assert {(longest > 128) + (longest > 256) for longest, _ in shapes} == {0, 1, 2}


def test_an_unpatched_tower_is_not_warmed_up(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _record_calls(monkeypatch)
    assert warm_up_qwen3_vl_vision_attention(torch.nn.ModuleList([_tower(patched=False)]), torch.device("cpu")) == 0
    assert calls == []


def test_a_tower_with_the_batched_sdpa_patch_is_not_warmed_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """The batched SDPA/eager patch also binds forward on the instance but never uses the packed varlen backends."""
    tower = _tower(patched=False)
    patch_qwen3_vl_vision_attention(tower)
    assert any("forward" in vars(module) for module in tower.modules() if module is not tower)
    calls = _record_calls(monkeypatch)
    assert warm_up_qwen3_vl_vision_attention(torch.nn.ModuleList([tower]), torch.device("cpu")) == 0
    assert calls == []

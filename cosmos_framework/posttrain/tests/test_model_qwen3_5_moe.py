# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Offline CPU qualification of the Qwen3.5-MoE (Qwen3.6) HF SFT path: generic loading and ordered vision."""

from __future__ import annotations

import copy
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

transformers = pytest.importorskip("transformers", minversion="5.8.1")
from transformers import AutoModelForImageTextToText, Qwen3_5MoeConfig

from cosmos_framework.posttrain.model import hf as hf_model
from cosmos_framework.posttrain.model.hf import HFModel
from cosmos_framework.posttrain.model.qwen3_5 import patch_qwen3_5_forward

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        yield
    torch.set_num_threads(threads)


@pytest.fixture
def config() -> Qwen3_5MoeConfig:
    return Qwen3_5MoeConfig(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
            layer_types=["linear_attention", "full_attention"],
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [2, 3, 3],
            },
        ),
        vision_config=dict(
            depth=2,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            in_channels=3,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=32,
            num_position_embeddings=16,
        ),
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
    )


def _batch(config: Qwen3_5MoeConfig, with_image: bool) -> dict[str, torch.Tensor]:
    ids, types = [1, 2], [0, 0]
    batch = {}
    if with_image:
        vision = config.vision_config
        width = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
        ids.extend([config.vision_start_token_id, config.image_token_id, config.vision_end_token_id])
        types.extend([0, 1, 0])
        batch["pixel_values"] = torch.randn(vision.spatial_merge_size**2, width)
        batch["image_grid_thw"] = torch.tensor([[1, vision.spatial_merge_size, vision.spatial_merge_size]])
    ids.extend([3, 4, 0])
    types.extend([0, 0, 0])
    batch["input_ids"] = torch.tensor([ids])  # [B,L]
    batch["mm_token_type_ids"] = torch.tensor([types])  # [B,L]
    batch["attention_mask"] = torch.tensor([[1] * (len(ids) - 1) + [0]])  # right padding
    return batch


@pytest.mark.parametrize("with_image", [False, True])
def test_ordered_vision_on_moe_backbone_keeps_router_logits(config: Qwen3_5MoeConfig, with_image: bool) -> None:
    source = AutoModelForImageTextToText.from_config(config, attn_implementation="eager", dtype=torch.float32).train()
    adapted = copy.deepcopy(source)
    patch_qwen3_5_forward(adapted.model)
    batch = _batch(config, with_image)
    # Router logits are what the MoE auxiliary loss reads; the patched forward must hand them through.
    expected = source(**batch, use_cache=False, output_router_logits=True)
    actual = adapted(**batch, use_cache=False, output_router_logits=True)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
    assert len(actual.router_logits) == len(expected.router_logits) == config.text_config.num_hidden_layers
    for got, want in zip(actual.router_logits, expected.router_logits, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    torch.testing.assert_close(actual.aux_loss, expected.aux_loss, rtol=0, atol=0)
    (actual.logits.square().mean() + actual.aux_loss).backward()
    (expected.logits.square().mean() + expected.aux_loss).backward()
    for (name, param), (_, expected_param) in zip(adapted.named_parameters(), source.named_parameters(), strict=True):
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        if expected_param.grad is None:
            # Text-only upstream skips the vision tower; the adapter runs it on a dummy with zero gradient.
            assert name.startswith("model.visual.") and not with_image, name
            assert torch.count_nonzero(param.grad) == 0, name
        else:
            torch.testing.assert_close(param.grad, expected_param.grad, rtol=1e-6, atol=1e-6, msg=name)


def test_hf_loads_moe_vlm_with_generic_loader(config: Qwen3_5MoeConfig, tmp_path: Path) -> None:
    source = AutoModelForImageTextToText.from_config(config, attn_implementation="eager", dtype=torch.bfloat16)
    # Write the released Qwen3.6 layout (fused experts in the module layout); save_pretrained would
    # revert them to per-expert tensors, which the generic loader rejects as missing parameters.
    source.config.save_pretrained(tmp_path)
    checkpoint = tmp_path / "model.safetensors"
    save_file({name: tensor.contiguous() for name, tensor in source.state_dict().items()}, checkpoint)
    weights = load_file(checkpoint)
    experts = config.text_config.num_experts
    assert weights["model.language_model.layers.0.mlp.experts.gate_up_proj"].shape == (experts, 16, 32)
    assert weights["model.language_model.layers.0.mlp.experts.down_proj"].shape == (experts, 32, 8)
    extras = {f"mtp.layers.0.extra_{i}": torch.randn(1) for i in range(19)}
    assert all(any(re.search(p, key) for p in source._keys_to_ignore_on_load_unexpected) for key in extras)
    weights.update(extras)
    save_file(weights, checkpoint)

    model = HFModel(str(tmp_path), dtype=torch.float32, attn_implementation="eager")
    assert {block.__name__ for block in model.shard_plan.block_types} == {
        "Qwen3_5MoeDecoderLayer",
        "Qwen3_5MoeVisionBlock",
    }
    model.setup(None)
    assert not any(name.startswith("mtp.") for name, _ in model.net.named_parameters())
    assert set(model.net.state_dict()) == set(source.state_dict())
    for name, expected in source.state_dict().items():
        torch.testing.assert_close(model.net.state_dict()[name], expected.float(), rtol=0, atol=0, msg=name)
    batch = _batch(config, with_image=True)
    model(**batch).square().mean().backward()
    assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in model.net.parameters())


def test_moe_vlm_outside_the_generic_loader_list_is_refused(
    config: Qwen3_5MoeConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16).save_pretrained(tmp_path)
    monkeypatch.setattr(hf_model, "_GENERIC_LOADER_MOE_VLMS", frozenset())
    with pytest.raises(NotImplementedError, match="MoE VLM 'qwen3_5_moe' is not supported"):
        HFModel(str(tmp_path), dtype=torch.float32, attn_implementation="eager")


def test_tiled_policy_keeps_cpu_moe_routing_and_gradients(
    config: Qwen3_5MoeConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import patch

    from cosmos_framework.posttrain.algorithm.primitives.policy_forward import (
        completion_projection_request,
        completion_token_logprobs,
        project_policy,
    )
    from cosmos_framework.posttrain.model import policy_projection

    source = AutoModelForImageTextToText.from_config(config, attn_implementation="eager", dtype=torch.float32)
    source.config.save_pretrained(tmp_path)
    save_file(
        {name: tensor.contiguous() for name, tensor in source.state_dict().items()}, tmp_path / "model.safetensors"
    )
    model = HFModel(str(tmp_path), dtype=torch.float32, attn_implementation="eager")
    model.setup(None)
    batch = model.prepare_policy_batch(_batch(config, with_image=True))
    ids = batch["input_ids"]
    selection = batch["attention_mask"][:, 1:].bool()
    router = model.net.model.language_model.layers[0].mlp.gate
    routes: list[tuple[torch.Tensor, ...]] = []

    def record_router(_module: torch.nn.Module, _args: tuple, output: tuple[torch.Tensor, ...]) -> None:
        routes.append(tuple(tensor.detach().clone() for tensor in output))

    snapshots = []
    with router.register_forward_hook(record_router):
        for backend in ("dense", "tiled"):
            model.net.zero_grad(set_to_none=True)
            monkeypatch.setenv("POSTTRAIN_POLICY_PROJECTION", backend)
            with (
                patch.object(model.net.lm_head, "forward", wraps=model.net.lm_head.forward) as head,
                patch.object(policy_projection, "tiled_projection", wraps=policy_projection.tiled_projection) as scorer,
            ):
                if backend == "dense":
                    logits = model.forward_policy_batch(batch).logits
                    scores = completion_token_logprobs(logits, ids, selection, temperature=0.79, dtype=torch.float32)
                    assert head.call_count == 1 and scorer.call_count == 0
                else:
                    request = completion_projection_request(ids, selection, temperature=0.79)
                    (result,) = project_policy(model, batch, request)
                    scores = result.selected[:, 0]
                    assert head.call_count == 0 and scorer.call_count == 1
            scores.square().mean().backward()
            grads = {name: p.grad.clone() for name, p in model.net.named_parameters() if p.grad is not None}
            assert any(torch.count_nonzero(grad) for name, grad in grads.items() if ".mlp.gate." in name)
            assert any(torch.count_nonzero(grad) for name, grad in grads.items() if ".mlp.experts." in name)
            snapshots.append((scores.detach(), grads))

    assert len(routes) == 2 and any(not tensor.is_floating_point() for tensor in routes[0])
    for actual, expected in zip(routes[1], routes[0], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    (dense_scores, dense_grads), (tiled_scores, tiled_grads) = snapshots
    torch.testing.assert_close(tiled_scores, dense_scores, atol=2e-6, rtol=2e-6)
    assert tiled_grads.keys() == dense_grads.keys()
    for name, expected in dense_grads.items():
        torch.testing.assert_close(tiled_grads[name], expected, atol=3e-7, rtol=3e-4, msg=name)

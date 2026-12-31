# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The MoE callbacks on models built without one of the MoT pathways."""

import math
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import Replicate, distribute_tensor

from cosmos_framework.callbacks.expert_heatmap import compute_expert_heatmap
from cosmos_framework.callbacks.moe_callback_utils import first_dtensor_device_mesh, tower_moe_block
from cosmos_framework.callbacks.moe_specialization_callback import (
    compute_moe_coactivation_metrics,
    compute_moe_router_geometry_metrics,
)
from cosmos_framework.callbacks.moe_stability_callback import (
    compute_loss_free_bias_metrics,
    compute_moe_stability_metrics,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeTextConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import Qwen3VLMoeTextSparseMoeBlock

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_HIDDEN_SIZE = 32
_NUM_EXPERTS = 4


def _single_pathway_layer(tower: str) -> nn.Module:
    """A decoder-layer stand-in built with one MoT pathway only.

    The und pathway owns ``self_attn.q_proj`` and ``mlp``; the gen pathway owns
    ``self_attn.q_proj_moe_gen`` and ``mlp_moe_gen``. A layer built without the und pathway
    (a generator paired with an external reasoner) therefore has no ``q_proj`` and no ``mlp``.
    """
    suffix = "" if tower == "und" else "_moe_gen"
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.register_module(f"q_proj{suffix}", nn.Linear(_HIDDEN_SIZE, _HIDDEN_SIZE, bias=False))

    config = Qwen3VLMoeTextConfig(
        hidden_size=_HIDDEN_SIZE,
        moe_intermediate_size=16,
        num_experts=_NUM_EXPERTS,
        num_experts_per_tok=2,
    )
    block = Qwen3VLMoeTextSparseMoeBlock(config)
    # Two tokens per expert out of four tokens, with uniform routing probabilities.
    block.total_tokens_per_expert.fill_(2)
    block.total_tokens.fill_(4)
    block.stability_tokens_per_expert.fill_(2)
    block.stability_total_tokens.fill_(4)
    block.sum_token_entropy.fill_(4 * math.log(_NUM_EXPERTS))
    block.sum_per_token_soft_eff.fill_(4 * _NUM_EXPERTS)
    block.sum_router_prob_per_expert.fill_(1)
    block.coactivation_counts[0, 1] = 2
    block.coactivation_counts[2, 3] = 2
    layer.register_module("mlp" if tower == "und" else "mlp_moe_gen", block)
    return layer


def _vfm(layer: nn.Module) -> SimpleNamespace:
    return SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=nn.ModuleList([layer]))))


@pytest.fixture
def one_rank_cpu_mesh(tmp_path: Path) -> Iterator[DeviceMesh]:
    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


def test_first_dtensor_device_mesh_is_none_without_dtensor_parameters() -> None:
    layer = _single_pathway_layer("gen")

    assert first_dtensor_device_mesh(layer) is None
    assert first_dtensor_device_mesh(nn.Module()) is None


def test_first_dtensor_device_mesh_does_not_need_the_und_projection(one_rank_cpu_mesh: DeviceMesh) -> None:
    layer = _single_pathway_layer("gen")
    assert not hasattr(layer.self_attn, "q_proj")
    projection = layer.self_attn.q_proj_moe_gen
    projection.weight = nn.Parameter(distribute_tensor(projection.weight.detach(), one_rank_cpu_mesh, [Replicate()]))

    assert first_dtensor_device_mesh(nn.ModuleList([layer])) == one_rank_cpu_mesh


def test_tower_moe_block_skips_absent_and_dense_towers() -> None:
    gen_only = _single_pathway_layer("gen")
    dense = nn.Module()
    dense.mlp = nn.Linear(_HIDDEN_SIZE, _HIDDEN_SIZE)

    assert tower_moe_block(gen_only, "und") is None
    assert tower_moe_block(gen_only, "gen") is gen_only.mlp_moe_gen
    assert tower_moe_block(dense, "und") is None
    assert tower_moe_block(dense, "gen") is None


@pytest.mark.parametrize("tower", ["und", "gen"])
def test_router_geometry_skips_the_absent_tower(tower: str) -> None:
    geometry = compute_moe_router_geometry_metrics(_vfm(_single_pathway_layer(tower)))

    assert set(geometry) == {tower}
    assert geometry[tower]["layer_indices"] == [0]
    assert torch.isfinite(geometry[tower]["mods"]).all()


@pytest.mark.parametrize("tower", ["und", "gen"])
def test_routing_statistics_are_empty_without_a_device_mesh_and_keep_their_counters(tower: str) -> None:
    """Single-process debugging has no DTensor parameters; the counter getters reset, so none may be read."""
    layer = _single_pathway_layer(tower)
    block = tower_moe_block(layer, tower)
    assert block is not None
    counters = {name: buffer.clone() for name, buffer in block.named_buffers()}
    vfm = _vfm(layer)

    assert compute_expert_heatmap(vfm) == {}
    assert compute_moe_stability_metrics(vfm) == {}
    assert compute_moe_coactivation_metrics(vfm) == {}

    assert counters and counters["total_tokens"].item() == 4
    for name, buffer in block.named_buffers():
        torch.testing.assert_close(buffer, counters[name])


@pytest.mark.parametrize("tower", ["und", "gen"])
def test_routing_statistics_skip_the_absent_tower(tower: str, one_rank_cpu_mesh: DeviceMesh) -> None:
    layer = _single_pathway_layer(tower)
    projection = getattr(layer.self_attn, "q_proj" if tower == "und" else "q_proj_moe_gen")
    projection.weight = nn.Parameter(distribute_tensor(projection.weight.detach(), one_rank_cpu_mesh, [Replicate()]))
    vfm = _vfm(layer)

    heatmaps = compute_expert_heatmap(vfm)
    assert set(heatmaps) == {tower}
    torch.testing.assert_close(heatmaps[tower], torch.full((1, _NUM_EXPERTS), 0.5))

    stability = compute_moe_stability_metrics(vfm)
    assert set(stability) == {tower}
    assert stability[tower]["layer_indices"] == [0]
    torch.testing.assert_close(stability[tower]["lif"], torch.ones(1))

    coactivation = compute_moe_coactivation_metrics(vfm)
    assert set(coactivation) == {tower}
    assert coactivation[tower]["layer_indices"] == [0]

    # Aux-loss-free bias is a gen-tower feature that this block leaves disabled.
    assert compute_loss_free_bias_metrics(vfm) == {}

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Exercise observer consumers against canonical model objects and packed outputs."""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, distribute_tensor

from cosmos_framework.callbacks.expert_heatmap import compute_expert_heatmap
from cosmos_framework.callbacks.moe_specialization_callback import compute_moe_router_geometry_metrics
from cosmos_framework.callbacks.moe_stability_callback import (
    compute_loss_free_bias_metrics,
    compute_moe_stability_metrics,
)
from cosmos_framework.callbacks.norm_monitor import NormMonitor
from cosmos_framework.model.mot.qwen3_vl_moe import Qwen3VLMoeTextModel
from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeTextConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import AuxLossFreeLoadBalancingConfig

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_moe_observers_collect_canonical_blocks_and_reset_only_owned_buffers(tmp_path: Path) -> None:
    config = Qwen3VLMoeTextConfig(
        hidden_size=32,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=1,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=64,
        rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]},
    )
    model = Qwen3VLMoeTextModel(
        config,
        qk_norm_for_text=True,
        qk_norm_for_diffusion=True,
        use_und_k_norm_for_gen=False,
        gen_aux_loss_free_load_balancing_config=AuxLossFreeLoadBalancingConfig(enabled=True),
    )
    vfm = SimpleNamespace(language_model=SimpleNamespace(model=model))
    layer = model.layers[0]
    for block in (layer.mlp, layer.mlp_moe_gen):
        block.total_tokens_per_expert.fill_(2)
        block.total_tokens.fill_(4)
        block.stability_tokens_per_expert.fill_(2)
        block.stability_total_tokens.fill_(4)
        block.sum_token_entropy.fill_(4 * math.log(4))
        block.sum_per_token_soft_eff.fill_(16)
        block.sum_router_prob_per_expert.fill_(1)
    layer.mlp_moe_gen.expert_bias.copy_(torch.tensor([-0.5, 0.0, 0.0, 0.5]))

    geometry = compute_moe_router_geometry_metrics(vfm)
    assert set(geometry) == {"und", "gen"}
    for metrics in geometry.values():
        assert metrics["layer_indices"] == [0]
        assert torch.isfinite(metrics["mods"]).all()
    bias = compute_loss_free_bias_metrics(vfm)
    assert bias["layer_indices"] == [0]
    torch.testing.assert_close(bias["saturation_fraction"], torch.tensor([0.5]))

    # Exercise the real DTensor reduction path on a one-rank CPU mesh.
    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        layer.self_attn.q_proj.weight = torch.nn.Parameter(
            distribute_tensor(layer.self_attn.q_proj.weight.detach(), mesh, [Replicate()])
        )
        heatmaps = compute_expert_heatmap(vfm)
        assert set(heatmaps) == {"und", "gen"}
        for tower, block in (("und", layer.mlp), ("gen", layer.mlp_moe_gen)):
            torch.testing.assert_close(heatmaps[tower], torch.full((1, 4), 0.5))
            assert block.total_tokens.item() == 0
            assert block.stability_total_tokens.item() == 4
        stability = compute_moe_stability_metrics(vfm)
        assert set(stability) == {"und", "gen"}
        for tower, block in (("und", layer.mlp), ("gen", layer.mlp_moe_gen)):
            assert stability[tower]["layer_indices"] == [0]
            torch.testing.assert_close(stability[tower]["lif"], torch.ones(1))
            torch.testing.assert_close(stability[tower]["dead_expert_rate"], torch.zeros(1))
            assert block.stability_total_tokens.item() == 0
    finally:
        dist.destroy_process_group()


def test_norm_monitor_tracks_generation_activations_and_gradients() -> None:
    class PackedBlock(torch.nn.Module):
        def forward(self, gen: torch.Tensor, und: torch.Tensor) -> tuple[dict[str, torch.Tensor]]:
            return ({"full_only_seq": gen * 2, "causal_seq": und * 2},)

    block = PackedBlock()
    model = SimpleNamespace(
        net=SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=torch.nn.ModuleList([block]))))
    )
    monitor = NormMonitor(track_activations=True)
    monitor._register_activation_hooks(model)
    monitor._should_record = True
    gen = torch.tensor([3.0, 4.0], requires_grad=True)
    und = torch.tensor([100.0], requires_grad=True)
    try:
        output = block(gen, und)
        output[0]["full_only_seq"].sum().backward()
        assert monitor._activation_stats["blocks.0"]["sq_sum"].item() == 100.0
        assert monitor._activation_grad_stats["blocks.0"]["sq_sum"].item() == 2.0
        assert und.grad is None
    finally:
        for hook in monitor._hooks:
            hook.remove()

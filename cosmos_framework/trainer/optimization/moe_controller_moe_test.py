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


from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn
from torch.distributed.tensor import DTensor

from cosmos_framework.model.common.moe import preserve_moe_learning_accumulators
from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeTextConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.moe_test import (
    _make_router_learning_block,
    _RecordingExperts,
    _seed_router_learning_accumulators,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import (
    AuxLossFreeLoadBalancingConfig,
    Qwen3VLMoeTextSparseMoeBlock,
)
from cosmos_framework.runtime.manifests.mot_training import update_expert_biases
from cosmos_framework.trainer.optimization.moe_controller import (
    update_bias_from_global_counts,
    update_router_bias,
)


def test_aux_loss_free_controller_uses_block_config() -> None:
    model_config = Qwen3VLMoeTextConfig(
        hidden_size=8,
        moe_intermediate_size=4,
        num_experts=4,
        num_experts_per_tok=2,
        hidden_act="silu",
    )
    controller_config = AuxLossFreeLoadBalancingConfig(
        enabled=True,
        update_speed=0.25,
        max_bias=None,
    )
    block = Qwen3VLMoeTextSparseMoeBlock(
        model_config,
        aux_loss_free_load_balancing_config=controller_config,
    )
    block.tokens_per_expert.copy_(torch.tensor([0.0, 1.0, 2.0, 3.0]))  # [4]

    update_bias_from_global_counts(block, block.tokens_per_expert.clone())  # [4]

    torch.testing.assert_close(block.expert_bias, torch.tensor([0.25, 0.25, -0.25, -0.25]))  # [4]
    assert block.aux_loss_free_load_balancing_config is controller_config
    assert "expert_bias" in block.state_dict()
    assert "tokens_per_expert" not in block.state_dict()


@pytest.mark.L0
def test_update_expert_biases_batches_layer_reduction() -> None:
    first_block = _make_router_learning_block()
    second_block = _make_router_learning_block()
    first_block.tokens_per_expert.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))  # [E]
    second_block.tokens_per_expert.copy_(torch.tensor([4.0, 3.0, 2.0, 1.0]))  # [E]
    net = nn.Module()
    net.add_module("layer_0_moe_gen", first_block)
    net.add_module("layer_1_moe_gen", second_block)

    global_counts = torch.tensor([[0.0, 2.0, 4.0, 6.0], [4.0, 0.0, 2.0, 2.0]])  # [L,E]
    reduced_dtensor = MagicMock()
    reduced_dtensor.full_tensor.return_value = global_counts
    device_mesh = MagicMock()
    device_mesh.ndim = 2

    with patch.object(DTensor, "from_local", return_value=reduced_dtensor) as from_local:
        update_expert_biases(net, device_mesh=device_mesh)

    from_local.assert_called_once()
    reduced_dtensor.full_tensor.assert_called_once_with()
    torch.testing.assert_close(first_block.expert_bias, torch.tensor([0.25, 0.25, -0.25, -0.25]))  # [E]
    torch.testing.assert_close(second_block.expert_bias, torch.tensor([-0.25, 0.25, 0.0, 0.0]))  # [E]
    torch.testing.assert_close(first_block.tokens_per_expert, torch.zeros(4))  # [E]
    torch.testing.assert_close(second_block.tokens_per_expert, torch.zeros(4))  # [E]


@pytest.mark.L0
def test_sampling_observation_preserves_router_updates_but_keeps_monitoring() -> None:
    observed_block = _make_router_learning_block()
    baseline_block = _make_router_learning_block()
    observed_block.experts = _RecordingExperts()
    _seed_router_learning_accumulators(observed_block)
    _seed_router_learning_accumulators(baseline_block)
    observed_net = nn.Module()
    observed_net.add_module("moe_gen", observed_block)
    observation_hidden_states = torch.arange(20, dtype=torch.float32).reshape(5, 4)  # [N,D]

    with preserve_moe_learning_accumulators(observed_net):
        observation_output, _ = observed_block(observation_hidden_states)  # [N,D], LBLMetadata

    assert observation_output.shape == observation_hidden_states.shape

    torch.testing.assert_close(observed_block.tokens_per_expert, baseline_block.tokens_per_expert)
    torch.testing.assert_close(
        observed_block.cosine_router.router_bias_sum,
        baseline_block.cosine_router.router_bias_sum,
    )
    torch.testing.assert_close(
        observed_block.cosine_router.router_bias_count,
        baseline_block.cosine_router.router_bias_count,
    )
    # Observation telemetry is deliberately not part of the restored learning state.
    assert observed_block.total_tokens_per_expert.sum().item() == 10
    torch.testing.assert_close(observed_block.total_tokens, torch.tensor([5]))  # [1]

    update_bias_from_global_counts(observed_block, observed_block.tokens_per_expert.clone())  # [E]
    update_bias_from_global_counts(baseline_block, baseline_block.tokens_per_expert.clone())  # [E]
    update_router_bias(observed_block, device_mesh=None)
    update_router_bias(baseline_block, device_mesh=None)

    torch.testing.assert_close(observed_block.expert_bias, baseline_block.expert_bias)
    torch.testing.assert_close(observed_block.cosine_router.router_bias, baseline_block.cosine_router.router_bias)

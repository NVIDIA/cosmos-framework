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


"""Executor optimizer-step suppression of FSDP dummy grads for globally absent modalities.

Ported from the legacy ``omni_mot_model_test.py`` cases added by tracked change (1f768c28886).
"""

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.data.sequence_packing.common.modality import MODALITIES
from cosmos_framework.model.mot.modality_activity import (
    ParameterActivityRequirement,
    collect_modality_parameter_activity,
    register_modality_module_activity,
)
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor


def _executor_double(net: torch.nn.Module) -> SimpleNamespace:
    """Return the executor state read by the optimizer-window hooks."""
    return SimpleNamespace(
        pipeline=SimpleNamespace(
            net=net,
            _modality_parameter_activity_by_id=collect_modality_parameter_activity(net),
        ),
        _optimizer_window_modality_input_presence=None,
        _optimizer_window_modality_target_presence=None,
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_globally_absent_modality_heads_skip_adamw_update_across_accumulation() -> None:
    class SparseHeads(torch.nn.Module):
        action2llm: torch.nn.Linear
        llm2action: torch.nn.Linear
        sound2llm: torch.nn.Linear
        llm2sound: torch.nn.Linear
        vae2llm: torch.nn.Linear
        llm2vae: torch.nn.Linear
        shared: torch.nn.Linear

        def __init__(self) -> None:
            super().__init__()
            self.action2llm = torch.nn.Linear(2, 2, bias=False)
            self.llm2action = torch.nn.Linear(2, 2, bias=False)
            self.sound2llm = torch.nn.Linear(2, 2, bias=False)
            self.llm2sound = torch.nn.Linear(2, 2, bias=False)
            self.vae2llm = torch.nn.Linear(2, 2, bias=False)
            self.llm2vae = torch.nn.Linear(2, 2, bias=False)
            self.shared = torch.nn.Linear(2, 2, bias=False)
            for module_name, modality, requirement in (
                ("action2llm", "action", ParameterActivityRequirement.INPUT_PRESENT),
                ("llm2action", "action", ParameterActivityRequirement.TARGET_PRESENT),
                ("sound2llm", "sound", ParameterActivityRequirement.INPUT_PRESENT),
                ("llm2sound", "sound", ParameterActivityRequirement.TARGET_PRESENT),
                ("vae2llm", "vision", ParameterActivityRequirement.INPUT_PRESENT),
                ("llm2vae", "vision", ParameterActivityRequirement.TARGET_PRESENT),
            ):
                register_modality_module_activity(
                    self,
                    module_name,
                    modality=modality,
                    requirement=requirement,
                )

    net = SparseHeads()
    for parameter in net.parameters():
        parameter.data.fill_(1.0)  # [2,2]
        parameter.grad = torch.zeros_like(parameter)  # [2,2]
    assert net.shared.weight.grad is not None
    net.shared.weight.grad.fill_(1.0)  # [2,2]
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.1, weight_decay=0.1)
    optimizer_container = SimpleNamespace(optimizers=[optimizer])
    model = _executor_double(net)

    first_input_presence = torch.tensor([True, False, False, False, False, False])  # [6]
    first_target_presence = torch.zeros(6, dtype=torch.bool)  # [6]
    second_input_presence = torch.tensor([False, False, False, True, False, False])  # [6]
    second_target_presence = torch.tensor([False, False, False, True, False, False])  # [6]
    MoTPipelineExecutor._record_optimizer_window_modality_activity(model, first_input_presence, first_target_presence)
    MoTPipelineExecutor._record_optimizer_window_modality_activity(model, second_input_presence, second_target_presence)
    assert model._optimizer_window_modality_input_presence.tolist() == [
        name in {"image", "sound"} for name in MODALITIES
    ]
    assert model._optimizer_window_modality_target_presence.tolist() == [name == "sound" for name in MODALITIES]

    action_before = net.action2llm.weight.detach().clone()  # [2,2]
    vision_before = net.vae2llm.weight.detach().clone()  # [2,2]
    vision_decoder_before = net.llm2vae.weight.detach().clone()  # [2,2]
    MoTPipelineExecutor._suppress_globally_absent_modality_updates(model, optimizer_container)
    assert net.action2llm.weight.grad is None
    assert net.llm2action.weight.grad is None
    assert net.sound2llm.weight.grad is not None
    assert net.llm2sound.weight.grad is not None
    assert net.vae2llm.weight.grad is not None
    assert net.llm2vae.weight.grad is None
    assert net.shared.weight.grad is not None
    assert model._optimizer_window_modality_input_presence is None
    assert model._optimizer_window_modality_target_presence is None

    optimizer.step()
    torch.testing.assert_close(net.action2llm.weight, action_before)
    torch.testing.assert_close(net.llm2vae.weight, vision_decoder_before)
    assert not torch.equal(net.vae2llm.weight, vision_before)
    assert net.action2llm.weight not in optimizer.state
    assert net.vae2llm.weight in optimizer.state


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("present_modalities", [("lidar",), ("video",), ()])
def test_shared_modality_parameter_is_active_when_any_input_is_present(
    present_modalities: tuple[str, ...],
) -> None:
    class SharedRigEmbedding(torch.nn.Module):
        rig_view_embed: torch.nn.Embedding

        def __init__(self) -> None:
            super().__init__()
            self.rig_view_embed = torch.nn.Embedding(12, 2)
            register_modality_module_activity(
                self,
                "rig_view_embed",
                modality=("vision", "lidar"),
                requirement=ParameterActivityRequirement.INPUT_PRESENT,
            )

    net = SharedRigEmbedding()
    net.rig_view_embed.weight.grad = torch.ones_like(net.rig_view_embed.weight)  # [12,2]
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.1)
    model = _executor_double(net)
    input_presence = torch.tensor([name in present_modalities for name in MODALITIES])  # [6]
    target_presence = torch.zeros(6, dtype=torch.bool)  # [6]

    MoTPipelineExecutor._record_optimizer_window_modality_activity(model, input_presence, target_presence)
    MoTPipelineExecutor._suppress_globally_absent_modality_updates(model, optimizer)

    if present_modalities:
        assert net.rig_view_embed.weight.grad is not None
    else:
        assert net.rig_view_embed.weight.grad is None

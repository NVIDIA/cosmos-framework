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

"""Loading DCP checkpoints saved in the legacy MoE expert layout into output-first storage."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.checkpoint import Metadata
from torch.distributed.checkpoint.metadata import TensorProperties, TensorStorageMetadata
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.checkpoint.state_dict_loader import load as dcp_load
from torch.distributed.checkpoint.state_dict_saver import save as dcp_save
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from cosmos_framework.checkpoint.expert_layout import ExpertLayoutLoadPlanner
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import native

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

E, D, I, K = 4, 8, 6, 2  # experts, hidden, intermediate, top-k (D != 2I: transposes cannot hide)
FLAT = StateDictOptions(flatten_optimizer_state_dict=True)


class _LegacyExperts(nn.Module):
    """The legacy ``[E,D,2I]`` / ``[E,I,D]`` layout that older checkpoints hold."""

    def __init__(self) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(E, D, 2 * I))  # [E,D,2I]
        self.down_proj = nn.Parameter(torch.randn(E, I, D))  # [E,I,D]
        self.act_fn = nn.SiLU()


def _model(experts: nn.Module) -> nn.Module:
    model = nn.Module()
    model.experts = experts
    model.dense = nn.Linear(D, D)
    return model


def _stepped_adamw(model: nn.Module) -> torch.optim.Optimizer:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for param in model.parameters():
        param.grad = torch.randn_like(param)
    optimizer.step()
    # set_optimizer_state_dict only initializes (and so fills) optimizer state when no gradients exist.
    optimizer.zero_grad(set_to_none=True)
    return optimizer


def test_dcp_loads_legacy_and_output_first_checkpoints(tmp_path: Path) -> None:
    """Model weights and optimizer state from either layout load into output-first storage."""
    torch.manual_seed(0)
    legacy = _model(_LegacyExperts())
    legacy_optimizer = _stepped_adamw(legacy)
    dcp_save(legacy.state_dict(), checkpoint_id=str(tmp_path / "legacy_model"), no_dist=True)
    legacy_optim_state = get_optimizer_state_dict(legacy, legacy_optimizer, options=FLAT)
    dcp_save(legacy_optim_state, checkpoint_id=str(tmp_path / "legacy_optim"), no_dist=True)

    model = _model(native.NativeMoEExperts(D, I, E, K))
    optimizer = _stepped_adamw(model)
    state = model.state_dict()
    dcp_load(state, checkpoint_id=str(tmp_path / "legacy_model"), planner=ExpertLayoutLoadPlanner(), no_dist=True)
    assert state["experts.gate_up_proj"].shape == (E, 2 * I, D)  # the caller's state dict is unchanged
    model.load_state_dict(state)
    optim_state = get_optimizer_state_dict(model, optimizer, options=FLAT)
    dcp_load(optim_state, checkpoint_id=str(tmp_path / "legacy_optim"), planner=ExpertLayoutLoadPlanner(), no_dist=True)
    set_optimizer_state_dict(model, optimizer, optim_state, options=FLAT)

    for name in ("gate_up_proj", "down_proj"):
        expected = getattr(legacy.experts, name)
        torch.testing.assert_close(getattr(model.experts, name), expected.mT, rtol=0, atol=0)
        for moment in ("exp_avg", "exp_avg_sq"):
            restored = optimizer.state[getattr(model.experts, name)][moment]
            torch.testing.assert_close(restored, legacy_optimizer.state[expected][moment].mT, rtol=0, atol=0)
    torch.testing.assert_close(model.dense.weight, legacy.dense.weight, rtol=0, atol=0)
    torch.testing.assert_close(
        optimizer.state[model.dense.weight]["exp_avg"], legacy_optimizer.state[legacy.dense.weight]["exp_avg"]
    )

    # New checkpoints hold the output-first layout and load back unchanged.
    dcp_save(model.state_dict(), checkpoint_id=str(tmp_path / "model"), no_dist=True)
    reloaded = _model(native.NativeMoEExperts(D, I, E, K))
    reloaded_state = reloaded.state_dict()
    dcp_load(reloaded_state, checkpoint_id=str(tmp_path / "model"), planner=ExpertLayoutLoadPlanner(), no_dist=True)
    reloaded.load_state_dict(reloaded_state)
    torch.testing.assert_close(reloaded.experts.gate_up_proj, model.experts.gate_up_proj, rtol=0, atol=0)


def test_legacy_checkpoint_into_expert_parallel_weights_is_rejected(tmp_path: Path) -> None:
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("ep",))
        name = "experts.gate_up_proj"
        weight = distribute_tensor(torch.zeros(E, 2 * I, D), mesh, [Shard(0)])
        saved = TensorStorageMetadata(TensorProperties(dtype=torch.float32), torch.Size((E, D, 2 * I)), [])
        with pytest.raises(ValueError, match="expert parallelism"):
            ExpertLayoutLoadPlanner().set_up_planner({name: weight}, Metadata(state_dict_metadata={name: saved}))
    finally:
        dist.destroy_process_group()

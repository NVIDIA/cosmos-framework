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

"""Tests for shared tokenizer tensor-operation helpers."""

import pytest
import torch

import cosmos_framework.model.tokenizer.visual.uniae.tensor_ops as tensor_utils

pytestmark = [pytest.mark.L0]


def test_distributed_adapter_gather_bounds_large_world_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cosmos_framework.trainer.pipelines.tokenizer.visual.losses as losses_module

    world_size = 130
    local_tensor = torch.zeros(1, dtype=torch.float32)  # [1]
    original_cat = torch.cat
    cat_fan_ins: list[int] = []

    def _fake_all_gather(tensor: torch.Tensor) -> list[torch.Tensor]:
        return [tensor + rank for rank in range(world_size)]  # [[1],...]

    def _get_world_size() -> int:
        return world_size

    def _recording_cat(
        inputs: list[torch.Tensor] | tuple[torch.Tensor, ...],
        dim: int = 0,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cat_fan_ins.append(len(inputs))
        if out is None:
            return original_cat(inputs, dim=dim)  # [N]
        return original_cat(inputs, dim=dim, out=out)  # [N]

    monkeypatch.setattr(losses_module.dist_utils, "get_world_size", _get_world_size)
    monkeypatch.setattr(losses_module.dist_utils, "all_gather_tensor", _fake_all_gather)
    monkeypatch.setattr(tensor_utils.torch, "cat", _recording_cat)

    gathered = losses_module.DistributedAdapter(device=torch.device("cpu")).gather(local_tensor)  # [world_size]
    expected = torch.arange(world_size, dtype=torch.float32)  # [world_size]

    assert cat_fan_ins
    assert max(cat_fan_ins) <= tensor_utils.MAX_CAT_INPUTS_PER_CALL
    assert torch.equal(gathered, expected)

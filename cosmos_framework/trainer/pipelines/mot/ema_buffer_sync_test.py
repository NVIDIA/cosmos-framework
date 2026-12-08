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

"""Tests for model-owned synchronization of persistent generation-MoE EMA buffers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.runtime.manifests import mot_training
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline


@pytest.mark.L0
@pytest.mark.CPU
def test_sync_ema_buffers_dispatches_only_enabled_persistent_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, torch.nn.Module, torch.nn.Module]] = []

    def record_expert(*, net: torch.nn.Module, net_ema: torch.nn.Module) -> None:
        calls.append(("expert", net, net_ema))

    def record_router(*, net: torch.nn.Module, net_ema: torch.nn.Module) -> None:
        calls.append(("router", net, net_ema))

    monkeypatch.setattr(mot_training, "sync_expert_biases_to_ema", record_expert)
    monkeypatch.setattr(mot_training, "sync_router_biases_to_ema", record_router)
    model = MoTPipeline.__new__(MoTPipeline)
    torch.nn.Module.__init__(model)
    model.net = torch.nn.Linear(2, 2)
    model.net_ema = torch.nn.Linear(2, 2)

    model.config = SimpleNamespace(ema=SimpleNamespace(enabled=False))
    model._uses_aux_loss_free_load_balancing = True
    model._uses_ema_router_bias = True
    executor = MoTPipelineExecutor.__new__(MoTPipelineExecutor)
    executor.pipeline = model
    executor.config = model.config
    executor.sync_ema_buffers()
    assert calls == []

    model.config.ema.enabled = True
    for expert_enabled, router_enabled, expected_names in (
        (False, False, []),
        (True, False, ["expert"]),
        (False, True, ["router"]),
        (True, True, ["expert", "router"]),
    ):
        calls.clear()
        model._uses_aux_loss_free_load_balancing = expert_enabled
        model._uses_ema_router_bias = router_enabled
        executor.sync_ema_buffers()
        assert calls == [(name, model.net, model.net_ema) for name in expected_names]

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

"""
Usage:
    pytest -v -s imaginaire/utils/checkpointer_test.py
"""

import os
import threading
from unittest import mock

import pytest
import torch

from cosmos_framework.checkpoint import serialization as checkpointer_module
from cosmos_framework.checkpoint.serialization import Checkpointer
from cosmos_framework.configs.core.config import CheckpointConfig, JobConfig
from cosmos_framework.trainer.pipelines.base import PipelineBase


class _LinearModel(PipelineBase):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 3)


def _train_step(model: _LinearModel, optimizer: torch.optim.Optimizer) -> None:
    optimizer.zero_grad()
    model.fc(torch.ones(2, 4)).square().sum().backward()
    optimizer.step()


@pytest.mark.L0
@pytest.mark.CPU
def test_async_save_snapshots_state_before_training_continues(tmp_path, monkeypatch):
    """The background save must record the state at save() time, not at write time.

    AdamW keeps its ``step`` counters on CPU, and a CPU model's weights and moments live there too.
    Moving the state dict to CPU must therefore copy those tensors; otherwise optimizer steps taken
    while the writer thread runs leak into the checkpoint.
    """
    monkeypatch.setenv("IMAGINAIRE_OUTPUT_ROOT", str(tmp_path))
    torch.manual_seed(0)
    model = _LinearModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
    _train_step(model, optimizer)

    expected_steps = [state["step"].item() for state in optimizer.state.values()]
    expected_weight = model.fc.weight.detach().clone()
    expected_exp_avg = optimizer.state[model.fc.weight]["exp_avg"].clone()
    assert expected_steps == [1.0, 1.0]

    # Hold the writer thread until training has advanced, as a slow multi-GB write would.
    release_writer = threading.Event()
    real_save = torch.save

    def _delayed_save(obj, f, *args, **kwargs):
        assert release_writer.wait(timeout=30)
        real_save(obj, f, *args, **kwargs)

    checkpointer = Checkpointer(
        CheckpointConfig(), JobConfig(project="test", group="checkpointer", name="async_save"), mock.MagicMock()
    )
    with mock.patch.object(checkpointer_module.torch, "save", _delayed_save):
        checkpointer.save(model, optimizer, scheduler, grad_scaler, iteration=1)
        _train_step(model, optimizer)
        _train_step(model, optimizer)
        release_writer.set()
        checkpointer.save_thread.join()

    saved = torch.load(os.path.join(checkpointer.checkpoint_dir_local, "iter_000000001.pt"), weights_only=False)
    assert [state["step"].item() for state in saved["optimizer"]["state"].values()] == expected_steps
    torch.testing.assert_close(saved["model"]["fc.weight"], expected_weight, rtol=0, atol=0)
    torch.testing.assert_close(saved["optimizer"]["state"][0]["exp_avg"], expected_exp_avg, rtol=0, atol=0)

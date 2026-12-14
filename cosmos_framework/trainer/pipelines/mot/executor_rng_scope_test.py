# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The executor's sampling scope restores the process generators for a training owner only (RF-032-7 S5).

The original inference path (``inference.py`` -> ``OmniMoTModel.generate_samples_from_batch`` at T) never forked or restored
the process generators around generation, so a later sample's sound-prefix encode (the AVAE bottleneck's ``randn_like``)
follows every earlier encode's advance. A training owner samples inside ``torch.random.fork_rng`` so a sampling callback
leaves the training RNG where it was.
"""

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Pipeline(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)
        self.device = torch.device("cpu")

    def ema_scope(self, _name: str):  # pragma: no cover - the scope is entered with use_ema=False here
        raise AssertionError("ema_scope must not be entered without use_ema")


def _executor(*, inference_mode: bool) -> MoTPipelineExecutor:
    executor = object.__new__(MoTPipelineExecutor)
    executor.pipeline = cast(Any, _Pipeline())
    executor.config = cast(Any, SimpleNamespace(enable_inference_mode=inference_mode))
    return executor


def _states() -> tuple[torch.Tensor, tuple, tuple]:
    return torch.get_rng_state().clone(), random.getstate(), np.random.get_state()


def _draw_inside_scope(executor: MoTPipelineExecutor) -> None:
    with executor.sampling_scope():
        torch.rand(3)
        random.random()
        np.random.rand()


def test_inference_route_keeps_the_process_generators_advancing() -> None:
    executor = _executor(inference_mode=True)
    executor.pipeline.train()
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    torch_before, py_before, np_before = _states()
    _draw_inside_scope(executor)
    torch_after, py_after, np_after = _states()
    assert not torch.equal(torch_before, torch_after)
    assert py_after != py_before and not np.array_equal(np_before[1], np_after[1])
    # The draws inside the scope are the process's draws: the next value equals a fresh sequence advanced by them.
    torch.manual_seed(0)
    torch.rand(3)
    expected = torch.rand(2)
    torch.set_rng_state(torch_after)
    assert torch.equal(torch.rand(2), expected)
    assert executor.pipeline.training  # train / eval restored as before


def test_training_owner_restores_the_process_generators() -> None:
    executor = _executor(inference_mode=False)
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    torch_before, py_before, np_before = _states()
    _draw_inside_scope(executor)
    torch_after, py_after, np_after = _states()
    assert torch.equal(torch_before, torch_after) and py_after == py_before
    assert np.array_equal(np_before[1], np_after[1]) and np_before[2:] == np_after[2:]


def test_validation_step_returns_the_training_objective_without_gradients() -> None:
    executor = object.__new__(MoTPipelineExecutor)
    calls: list[tuple[Any, int, bool]] = []
    result = ({"loss": torch.ones(())}, torch.ones(()))

    def _training_step(data_batch: Any, iteration: int) -> Any:
        calls.append((data_batch, iteration, torch.is_grad_enabled()))
        return result

    executor.training_step = _training_step  # type: ignore[method-assign]
    batch = {"x": torch.zeros(1)}
    assert executor.validation_step(batch, 5) is result
    assert calls == [(batch, 5, False)]

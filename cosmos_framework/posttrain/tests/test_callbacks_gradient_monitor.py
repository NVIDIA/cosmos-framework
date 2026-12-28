# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU contracts for native posttrain gradient monitoring."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.posttrain.callbacks.gradient_monitor import GradientMonitorCallback


@pytest.mark.L0
@pytest.mark.CPU
def test_gradient_monitor_reports_trainable_parameter_and_gradient_stability() -> None:
    model = torch.nn.Linear(2, 1, bias=False)
    model.weight.data.copy_(torch.tensor([[3.0, 4.0]]))  # [1,2]
    model.weight.grad = torch.tensor([[0.3, 0.4]])  # [1,2]
    trainer = SimpleNamespace(
        iteration=lambda: 0,
        model=SimpleNamespace(net=model),
        device=torch.device("cpu"),
    )
    metrics: dict[str, float] = {}

    GradientMonitorCallback(every_n=1).on_before_optimizer_step(trainer, metrics)

    assert metrics["train/gradient_monitor/parameter_rms"] == pytest.approx((25.0 / 2.0) ** 0.5)
    assert metrics["train/gradient_monitor/parameter_abs_max"] == pytest.approx(4.0)
    assert metrics["train/gradient_monitor/gradient_rms"] == pytest.approx((0.25 / 2.0) ** 0.5)
    assert metrics["train/gradient_monitor/gradient_abs_max"] == pytest.approx(0.4)
    assert metrics["train/gradient_monitor/gradient_nonzero_fraction"] == pytest.approx(1.0)
    assert metrics["train/gradient_monitor/gradient_to_parameter_rms"] == pytest.approx(0.1)


@pytest.mark.L0
@pytest.mark.CPU
def test_gradient_monitor_honors_cadence_and_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        GradientMonitorCallback(every_n=0)

    callback = GradientMonitorCallback(every_n=2)
    trainer = SimpleNamespace(iteration=lambda: 0)
    metrics: dict[str, float] = {}
    callback.on_before_optimizer_step(trainer, metrics)
    assert metrics == {}

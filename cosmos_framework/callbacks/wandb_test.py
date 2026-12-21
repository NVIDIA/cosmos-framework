# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from typing import Any
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(
    ("batches", "expected_objective", "expected_token_ce"),
    [
        pytest.param([(6.0, 2.5, 9.0, 3)], 6 / 2.5, 9 / 3, id="fractional-weights"),
        pytest.param(
            [(float(2**24), 2**24, float(2**24), 2**24), (0.0, 1, 0.0, 1)],
            2**24 / (2**24 + 1),
            2**24 / (2**24 + 1),
            id="token-count-above-fp32-precision",
        ),
    ],
)
def test_validation_logs_exact_objective_and_token_ce(
    monkeypatch: pytest.MonkeyPatch,
    batches: list[tuple[float, int | float, float, int]],
    expected_objective: float,
    expected_token_ce: float,
) -> None:
    from cosmos_framework.callbacks import wandb as callback_module

    tensor = torch.tensor

    def cpu_tensor(data: Any, **kwargs: Any) -> torch.Tensor:
        kwargs["device"] = "cpu"
        return tensor(data, **kwargs)

    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(callback_module.dist, "all_reduce", lambda value, op: None)
    monkeypatch.setattr(callback_module.distributed, "is_rank0", lambda: True)
    log_metrics = Mock()
    monkeypatch.setattr(callback_module.wandb, "log", log_metrics)

    model = Mock(emits_exact_validation_stats=True)
    callback = callback_module.WandBCallback()
    callback.on_validation_start(model, Mock())
    for numerator, denominator, token_sum, token_count in batches:
        output = {
            "val_objective_numerator": tensor(numerator),
            "val_objective_denominator": tensor(denominator),
            "val_token_ce_sum": tensor(token_sum),
            "val_n_valid_tokens": tensor(token_count),
        }
        callback.on_validation_step_end(model, {}, output, tensor(0.0))
    callback.on_validation_end(model)
    log_metrics.assert_called_once_with(
        {"val/loss": expected_objective, "val/objective": expected_objective, "val/token_ce": expected_token_ce},
        step=0,
    )

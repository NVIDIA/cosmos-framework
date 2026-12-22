# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A per-batch accumulation window steps exactly once, after the calls it was sized for."""

from __future__ import annotations

import pytest
import torch

from cosmos_framework.posttrain.algorithm.primitives.objective import OBJECTIVE_WEIGHT_SUM, Objective, Reduction
from cosmos_framework.posttrain.roles.trainer import LLMTrainer

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _objective(model: torch.nn.Module, batch: list[float]) -> tuple[torch.Tensor, dict]:
    weight = float(len(batch))
    numerator = model(torch.ones(1, 2)).sum() * sum(batch)  # []
    return numerator / max(weight, 1.0), {"loss": float(numerator), OBJECTIVE_WEIGHT_SUM: weight}


def _trainer() -> tuple[LLMTrainer, torch.nn.Module]:
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 1)
    trainer = LLMTrainer(
        model, Objective(_objective, reduction=Reduction.TOKEN_SUM), torch.optim.SGD(model.parameters(), lr=0.5)
    )
    return trainer, model


def test_the_window_steps_on_its_last_call_with_the_accumulated_normalization() -> None:
    trainer, model = _trainer()
    before = model.weight.detach().clone()
    trainer.set_accumulation_window(3)
    outcomes = [trainer.train(batch)["optim/update_outcome"] for batch in ([1.0], [], [2.0, 4.0])]
    assert outcomes == ["accumulating", "accumulating", "applied"]
    # Σ numerators / Σ weights = (1 + 6) / 3 times d(model(ones).sum())/dW = ones.
    torch.testing.assert_close(model.weight.detach(), before - 0.5 * (7.0 / 3.0) * torch.ones_like(before))
    trainer.set_accumulation_window(1)
    assert trainer.train([1.0])["optim/update_outcome"] == "applied"


def test_a_window_in_progress_cannot_be_resized() -> None:
    trainer, _ = _trainer()
    trainer.set_accumulation_window(2)
    trainer.train([1.0])
    with pytest.raises(RuntimeError, match="in progress"):
        trainer.set_accumulation_window(3)
    with pytest.raises(ValueError, match="positive integer"):
        _trainer()[0].set_accumulation_window(0)

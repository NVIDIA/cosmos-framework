# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# -----------------------------------------------------------------------------

from unittest.mock import MagicMock, patch

import pytest
import torch

from cosmos_framework.callbacks.milestone_checkpoint import MilestoneCheckpoint
from cosmos_framework.callbacks.wall_clock_checkpoint import WallClockCheckpoint

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_milestones_use_full_state_and_are_not_rolling_saves() -> None:
    callback = MilestoneCheckpoint(iterations=(50, 100), interval_minutes=30)
    callback.trainer = MagicMock()
    model = MagicMock()
    loss = torch.tensor(0.0)  # []
    with patch.object(WallClockCheckpoint, "on_training_step_end") as rolling:
        for step in (49, 50, 51, 100, 101):
            callback.on_training_step_end(model, {}, {}, loss, iteration=step)
        assert [call.kwargs["iteration"] for call in rolling.call_args_list] == [49, 51, 101]
    assert [call.kwargs["iteration"] for call in callback.trainer.checkpointer.save.call_args_list] == [50, 100]
    callback.trainer.checkpointer.save.assert_called_with(
        model, callback.trainer.optimizer, callback.trainer.scheduler, callback.trainer.grad_scaler, iteration=100
    )
    # Only rolling saves are tagged and eligible for rolling retention/pruning.
    callback.on_save_checkpoint_success(iteration=50, elapsed_time=1)
    assert not callback._triggered_iterations
    assert not callback._wall_clock_iterations


def test_an_already_saved_milestone_is_not_saved_again() -> None:
    callback = MilestoneCheckpoint(iterations=(50, 100), interval_minutes=30)
    callback.trainer = MagicMock()
    model = MagicMock()
    callback.on_save_checkpoint_start(model, iteration=50)
    loss = torch.tensor(0.0)  # []
    callback.on_training_step_end(model, {}, {}, loss, iteration=50)
    callback.trainer.checkpointer.save.assert_not_called()

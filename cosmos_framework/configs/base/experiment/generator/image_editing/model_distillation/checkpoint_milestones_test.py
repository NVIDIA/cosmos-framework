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

"""CPU checks for milestone dispatch and reuse of the existing full-state writer."""

from unittest.mock import Mock, call

import pytest

from cosmos_framework.configs.base.experiment.generator.image_editing.model_distillation.checkpoint_milestones import (
    CheckpointMilestones,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_milestones_save_live_training_state_after_resume() -> None:
    start_iteration = 751_260
    milestones = [746_260, 751_260, 756_260]
    callback = CheckpointMilestones(iterations=milestones)
    callback.config = Mock(trainer=Mock(max_iter=761_260), checkpoint=Mock(save_iter=999_999_999))
    callback.trainer = Mock()
    model, loss = Mock(), Mock()
    callback.on_train_start(model, iteration=start_iteration)
    for iteration in range(start_iteration + 1, 761_261):
        callback.on_training_step_end(model, {}, {}, loss, iteration=iteration)
    assert callback.trainer.checkpointer.save.call_args_list == [
        call(
            model,
            callback.trainer.optimizer,
            callback.trainer.scheduler,
            callback.trainer.grad_scaler,
            iteration=iteration,
        )
        for iteration in milestones
        if iteration > start_iteration
    ]


def test_trainer_owned_saves_are_not_duplicated() -> None:
    callback = CheckpointMilestones(iterations=[751_260, 756_260])
    callback.config = Mock(trainer=Mock(max_iter=756_260), checkpoint=Mock(save_iter=751_260))
    callback.trainer = Mock()
    model, loss = Mock(), Mock()
    # A periodic save has already happened; a shortened run's final save follows the hook.
    for iteration in (751_260, 756_260):
        callback.on_training_step_end(model, {}, {}, loss, iteration=iteration)
    callback.trainer.checkpointer.save.assert_not_called()

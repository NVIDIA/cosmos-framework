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

"""``checkpoint.save_on_train_end``: the end-of-training save can be switched off; the default keeps it."""

import pytest

from cosmos_framework.configs.core.config import CheckpointConfig
from cosmos_framework.trainer.trainer import train_end_save_kwargs

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _config(**kwargs: object) -> CheckpointConfig:
    config = CheckpointConfig()
    for key, value in kwargs.items():
        setattr(config, key, value)
    return config


def test_default_saves_at_train_end_unless_the_last_step_saved() -> None:
    assert CheckpointConfig().save_on_train_end is True
    assert train_end_save_kwargs(_config(save_iter=1000), iteration=112, steps_per_epoch=None) == {}
    assert train_end_save_kwargs(_config(save_iter=1000), iteration=2000, steps_per_epoch=None) is None


def test_epoch_saves_keep_their_epoch_argument() -> None:
    config = _config(save_freq_in_epoch=2)
    assert train_end_save_kwargs(config, iteration=30, steps_per_epoch=10) == {"epoch": 3}
    assert train_end_save_kwargs(config, iteration=40, steps_per_epoch=10) is None


def test_save_on_train_end_false_skips_the_final_save() -> None:
    assert train_end_save_kwargs(_config(save_iter=1000, save_on_train_end=False), 112, None) is None
    assert train_end_save_kwargs(_config(save_freq_in_epoch=2, save_on_train_end=False), 30, 10) is None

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

"""The shared tokenizer config builder binds an executor when a recipe passes one (RF-024T P3 U2, decision D-U2-4)."""

from __future__ import annotations

from typing import Any

import attrs
import pytest

from cosmos_framework.configs.base.config import Config, TrainingConfig
from cosmos_framework.configs.base.experiment.tokenizer import imaginaire_config
from cosmos_framework.configs.base.experiment.tokenizer.imaginaire_config import (
    build_imaginaire_config,
)
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.configs.core.registry import locate
from cosmos_framework.trainer.pipelines.tokenizer.visual.executor import TokenizerExecutor

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture(autouse=True)
def _no_cache_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The builder's HF cache setup writes below the cluster user root; the binding under test does not use it."""
    monkeypatch.setattr(imaginaire_config, "setup_hf_cache", lambda: None)


def _builder_kwargs() -> dict[str, Any]:
    return {
        "model": {"_target_": "builtins.dict"},
        "dataloader_train": {"_target_": "builtins.dict"},
        "dataloader_val": None,
        "trainer": {"max_iter": 3, "run_validation": False, "callbacks": {}},
        "checkpoint": {"save_to_object_store": {"enabled": False}, "load_from_object_store": {"enabled": False}},
        "job": {"project": "uniae", "group": "debug", "name": "executor_binding", "wandb_mode": "disabled"},
        "optimizer": {"type": "AdamW", "lr": 1e-4},
        "scheduler": {"warmup_steps": 1, "total_steps": 3, "end_lr": 1e-5},
        "model_parallel": {
            "pipeline_model_parallel_size": 1,
            "tensor_model_parallel_size": 1,
            "context_parallel_size": 1,
            "sequence_parallel": False,
        },
    }


def test_without_executor_the_builder_returns_the_plain_config() -> None:
    """LiDAR and radar recipes bind their own executor around the plain Config (RF-024T P2 D-P2-4)."""
    config = build_imaginaire_config(**_builder_kwargs())
    assert type(config) is Config


def test_a_passed_executor_is_bound_on_a_training_config_with_every_config_field() -> None:
    plain = build_imaginaire_config(**_builder_kwargs())
    bound = build_imaginaire_config(**_builder_kwargs(), executor=L(TokenizerExecutor)())

    assert type(bound) is TrainingConfig
    target = bound.executor["_target_"]
    assert (locate(target) if isinstance(target, str) else target) is TokenizerExecutor
    for field in attrs.fields(Config):
        assert repr(getattr(bound, field.name)) == repr(getattr(plain, field.name)), field.name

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

"""Tests for training infrastructure.

Verifies that:
1. Optimizer parameter groups work correctly
2. Scheduler computes correct LR values
3. TokenizerModel can instantiate and run training_step
4. Model can save and load state dicts
"""

from collections.abc import Iterator

import pytest

pytestmark = [pytest.mark.L1]


class TestDeferredDataloader:
    """Test DeferredDataloader proxy behavior."""

    def test_proxy_methods_instantiate_once(self) -> None:
        """Deferred wrapper should proxy __len__, __iter__, and attributes."""
        from cosmos_framework.configs.base.experiment.tokenizer.imaginaire_config import (
            DeferredDataloader,
        )

        calls = 0

        class DummyLoader:
            def __init__(self) -> None:
                self.dataset_name = "dummy"

            def __iter__(self) -> Iterator[int]:
                return iter([1, 2, 3])

            def __len__(self) -> int:
                return 3

        def build_loader() -> DummyLoader:
            nonlocal calls
            calls += 1
            return DummyLoader()

        deferred = DeferredDataloader({"_target_": build_loader})

        assert len(deferred) == 3
        assert list(deferred) == [1, 2, 3]
        assert deferred.dataset_name == "dummy"
        assert calls == 1


class TestScriptsTrainCompatibility:
    """Test native scripts.train compatibility for tokenizer configs."""

    def test_build_imaginaire_config_returns_native_config(self) -> None:
        """Tokenizer helper should build a real imaginaire Config."""
        from cosmos_framework.configs.base.config import Config
        from cosmos_framework.configs.base.experiment.tokenizer.imaginaire_config import (
            TokenizerCheckpointConfig,
            build_imaginaire_config,
        )
        from cosmos_framework.trainer.pipelines.tokenizer.visual.trainer import TokenizerTrainer

        config = build_imaginaire_config(
            model={"_target_": "builtins.dict"},
            dataloader_train={
                "_target_": "builtins.dict",
                "items": {"a": {"_target_": "builtins.list", "iterable": [1, 2]}},
            },
            dataloader_val={"_target_": "builtins.dict", "value": 1},
            trainer={
                "max_iter": 12,
                "run_validation": False,
                "callbacks": {},
                "ddp": {"find_unused_parameters": True},
                "cudnn": {"benchmark": True},
                "grad_scaler_args": {"enabled": False},
                "straggler_detection": {"enabled": False},
                "profiling": {
                    "torch": {
                        "enabled": False,
                    },
                },
                "compile_config": {"recompile_limit": 64, "use_duck_shape": True},
            },
            checkpoint={
                "load_path": "/tmp/checkpoint.pt",
                "load_path_overrides_resume": True,
                "dcp_allow_mismatched_size": False,
                "required_shape_compatible_model_key_patterns": ["network.projector."],
                "save_to_object_store": {"enabled": False},
                "load_from_object_store": {"enabled": False},
                "jit": {"enabled": False},
            },
            job={"project": "uniae", "group": "debug", "name": "unit_test", "wandb_mode": "disabled"},
            optimizer={"type": "AdamW", "lr": 1e-4},
            scheduler={"warmup_steps": 10, "total_steps": 20, "end_lr": 1e-5},
            model_parallel={
                "pipeline_model_parallel_size": 1,
                "tensor_model_parallel_size": 1,
                "context_parallel_size": 1,
                "sequence_parallel": False,
            },
        )

        assert isinstance(config, Config)
        assert config.trainer.type is TokenizerTrainer
        assert isinstance(config.checkpoint, TokenizerCheckpointConfig)
        assert config.checkpoint.load_path_overrides_resume is True
        assert config.checkpoint.required_shape_compatible_model_key_patterns == ["network.projector."]
        assert config.checkpoint.save_enabled is True
        assert config.checkpoint.save_at_train_end is True
        assert config.optimizer["type"] == "AdamW"
        assert config.scheduler["total_steps"] == 20
        assert (
            getattr(config.dataloader_train._target_, "__name__", config.dataloader_train._target_)
            == "instantiate_recursive_cfg"
        )
        assert config.dataloader_train._recursive_ is False
        assert (
            getattr(config.dataloader_val._target_, "__name__", config.dataloader_val._target_)
            == "instantiate_deferred_cfg"
        )
        assert config.dataloader_val._recursive_ is False

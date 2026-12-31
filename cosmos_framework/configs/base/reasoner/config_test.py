# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Standalone Reasoner composition without materializing weights or reading datasets."""

import attrs
import pytest
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

from cosmos_framework.configs.base.config import override
from cosmos_framework.configs.base.defaults.reasoner_data import DataSetting
from cosmos_framework.configs.base.defaults.reasoner_policy import PolicyConfig
from cosmos_framework.configs.base.reasoner.defaults.config import Config
from cosmos_framework.trainer.pipelines.reasoner.executor import ReasonerExecutor
from cosmos_framework.trainer.pipelines.reasoner.pipeline import ReasonerPipeline
from cosmos_framework.trainer.trainer import Trainer

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_standalone_config_preserves_defaults_and_independent_executor() -> None:
    # The L1 root requires the retained view; keep bare L0 collection importable.
    from cosmos_framework.configs.base.reasoner.config import make_config

    fields = attrs.fields(Config)
    assert isinstance(fields.policy.default, PolicyConfig)
    assert isinstance(fields.data_setting.default, DataSetting)
    config = override(
        make_config(),
        [
            "--",
            "model.config.policy.use_weighted_ce=true",
            "model.config.policy.weighted_ce_exponent=0.5",
            "executor.config.policy.weighted_ce_exponent=0.75",
        ],
    )
    assert isinstance(config, Config)
    assert config.trainer.type is Trainer
    assert config.model._target_ is ReasonerPipeline
    assert config.executor._target_ is ReasonerExecutor
    assert config.model.config.parallelism.data_parallel_shard_degree == 8
    assert config.model.config.policy.weighted_ce_exponent == 0.5
    assert config.executor.config.policy.weighted_ce_exponent == 0.75
    assert config.executor.config.policy.use_weighted_ce is True
    assert OmegaConf.to_container(config.model.executor_config) == OmegaConf.to_container(config.executor.config)
    store = ConfigStore.instance()
    assert "hf_export.yaml" in store.list("callbacks")
    assert "debug_image_data_qwen.yaml" in store.list("data_train")
    # The published smoke recipe covers Phase 2 VLM instead of the internal audio data stack.
    assert "pre_exp012_000_phase2_vlm_smoke_4gpu_8b.yaml" in store.list("experiment")



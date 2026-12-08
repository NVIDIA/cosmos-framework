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
"""The export reads the ``config.yaml`` a training run writes next to its checkpoints (the documented post-training export
input, docs/training.md "Export") as the structured training config: the overrides apply, and an exported inference
document, which carries no training config, is refused with a message."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from cosmos_framework.configs.base import config as root_config
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.configs.core.serialization import serialize_config
from cosmos_framework.inference.preprocessing.requests import ConfigArgs, ConfigFileType
from cosmos_framework.tools.export.export_model import _load_export_config
from cosmos_framework.trainer.pipelines.mot.config import MoTPipelineConfig
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _write_saved_run_config(path: Path) -> None:
    config = root_config.Cosmos3Config(
        model=L(MoTPipeline)(config=MoTPipelineConfig(), _recursive_=False),
        optimizer=None,
        scheduler=None,
        dataloader_train=None,
        dataloader_val=None,
        executor=None,
    )
    config.job.name = "saved-run"
    config.trainer.max_iter = 6
    serialize_config(config, path, invalid="ignore")


def _args(path: Path, overrides: list[str] = []) -> ConfigArgs:
    return ConfigArgs(
        config_file=str(path), config_file_type=ConfigFileType.YAML, experiment="", experiment_overrides=overrides
    )


def test_a_training_runs_saved_config_loads_as_the_structured_training_config(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    _write_saved_run_config(path)

    config = _load_export_config(_args(path))

    assert type(config) is root_config.Cosmos3Config
    assert config.job.name == "saved-run"
    assert config.trainer.max_iter == 6
    assert config.model._target_.endswith("trainer.pipelines.mot.pipeline.MoTPipeline")
    assert config.model.config["_type"].endswith("trainer.pipelines.mot.config.MoTPipelineConfig")


def test_an_untagged_saved_root_structures_as_the_cosmos3_root(tmp_path: Path) -> None:
    """``scripts.train`` saves the composed root without the ``_type`` tag ``train_yaml`` writes."""
    path = tmp_path / "config.yaml"
    _write_saved_run_config(path)
    document = OmegaConf.load(path)
    del document["_type"]
    OmegaConf.save(document, path)

    config = _load_export_config(_args(path))

    assert type(config) is root_config.Cosmos3Config
    assert config.job.name == "saved-run"


def test_the_overrides_apply_to_the_saved_config(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    _write_saved_run_config(path)

    config = _load_export_config(_args(path, ["trainer.max_iter=9", "job.name=renamed"]))

    assert config.trainer.max_iter == 9
    assert config.job.name == "renamed"


def test_an_inference_document_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "inference.yaml"
    OmegaConf.save(OmegaConf.create({"format": "cosmos3.inference", "version": 1, "model": {}}), path)

    with pytest.raises(ValueError, match="not a training configuration"):
        _load_export_config(_args(path))

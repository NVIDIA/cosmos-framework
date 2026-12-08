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

from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from cosmos_framework.configs.core.config import JobConfig
from cosmos_framework.runtime.logging import wandb as wandb_util

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("dict_config", [False, True])
@pytest.mark.parametrize(
    ("storage_project", "expected_wandb_project"),
    [
        ("cosmos3_vfm", "cosmos3_generator"),
        ("cosmos_reason2", "cosmos3_reasoner"),
        ("cosmos3_action", "cosmos3_action"),
    ],
)
def test_init_wandb_resolves_project_without_changing_output_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    storage_project: str,
    expected_wandb_project: str,
    dict_config: bool,
) -> None:
    monkeypatch.setenv("IMAGINAIRE_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    job = JobConfig(
        project=storage_project,
        group="group",
        name="run",
        wandb_mode="disabled",
    )
    config = SimpleNamespace(job=OmegaConf.structured(job) if dict_config else job, checkpoint=SimpleNamespace())
    config_path = Path(job.path_local) / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("{}\n", encoding="utf-8")
    init_kwargs: dict[str, object] = {}

    seen_jobs: list[JobConfig] = []

    def read_id(config_job: JobConfig, _checkpoint: object) -> str:
        seen_jobs.append(config_job)
        return "run-id"

    monkeypatch.setattr(wandb_util, "_read_wandb_id", read_id)
    monkeypatch.setattr(wandb_util.wandb, "run", None)
    monkeypatch.setattr(wandb_util.LazyConfig, "save_yaml", lambda *_args: str(config_path))
    monkeypatch.setattr(wandb_util.easy_io, "load", lambda *_args: {})
    monkeypatch.setattr(wandb_util.wandb, "init", lambda **kwargs: init_kwargs.update(kwargs))

    wandb_util.init_wandb(config, model=object())

    assert len(seen_jobs) == 1
    assert type(seen_jobs[0]) is JobConfig
    assert seen_jobs[0].path_local == job.path_local
    assert init_kwargs["dir"] == job.path_local
    assert init_kwargs["mode"] == "disabled"
    assert init_kwargs["project"] == expected_wandb_project
    assert job.path == f"{storage_project}/group/run"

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

import argparse
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, call, create_autospec

import pytest
import torch
import yaml

from cosmos_framework.configs.base.config import Config
from cosmos_framework.configs.core import LazyDict
from cosmos_framework.configs.core.lazy import LazyConfig
from cosmos_framework.runtime.launch import reproducibility as launch
from cosmos_framework.runtime.launch.reproducibility import _save_reproducibility_yaml

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@dataclass
class LaunchSetup:
    config: Config
    args: argparse.Namespace
    storage: MagicMock
    distributed: MagicMock
    warning: MagicMock


def _keep_tensor_on_cpu(tensor: torch.Tensor) -> torch.Tensor:  # tensor: [T], returns: [T]
    return tensor


@pytest.fixture
def launch_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LaunchSetup:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("IMAGINAIRE_OUTPUT_ROOT", str(tmp_path / "output"))
    monkeypatch.setattr(launch, "S3_READY", False)
    monkeypatch.setattr(launch.CRED_ENVS, "APP_ENV", "")
    monkeypatch.setattr(torch.Tensor, "cuda", _keep_tensor_on_cpu)
    monkeypatch.setattr(launch, "time", MagicMock(strftime=MagicMock(return_value="2026-09-30_12-34-56")))
    monkeypatch.setattr(launch, "get_cluster_env", MagicMock(return_value={"cluster": "test"}))
    monkeypatch.setattr(launch, "set_wandb_job_info", MagicMock())
    real_log = launch.log
    monkeypatch.setattr(launch, "log", create_autospec(real_log))

    storage = MagicMock(spec=launch.easy_io)
    storage.exists.return_value = False
    monkeypatch.setattr(launch, "easy_io", storage)
    distributed = MagicMock(get_rank=MagicMock(return_value=0))
    monkeypatch.setattr(launch, "distributed", distributed)

    config = Config(
        model=LazyDict({}),
        optimizer=LazyDict({}),
        scheduler=LazyDict({}),
        dataloader_train=None,
        dataloader_val=None,
    )
    config.job.project = "project"
    config.job.group = "group"
    config.job.name = "run"
    config.checkpoint.save_to_object_store.enabled = True
    config.checkpoint.save_to_object_store.bucket = "test-bucket"
    credentials = tmp_path / "credentials.json"
    credentials.write_text("{}")
    config.checkpoint.save_to_object_store.credentials = str(credentials)
    job_local_path = Path(config.job.path_local)
    job_local_path.mkdir(parents=True)
    (job_local_path / "config.yaml").write_text("job: test\n")
    (job_local_path / "config.pkl").write_bytes(b"test config")
    for filename in ("codebase.zip", "code.tar.gz", "git_diff.txt"):
        (tmp_path / filename).write_text("test artifact")
    args = argparse.Namespace(config="test_config.py", opts=["job.name=run"])
    return LaunchSetup(config, args, storage, distributed, launch.log.warning)


def test_save_reproducibility_yaml_preserves_shell_interpolation_syntax(tmp_path: Path) -> None:
    git_diff = (
        "EXPERIMENT=${EXPERIMENT:-default}\n"
        'if [ -z "${{RESUBMIT_COUNT}}" ]; then\n'
        '+ "TRITON_CACHE_DIR": r"/tmp/cache_\\${SLURM_JOB_ID}_\\${SLURM_PROCID}"'
    )
    metadata: dict[str, object] = {
        "git_diff": git_diff,
        "args_override": ["data_setting.distributor_seed=1993"],
    }
    output = tmp_path / "job_env.yaml"

    _save_reproducibility_yaml(metadata, str(output))

    assert yaml.safe_load(output.read_text()) == metadata


def test_log_reproducible_setup_uploads_only_config_yaml_by_default(launch_setup: LaunchSetup) -> None:
    launch.log_reproducible_setup(launch_setup.config, launch_setup.args)

    launch_setup.storage.set_s3_backend.assert_called_once_with(
        backend_args={
            "backend": "s3",
            "path_mapping": {
                "s3://timestamps_rundir/": "s3://test-bucket/project/group/run/job_runs/2026-09-30_12-34-56/",
                "s3://rundir/": "s3://test-bucket/project/group/run/",
            },
            "s3_credential_path": launch_setup.config.checkpoint.save_to_object_store.credentials,
        }
    )
    launch_setup.storage.copyfile_from_local.assert_called_once_with(
        f"{launch_setup.config.job.path_local}/config.yaml", "s3://timestamps_rundir/config.yaml"
    )
    launch_setup.storage.exists.assert_not_called()
    launch_setup.storage.load.assert_not_called()
    launch_setup.storage.dump.assert_not_called()
    assert (Path(launch_setup.config.job.path_local) / "job_env.yaml").is_file()
    assert (Path(launch_setup.config.job.path_local) / "launch_info.yaml").is_file()


@pytest.mark.parametrize("enabled,bucket", [(False, "test-bucket"), (True, ""), (False, "")])
def test_log_reproducible_setup_local_only_config_does_not_upload(
    launch_setup: LaunchSetup, monkeypatch: pytest.MonkeyPatch, enabled: bool, bucket: str
) -> None:
    launch_setup.config.checkpoint.save_to_object_store.enabled = enabled
    launch_setup.config.checkpoint.save_to_object_store.bucket = bucket
    launch_setup.config.checkpoint.save_to_object_store.credentials += ".missing"
    monkeypatch.setattr(launch.CRED_ENVS, "APP_ENV", "prod")

    launch.log_reproducible_setup(launch_setup.config, launch_setup.args)

    launch_setup.storage.copyfile_from_local.assert_not_called()
    launch_setup.storage.exists.assert_not_called()
    launch_setup.storage.load.assert_not_called()
    launch_setup.storage.dump.assert_not_called()


@pytest.mark.parametrize("existing_history", [False, True])
@pytest.mark.parametrize("storage_enabled", [False, True])
def test_log_reproducible_setup_full_upload_copies_yaml_once(
    launch_setup: LaunchSetup, existing_history: bool, storage_enabled: bool
) -> None:
    launch_setup.config.upload_reproducible_setup = True
    launch_setup.config.checkpoint.save_to_object_store.enabled = storage_enabled
    launch_setup.storage.exists.return_value = existing_history
    previous_history = {0: {"timestamp": "previous-run"}} if existing_history else {}
    launch_setup.storage.load.return_value = previous_history.copy()

    launch.log_reproducible_setup(launch_setup.config, launch_setup.args)

    local_path = launch_setup.config.job.path_local
    expected_copies = [
        call(f"{local_path}/{filename}", f"s3://timestamps_rundir/{filename}")
        for filename in ("config.yaml", "config.pkl", "job_env.yaml", "launch_info.yaml")
    ] + [
        call(filename, f"s3://timestamps_rundir/{filename}")
        for filename in ("codebase.zip", "code.tar.gz", "git_diff.txt")
    ]
    launch_setup.storage.copyfile_from_local.assert_has_calls(expected_copies, any_order=True)
    assert launch_setup.storage.copyfile_from_local.call_count == len(expected_copies)
    launch_setup.storage.exists.assert_called_once_with("s3://rundir/job_history.yaml")
    if existing_history:
        launch_setup.storage.load.assert_called_once_with("s3://rundir/job_history.yaml")
    else:
        launch_setup.storage.load.assert_not_called()
    job_info = yaml.safe_load((Path(local_path) / "job_env.yaml").read_text())
    launch_info = yaml.safe_load((Path(local_path) / "launch_info.yaml").read_text())
    expected_history = {
        **previous_history,
        len(previous_history): {
            "timestamp": "2026-09-30_12-34-56",
            "reproduce_dir": "s3://test-bucket/project/group/run/job_runs/2026-09-30_12-34-56/",
            **launch_info,
        },
    }
    assert launch_setup.storage.dump.call_args_list == [
        call(expected_history, "s3://rundir/job_history.yaml"),
        call(job_info, "s3://timestamps_rundir/cluster_env/RANK_000000.yaml"),
    ]


@pytest.mark.parametrize("upload_reproducible_setup", [False, True])
def test_log_reproducible_setup_nonzero_rank_does_not_upload_config(
    launch_setup: LaunchSetup, upload_reproducible_setup: bool
) -> None:
    launch_setup.config.upload_reproducible_setup = upload_reproducible_setup
    launch_setup.distributed.get_rank.return_value = 1

    launch.log_reproducible_setup(launch_setup.config, launch_setup.args)

    launch_setup.storage.copyfile_from_local.assert_not_called()
    launch_setup.storage.exists.assert_not_called()
    launch_setup.storage.load.assert_not_called()
    if upload_reproducible_setup:
        launch_setup.storage.dump.assert_called_once_with(
            {"cluster": "test"}, "s3://timestamps_rundir/cluster_env/RANK_000001.yaml"
        )
    else:
        launch_setup.storage.dump.assert_not_called()
    assert not (Path(launch_setup.config.job.path_local) / "job_env.yaml").exists()


@pytest.mark.parametrize("upload_reproducible_setup", [False, True])
def test_log_reproducible_setup_without_credentials_skips_uploads(
    launch_setup: LaunchSetup, upload_reproducible_setup: bool
) -> None:
    launch_setup.config.upload_reproducible_setup = upload_reproducible_setup
    launch_setup.config.checkpoint.save_to_object_store.credentials += ".missing"

    launch.log_reproducible_setup(launch_setup.config, launch_setup.args)

    assert launch_setup.storage.mock_calls == []
    assert not launch.S3_READY
    assert any(
        "config.yaml" in warning.args[0] and "skipping" in warning.args[0].lower()
        for warning in launch_setup.warning.call_args_list
    )


@pytest.mark.parametrize("upload_reproducible_setup", [False, True])
def test_log_reproducible_setup_does_not_reuse_previous_s3_readiness(
    launch_setup: LaunchSetup, upload_reproducible_setup: bool
) -> None:
    launch_setup.config.upload_reproducible_setup = upload_reproducible_setup
    launch.log_reproducible_setup(launch_setup.config, launch_setup.args)
    assert launch.S3_READY
    launch_setup.storage.reset_mock()
    launch_setup.config.checkpoint.save_to_object_store.credentials += ".missing"

    launch.log_reproducible_setup(launch_setup.config, launch_setup.args)

    assert not launch.S3_READY
    assert launch_setup.storage.mock_calls == []


@pytest.mark.parametrize("app_env", ["prod", "dev", "stg"])
def test_log_reproducible_setup_accepts_environment_credentials(
    launch_setup: LaunchSetup, monkeypatch: pytest.MonkeyPatch, app_env: str
) -> None:
    launch_setup.config.checkpoint.save_to_object_store.credentials += ".missing"
    monkeypatch.setattr(launch.CRED_ENVS, "APP_ENV", app_env)

    launch.log_reproducible_setup(launch_setup.config, launch_setup.args)

    launch_setup.storage.set_s3_backend.assert_called_once()
    launch_setup.storage.copyfile_from_local.assert_called_once_with(
        f"{launch_setup.config.job.path_local}/config.yaml", "s3://timestamps_rundir/config.yaml"
    )
    launch_setup.storage.dump.assert_not_called()


@pytest.mark.parametrize("upload_reproducible_setup", [False, True])
def test_log_reproducible_setup_config_upload_failure(
    launch_setup: LaunchSetup, upload_reproducible_setup: bool
) -> None:
    launch_setup.config.upload_reproducible_setup = upload_reproducible_setup

    def fail_config_upload(source: str, destination: str) -> None:
        if destination == "s3://timestamps_rundir/config.yaml":
            raise OSError("test upload failure")

    launch_setup.storage.copyfile_from_local.side_effect = fail_config_upload

    if upload_reproducible_setup:
        with pytest.raises(OSError, match="test upload failure"):
            launch.log_reproducible_setup(launch_setup.config, launch_setup.args)
    else:
        launch.log_reproducible_setup(launch_setup.config, launch_setup.args)
        launch.log.exception.assert_called_once_with(
            "Could not upload config.yaml. Continuing with the locally saved config."
        )
    launch_setup.storage.dump.assert_not_called()


def test_log_reproducible_setup_preserves_four_run_config_snapshots(
    launch_setup: LaunchSetup, monkeypatch: pytest.MonkeyPatch
) -> None:
    uploaded_snapshots: dict[str, bytes] = {}
    expected_snapshots: dict[str, bytes] = {}

    def capture_upload(source: str, destination: str) -> None:
        path_mapping = launch_setup.storage.set_s3_backend.call_args.kwargs["backend_args"]["path_mapping"]
        assert destination == "s3://timestamps_rundir/config.yaml"
        resolved_destination = f"{path_mapping['s3://timestamps_rundir/']}config.yaml"
        assert resolved_destination not in uploaded_snapshots
        uploaded_snapshots[resolved_destination] = Path(source).read_bytes()

    launch_setup.storage.copyfile_from_local.side_effect = capture_upload
    cache_uris = {
        name: f"s3://test-data/row-indices/{name}.lance"
        for name in ("image-a", "image-b", "video-a", "video-b", "multiview-a", "multiview-b")
    }
    validation_data = {
        "dataset": {"source": {"row_index_uri": "s3://test-data/row-indices/validation.lance"}, "split": "validation"}
    }
    parent_checkpoint = "s3://test-bucket/project/group/parent/checkpoints/iter_000001000"
    child_checkpoint = "s3://test-bucket/project/group/child/checkpoints/iter_000002000"
    run_specs = [
        ("parent", "2026-09-30_12-00-00", "", ("image-a", "video-a", "multiview-a"), (0.5, 0.3, 0.2)),
        ("parent", "2026-09-30_13-00-00", parent_checkpoint, ("image-a", "video-b", "multiview-a"), (0.4, 0.4, 0.2)),
        ("child", "2026-09-30_14-00-00", parent_checkpoint, ("image-a", "video-b", "multiview-b"), (0.3, 0.4, 0.3)),
        ("child", "2026-09-30_15-00-00", child_checkpoint, ("image-b", "video-b", "multiview-b"), (0.2, 0.5, 0.3)),
    ]
    for job_name, timestamp, checkpoint, cache_names, ratios in run_specs:
        config = deepcopy(launch_setup.config)
        config.job.name = job_name
        config.checkpoint.load_path = checkpoint
        training_data = {
            "dataset": {
                "datasets": [
                    {
                        "ratio": ratio,
                        "dataset": {
                            "modality": name.split("-")[0],
                            "source": {"row_index_uri": cache_uris[name]},
                        },
                    }
                    for name, ratio in zip(cache_names, ratios, strict=True)
                ]
            }
        }
        config.dataloader_train = LazyDict(training_data)
        config.dataloader_val = LazyDict(validation_data)
        config_path = Path(config.job.path_local) / "config.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        LazyConfig.save_yaml(config, str(config_path))
        destination = f"s3://test-bucket/project/group/{job_name}/job_runs/{timestamp}/config.yaml"
        expected_snapshots[destination] = config_path.read_bytes()
        monkeypatch.setattr(launch, "time", MagicMock(strftime=MagicMock(return_value=timestamp)))

        launch.log_reproducible_setup(config, launch_setup.args)

        snapshot = yaml.safe_load(uploaded_snapshots[destination])
        assert snapshot["job"]["name"] == job_name
        assert snapshot["upload_reproducible_setup"] is False
        assert snapshot["checkpoint"]["load_path"] == checkpoint
        assert snapshot["dataloader_train"] == training_data
        assert snapshot["dataloader_val"] == validation_data

    assert len(uploaded_snapshots) == 4
    assert uploaded_snapshots == expected_snapshots
    assert len(set(uploaded_snapshots.values())) == 4
    assert launch_setup.storage.copyfile_from_local.call_count == 4
    launch_setup.storage.exists.assert_not_called()
    launch_setup.storage.load.assert_not_called()
    launch_setup.storage.dump.assert_not_called()

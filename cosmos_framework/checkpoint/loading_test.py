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

import subprocess
from pathlib import Path
from uuid import uuid4

import pytest

from cosmos_framework.checkpoint import loading as checkpoint_loading
from cosmos_framework.checkpoint import resume_policy
from cosmos_framework.checkpoint.loading import (
    CheckpointConfig,
    CheckpointDirHf,
    CheckpointDirS3,
    CheckpointFileHf,
    CheckpointFileS3,
    _hf_download,
    download_checkpoint,
    get_checkpoint_uri,
)
from cosmos_framework.configs.core.flags import INTERNAL

EXPERIMENT = "experiment"
CHECKPOINT_ITER = "000023000"

CHECKPOINT_DIR = CheckpointConfig(
    uuid=uuid4().hex,
    name=f"{__name__}/dir",
    s3=CheckpointDirS3(
        uri=f"s3://{__name__}/{EXPERIMENT}/checkpoints/iter_{CHECKPOINT_ITER}/model",
    ),
    hf=CheckpointDirHf(
        repository="nvidia/Cosmos-Predict2.5-2B",
        revision="e26f8a125a2235c5a00245a65207402dd0cdcb89",
        subdirectory="base/post-trained",
    ),
)

CHECKPOINT_FILE = CheckpointConfig(
    uuid=uuid4().hex,
    name=f"{__name__}/file",
    s3=CheckpointFileS3(
        uri=f"s3://{__name__}/model.pt",
    ),
    hf=CheckpointFileHf(
        repository="nvidia/Cosmos-Reason2-2B",
        revision="981d433a76b30f0692e3fc07ac7ed787d9e7a0da",
        filename="config.json",
    ),
)
CHECKPOINT_FILE_HF_URI = f"hf://{CHECKPOINT_FILE.hf.repository}/{CHECKPOINT_FILE.hf.filename}"


@pytest.fixture(scope="session", autouse=True)
def register_checkpoints():
    CHECKPOINT_DIR.register()
    CHECKPOINT_FILE.register()


@pytest.mark.L0
@pytest.mark.parametrize("environment", [None, "/tmp/hf-cli"])
def test_hf_download_environment(environment: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    if environment is None:
        monkeypatch.delenv("IMAGINAIRE_HF_CLI_ENVIRONMENT", raising=False)
    else:
        monkeypatch.setenv("IMAGINAIRE_HF_CLI_ENVIRONMENT", environment)

    def run(
        cmd: list[str],
        *,
        stdout: int,
        stderr: int | None,
        text: bool,
        check: bool,
        env: dict[str, str] | None,
    ) -> subprocess.CompletedProcess[str]:
        del stdout, stderr, text, check
        assert ("--isolated" in cmd) is (environment is None)
        if environment is None:
            assert env is None
        else:
            assert env is not None
            assert env["UV_PROJECT_ENVIRONMENT"] == environment
        return subprocess.CompletedProcess(cmd, 0, stdout='{"path": "/tmp/checkpoint"}')

    monkeypatch.setattr(subprocess, "run", run)
    assert _hf_download(["org/repository"]) == "/tmp/checkpoint"


@pytest.mark.L0
def test_hf_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(subprocess.CalledProcessError):
        CHECKPOINT_FILE.hf._download()

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    CHECKPOINT_FILE.hf._download()

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    CHECKPOINT_FILE.hf._download()


@pytest.mark.L0
def test_get_checkpoint_uri():
    assert get_checkpoint_uri("/path/to/checkpoint") == "/path/to/checkpoint"
    assert get_checkpoint_uri(CHECKPOINT_FILE.uuid) == CheckpointConfig.from_uri(CHECKPOINT_FILE.uuid).s3.uri
    assert get_checkpoint_uri(CHECKPOINT_FILE_HF_URI) == CHECKPOINT_FILE_HF_URI
    with pytest.raises(ValueError):
        get_checkpoint_uri("/invalid/path", check_exists=True)
    if INTERNAL:
        assert get_checkpoint_uri("s3://invalid/uri") == "s3://invalid/uri"
    else:
        with pytest.raises(ValueError):
            get_checkpoint_uri("s3://invalid/uri")


@pytest.mark.L0
def test_download_checkpoint():
    assert download_checkpoint("/path/to/checkpoint", check_exists=False) == "/path/to/checkpoint"
    if INTERNAL:
        assert download_checkpoint(CHECKPOINT_FILE.s3.uri) == CHECKPOINT_FILE.s3.uri
        assert get_checkpoint_uri("s3://invalid/uri") == "s3://invalid/uri"
        assert download_checkpoint(CHECKPOINT_FILE_HF_URI) == CHECKPOINT_FILE_HF_URI
    else:
        with pytest.raises(ValueError):
            download_checkpoint("/invalid/path", check_exists=True)
        with pytest.raises(ValueError):
            download_checkpoint("s3://invalid/uri")

        hf_path = Path(download_checkpoint(CHECKPOINT_FILE_HF_URI))
        assert hf_path.is_file()
        assert hf_path.name == CHECKPOINT_FILE.hf.filename


@pytest.mark.L0
def test_get_checkpoint_file():
    config = CheckpointConfig.from_uri(CHECKPOINT_FILE.uuid)
    assert CheckpointConfig.from_uri(CHECKPOINT_FILE.s3.uri) is config

    if not INTERNAL:
        path = config.download()
        assert download_checkpoint(CHECKPOINT_FILE.s3.uri) == path
        assert download_checkpoint(config.s3.uri) == path
        assert download_checkpoint(path) == path

        path = Path(path)
        assert path.is_file()
        assert path.name == CHECKPOINT_FILE.hf.filename


@pytest.mark.L0
def test_get_checkpoint_dir():
    config = CheckpointConfig.from_uri(CHECKPOINT_DIR.uuid)
    assert CheckpointConfig.from_uri(CHECKPOINT_DIR.s3.uri) is config

    if not INTERNAL:
        path = config.download()
        assert download_checkpoint(CHECKPOINT_DIR.s3.uri) == path
        assert download_checkpoint(config.s3.uri) == path
        assert download_checkpoint(path) == path

        path = Path(path)
        assert path.is_dir()
        assert path.joinpath(CHECKPOINT_FILE.hf.filename).is_file()


# ---- the resume policy has one implementation, cosmos_framework.checkpoint.resume_policy (RF-056 MR-O Q-115) ----
@pytest.mark.L0
@pytest.mark.CPU
def test_loading_keeps_no_copy_of_the_resume_policy() -> None:
    """OWNERSHIP_MAP M-3.4a: the same-job resume policy lives in ``resume_policy.py`` only, with its remote and local
    marker readers; the reasoner pre-training submitter imports it from there."""
    copy = {
        "ResumeMode",
        "enforce_checkpoint_resume_policy",
        "_read_latest_checkpoint",
        "_CHECKPOINT_BUCKET",
        "_CHECKPOINT_CREDENTIALS",
        "_JOB_PROJECT",
    }
    assert copy & set(vars(checkpoint_loading)) == set()
    assert {"enforce_checkpoint_resume_policy", "ResumeMode", "_read_latest_checkpoint"} <= set(vars(resume_policy))


@pytest.mark.L0
def test_a_registered_directory_checkpoint_answers_to_its_hf_uri():
    config = CheckpointConfig.from_uri(CHECKPOINT_DIR.uuid)
    hf_uri = f"hf://{CHECKPOINT_DIR.hf.repository}/{CHECKPOINT_DIR.hf.subdirectory}"

    assert CHECKPOINT_DIR.hf.uri == hf_uri
    assert CheckpointConfig.from_uri(hf_uri) is config
    assert CheckpointConfig.from_uri(hf_uri + "/") is config
    # A file checkpoint keeps the plain hf:// download route; the bare repository of one is not a directory checkpoint.
    assert CheckpointConfig.maybe_from_uri(f"hf://{CHECKPOINT_FILE.hf.repository}") is None

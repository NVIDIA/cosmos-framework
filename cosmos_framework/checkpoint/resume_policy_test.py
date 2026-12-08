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
from unittest.mock import Mock

import pytest

from cosmos_framework.checkpoint import resume_policy as checkpoint_resume_policy

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_remote_local_checkpoint_reader_returns_marker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    marker_path = tmp_path / "latest_checkpoint.txt"
    run = Mock(return_value=subprocess.CompletedProcess([], 0, stdout="iter_000002000\n", stderr=""))
    monkeypatch.setattr(checkpoint_resume_policy.subprocess, "run", run)

    result = checkpoint_resume_policy._read_remote_local_latest_checkpoint(marker_path, "oci-jhb-slurm-1")

    assert result == "iter_000002000"
    command = run.call_args.args[0]
    assert command[:6] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "oci-jhb-slurm-1"]
    assert command[6].startswith("python3 - ")
    assert bytes.fromhex(command[6].removeprefix("python3 - ")).decode("utf-8") == str(marker_path)
    assert run.call_args.kwargs == {
        "input": checkpoint_resume_policy._REMOTE_MARKER_READ_SCRIPT,
        "capture_output": True,
        "text": True,
        "check": False,
        "timeout": 30,
    }


@pytest.mark.skipif(not Path("/bin/csh").is_file(), reason="CSH is unavailable")
def test_remote_marker_command_survives_csh_boundary(tmp_path: Path) -> None:
    marker_path = tmp_path / "marker path with spaces.txt"
    marker_path.write_text("iter_000002000\n")

    result = subprocess.run(
        ["/bin/csh", "-c", checkpoint_resume_policy._remote_marker_read_command(marker_path)],
        input=checkpoint_resume_policy._REMOTE_MARKER_READ_SCRIPT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == "iter_000002000\n"


def test_remote_local_checkpoint_reader_reports_missing_marker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run = Mock(
        return_value=subprocess.CompletedProcess(
            [],
            checkpoint_resume_policy._REMOTE_MISSING_MARKER_EXIT_CODE,
            stdout="",
            stderr="",
        )
    )
    monkeypatch.setattr(checkpoint_resume_policy.subprocess, "run", run)

    assert (
        checkpoint_resume_policy._read_remote_local_latest_checkpoint(
            tmp_path / "latest_checkpoint.txt",
            "oci-jhb-slurm-1",
        )
        is None
    )


@pytest.mark.parametrize(
    ("return_code", "detail"),
    [
        (4, "PermissionError: access denied"),
        (255, "connection refused"),
    ],
)
def test_remote_local_checkpoint_reader_does_not_treat_read_failure_as_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    return_code: int,
    detail: str,
) -> None:
    run = Mock(return_value=subprocess.CompletedProcess([], return_code, stdout="", stderr=detail))
    monkeypatch.setattr(checkpoint_resume_policy.subprocess, "run", run)

    with pytest.raises(RuntimeError, match=detail):
        checkpoint_resume_policy._read_remote_local_latest_checkpoint(
            tmp_path / "latest_checkpoint.txt",
            "oci-jhb-slurm-1",
        )


@pytest.mark.parametrize(
    ("resume", "latest_checkpoint", "expected_resume"),
    [
        (True, "iter_000002000", True),
        (False, None, False),
        ("Auto", "iter_000002000", True),
        ("Auto", None, False),
    ],
)
def test_enforce_checkpoint_resume_policy(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    resume: checkpoint_resume_policy.ResumeMode,
    latest_checkpoint: str | None,
    expected_resume: bool,
) -> None:
    monkeypatch.setattr(
        checkpoint_resume_policy,
        "_read_latest_checkpoint",
        lambda marker_key: latest_checkpoint,
    )

    result = checkpoint_resume_policy.enforce_checkpoint_resume_policy(
        resume,
        job_group="group",
        job_name="job",
    )

    assert result is expected_resume
    output = capsys.readouterr().out
    assert ("resuming" in output) is expected_resume
    assert ("training from scratch" in output) is (not expected_resume)


def test_resume_true_requires_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checkpoint_resume_policy, "_read_latest_checkpoint", lambda marker_key: None)

    with pytest.raises(FileNotFoundError, match="resume=True requires"):
        checkpoint_resume_policy.enforce_checkpoint_resume_policy(
            True,
            job_group="group",
            job_name="job",
        )


def test_resume_false_rejects_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        checkpoint_resume_policy,
        "_read_latest_checkpoint",
        lambda marker_key: "iter_000002000",
    )

    with pytest.raises(FileExistsError, match="resume=False requires a new job name"):
        checkpoint_resume_policy.enforce_checkpoint_resume_policy(
            False,
            job_group="group",
            job_name="job",
        )


def test_resume_false_rejects_local_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker_path = tmp_path / "cosmos_reason2/group/job/checkpoints/latest_checkpoint.txt"
    marker_path.parent.mkdir(parents=True)
    marker_path.write_text("iter_000003000\n")
    monkeypatch.setattr(
        checkpoint_resume_policy,
        "_read_latest_checkpoint",
        lambda marker_key: pytest.fail("local checkpoint policy must not query object storage"),
    )

    with pytest.raises(FileExistsError, match=str(marker_path)):
        checkpoint_resume_policy.enforce_checkpoint_resume_policy(
            False,
            job_group="group",
            job_name="job",
            local_output_root=str(tmp_path),
        )


def test_resume_false_checks_marker_on_selected_cluster(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker_path = tmp_path / "cosmos_reason2/group/job/checkpoints/latest_checkpoint.txt"
    remote_read = Mock(return_value="iter_000003000")
    monkeypatch.setattr(checkpoint_resume_policy, "_read_remote_local_latest_checkpoint", remote_read)
    monkeypatch.setattr(
        checkpoint_resume_policy,
        "_read_local_latest_checkpoint",
        lambda _marker_path: pytest.fail("remote checkpoint policy must not read the submission host"),
    )

    with pytest.raises(FileExistsError, match=f"oci-jhb-slurm-1:{marker_path}"):
        checkpoint_resume_policy.enforce_checkpoint_resume_policy(
            False,
            job_group="group",
            job_name="job",
            local_output_root=str(tmp_path),
            local_checkpoint_cluster="oci-jhb-slurm-1",
        )

    remote_read.assert_called_once_with(marker_path, "oci-jhb-slurm-1")


def test_local_checkpoint_policy_reports_missing_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        checkpoint_resume_policy,
        "_read_latest_checkpoint",
        lambda marker_key: pytest.fail("local checkpoint policy must not query object storage"),
    )

    result = checkpoint_resume_policy.enforce_checkpoint_resume_policy(
        False,
        job_group="group",
        job_name="job",
        local_output_root=str(tmp_path),
    )

    assert result is False
    assert str(tmp_path / "cosmos_reason2/group/job/checkpoints/latest_checkpoint.txt") in capsys.readouterr().out


def test_local_checkpoint_policy_does_not_treat_read_failure_as_missing(tmp_path: Path) -> None:
    marker_path = tmp_path / "cosmos_reason2/group/job/checkpoints/latest_checkpoint.txt"
    marker_path.mkdir(parents=True)

    with pytest.raises(IsADirectoryError):
        checkpoint_resume_policy.enforce_checkpoint_resume_policy(
            False,
            job_group="group",
            job_name="job",
            local_output_root=str(tmp_path),
        )


def test_invalid_resume_mode_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checkpoint_resume_policy, "_read_latest_checkpoint", lambda marker_key: None)

    with pytest.raises(ValueError, match="resume must be True, False, or 'Auto'"):
        checkpoint_resume_policy.enforce_checkpoint_resume_policy(
            "invalid",  # type: ignore[arg-type]
            job_group="group",
            job_name="job",
        )

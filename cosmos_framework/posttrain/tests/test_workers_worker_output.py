# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A worker writes its output to its own file of the launch's directory when the launch names one
(``POSTTRAIN_WORKER_LOG_DIR``): Python and native writes alike, and what was written survives a hard kill.
Each case runs in its own interpreter, since the redirect replaces the process's file descriptors."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

REPO = Path(__file__).resolve().parents[3]
WORKER = """
import os, subprocess, sys
from cosmos_framework.posttrain.workers.ray import _redirect_worker_output
print("before the redirect", flush=True)
_redirect_worker_output()
print("python stdout")
print("python stderr", file=sys.stderr)
os.write(2, b"native fd 2\\n")
subprocess.run([sys.executable, "-c", "print('child process')"], check=True)
"""


def _run(code: str, log_dir: Path | None) -> subprocess.CompletedProcess:
    env = {key: value for key, value in os.environ.items() if key != "POSTTRAIN_WORKER_LOG_DIR"}
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), env.get("PYTHONPATH", "")])
    if log_dir is not None:
        env["POSTTRAIN_WORKER_LOG_DIR"] = str(log_dir)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)


def test_every_write_of_the_process_lands_in_its_own_file(tmp_path: Path) -> None:
    result = _run(WORKER, tmp_path)
    assert result.returncode == 0, result.stderr
    (log,) = tmp_path.iterdir()
    assert log.name.endswith(".log") and "-" in log.name
    text = log.read_text()
    assert text.startswith("[worker] host=") and " pid=" in text.splitlines()[0]
    for line in ("python stdout", "python stderr", "native fd 2", "child process"):
        assert line in text
    # Only what came before the redirect reaches the original streams.
    assert result.stdout == "before the redirect\n" and result.stderr == ""


def test_what_was_written_survives_a_hard_kill(tmp_path: Path) -> None:
    code = (
        "import os, signal\n"
        "from cosmos_framework.posttrain.workers.ray import _redirect_worker_output\n"
        "_redirect_worker_output()\n"
        "print('last words')\n"
        "os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    result = _run(code, tmp_path)
    assert result.returncode == -signal.SIGKILL
    (log,) = tmp_path.iterdir()
    assert "last words" in log.read_text()


def test_without_a_directory_nothing_changes(tmp_path: Path) -> None:
    result = _run(WORKER, None)
    assert result.returncode == 0, result.stderr
    assert "python stdout" in result.stdout and "child process" in result.stdout
    assert "python stderr" in result.stderr and "native fd 2" in result.stderr


def test_a_directory_that_cannot_take_the_file_fails_the_worker(tmp_path: Path) -> None:
    result = _run(WORKER, tmp_path / "missing")
    assert result.returncode != 0 and "FileNotFoundError" in result.stderr
    assert "python stdout" not in result.stdout

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Executable contract for the PyTriton bounded-server-logs patch."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

PATCH_SCRIPT = Path(__file__).resolve().parents[1] / "patches" / "pytriton" / "patch_pytriton.py"

# The pytriton 0.7.0 lines the patch rewrites, in their original form.
UPSTREAM = '''\
import ctypes.util
import threading
from typing import Union


class TritonServer:
    def __init__(self):
        self._tritonserver_running_cmd = None
        self._tritonserver_logs = ""
        self._verbose = True

    def start(self):
        if True:
            self._tritonserver_logs = ""
            self._tritonserver_running_cmd = tritonserver_cmd(
                _err_to_out=True,
                _out=self._record_logs,
                _out_bufsize=0,
                _err_bufsize=0,
                _bg=True,
            )

    def logs(self) -> str:
        """Return the server logs of running server.

        Returns:
            String with capture logs
        """
        return self._tritonserver_logs

    def _record_logs(self, line: Union[bytes, str]) -> None:
        """Record logs obtained from server process."""
        if isinstance(line, bytes):
            line = line.decode("utf-8", errors="replace")

        self._tritonserver_logs += line
'''


HANDSHAKE = (
    "                inference_handler_config = get_config_from_handshake_server(handshake_socket)\n"
)


def _run_patch(target: Path) -> subprocess.CompletedProcess:
    environ = {**os.environ, "PYTHONPATH": str(target.parents[2])}
    return subprocess.run(
        [sys.executable, str(PATCH_SCRIPT)], env=environ, capture_output=True, text=True, check=False
    )


def _load(target: Path):
    spec = importlib.util.spec_from_file_location(f"patched_{target.stem}", target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def target(tmp_path: Path) -> Path:
    package = tmp_path / "site" / "pytriton"
    (package / "server").mkdir(parents=True)
    (package / "proxy").mkdir()
    (package / "__init__.py").write_text("")
    (package / "proxy" / "model.py").write_text(HANDSHAKE)
    path = package / "server" / "triton_server.py"
    path.write_text(UPSTREAM)
    return path


def test_patch_removes_the_quadratic_append_and_byte_buffering(target: Path):
    assert _run_patch(target).returncode == 0

    patched = target.read_text()
    assert "self._tritonserver_logs += line" not in patched
    assert "_out_bufsize=1," in patched
    assert "_err_bufsize=1," in patched
    assert "_out_bufsize=0," not in patched


def test_patched_server_records_logs_and_reads_them_back(target: Path):
    assert _run_patch(target).returncode == 0

    server = _load(target).TritonServer()
    for line in ("alpha\n", b"beta\n", "gamma\n"):
        server._record_logs(line)

    assert server.logs() == "alpha\nbeta\ngamma\n"
    # Still readable through the attribute the fatal-error path uses.
    assert server._tritonserver_logs == "alpha\nbeta\ngamma\n"


def test_patched_buffer_is_bounded(target: Path):
    assert _run_patch(target).returncode == 0
    module = _load(target)

    server = module.TritonServer()
    maxlen = server._tritonserver_log_chunks.maxlen
    assert maxlen is not None

    for index in range(maxlen + 100):
        server._record_logs(f"{index}\n")

    assert len(server._tritonserver_log_chunks) == maxlen
    assert server.logs().startswith("100\n")


def test_patch_is_idempotent(target: Path):
    assert _run_patch(target).returncode == 0
    once = target.read_text()

    second = _run_patch(target)
    assert second.returncode == 0
    assert "already applied" in second.stdout
    assert target.read_text() == once


def test_patch_fails_closed_on_unknown_upstream(target: Path):
    target.write_text("# incompatible future pytriton source\n")

    result = _run_patch(target)

    assert result.returncode != 0
    assert "update the patch" in result.stderr
    assert target.read_text() == "# incompatible future pytriton source\n"

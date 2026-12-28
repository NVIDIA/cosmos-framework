# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Local termination observation does not initialize Torch or collectives."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_expired_handover_budget_does_not_start_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.roles.rollout.serving.client import SessionClient

    token = tmp_path / "token"
    token.write_text("canary")
    client = SessionClient("http://unused.invalid", str(token))
    monkeypatch.setenv("POSTTRAIN_AGENT_SHUTDOWN_DEADLINE", str(time.monotonic() - 1))
    with pytest.raises(TimeoutError, match="shutdown budget"):
        client.request("/session/release", timeout=3600)


def test_local_sentinel_and_signal_are_torch_free(tmp_path: Path) -> None:
    code = """
import importlib.abc, os, signal, sys
from pathlib import Path
class DenyTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise AssertionError("local check imported Torch")
sys.meta_path.insert(0, DenyTorch())
from cosmos_framework.posttrain.control.termination import TerminationWatch
sentinel = Path(sys.argv[1])
watch = TerminationWatch(str(sentinel))
assert watch.local_reason() is None
os.kill(os.getpid(), signal.SIGUSR1)
assert "SIGUSR1" in watch.local_reason()
sentinel.touch()
assert str(sentinel) in watch.local_reason()
"""
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path / "signal")], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr

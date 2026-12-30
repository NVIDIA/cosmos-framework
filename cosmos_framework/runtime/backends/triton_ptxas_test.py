# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""L0 unit tests for Triton ``ptxas`` target-architecture compatibility probes."""

from __future__ import annotations

import stat
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.runtime.backends import torch as torch_backend

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture(autouse=True)
def _clear_probe_cache() -> None:
    torch_backend.clear_triton_ptxas_probe_cache()
    yield
    torch_backend.clear_triton_ptxas_probe_cache()


def _write_fake_ptxas(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _mock_cuda_and_triton(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ptxas_path: Path,
    capability: tuple[int, int] = (11, 0),
    cuda_version: str = "13.0",
) -> None:
    compiler_mod = types.ModuleType("triton.backends.nvidia.compiler")
    compiler_mod.sm_arch_from_capability = lambda arch: f"sm_{arch}{'a' if arch >= 90 else ''}"  # type: ignore[attr-defined]
    compiler_mod.get_ptxas = lambda _arch: SimpleNamespace(path=str(ptxas_path), version=cuda_version)  # type: ignore[attr-defined]
    compiler_mod.ptx_get_version = lambda _ver: 90  # type: ignore[attr-defined]

    triton_mod = types.ModuleType("triton")
    backends_mod = types.ModuleType("triton.backends")
    nvidia_mod = types.ModuleType("triton.backends.nvidia")
    nvidia_mod.compiler = compiler_mod  # type: ignore[attr-defined]
    backends_mod.nvidia = nvidia_mod  # type: ignore[attr-defined]
    triton_mod.backends = backends_mod  # type: ignore[attr-defined]

    for name, mod in (
        ("triton", triton_mod),
        ("triton.backends", backends_mod),
        ("triton.backends.nvidia", nvidia_mod),
        ("triton.backends.nvidia.compiler", compiler_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "cuda", cuda_version)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: capability)


def test_cpu_non_cuda_rocm_and_missing_triton_are_noops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        torch_backend.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("subprocess.run must not be called for CPU/non-CUDA/no-Triton"),
    )
    assert torch_backend.check_triton_ptxas_support("cpu").supported is True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert torch_backend.check_triton_ptxas_support(None).supported is True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "cuda", None)
    assert torch_backend.check_triton_ptxas_support("cuda:0").supported is True

    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (11, 0))
    monkeypatch.setitem(sys.modules, "triton.backends.nvidia", None)
    assert torch_backend.check_triton_ptxas_support("cuda:0").supported is True


def test_supported_ptxas_succeeds_and_is_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    count_file = tmp_path / "count.txt"
    count_file.write_text("0", encoding="utf-8")
    ptxas = _write_fake_ptxas(
        tmp_path / "ptxas-blackwell",
        f"""
import sys
args = sys.argv[1:]
p = {str(count_file)!r}
with open(p, encoding="utf-8") as f:
    n = int(f.read().strip())
with open(p, "w", encoding="utf-8") as f:
    f.write(str(n + 1))
with open(args[args.index("-o") + 1], "wb") as f:
    f.write(b"cubin")
""",
    )
    _mock_cuda_and_triton(monkeypatch, ptxas_path=ptxas, capability=(11, 0))

    first = torch_backend.check_triton_ptxas_support("cuda:0")
    second = torch_backend.check_triton_ptxas_support("cuda:0")
    assert first.supported is True and first.sm_arch == "sm_110a" and first.ptxas_path == str(ptxas)
    assert second == first
    assert count_file.read_text(encoding="utf-8").strip() == "1"


def test_sm_110a_rejection_returns_unsupported_and_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ptxas = _write_fake_ptxas(
        tmp_path / "ptxas-blackwell",
        """
import sys
sys.stderr.write("ptxas-blackwell fatal : Value 'sm_110a' is not defined for option 'gpu-name'\\n")
sys.exit(255)
""",
    )
    _mock_cuda_and_triton(monkeypatch, ptxas_path=ptxas, capability=(11, 0))
    warnings: list[str] = []
    monkeypatch.setattr(torch_backend.log, "warning", lambda message, *args, **kwargs: warnings.append(message))

    assert torch_backend.warn_if_triton_ptxas_unsupported("cuda:0", scope="torch.compile for inference") is False
    assert len(warnings) == 1
    assert all(tok in warnings[0] for tok in ("sm_110a", str(ptxas), "--no-use-torch-compile"))


def test_probe_timeout_returns_unsupported_and_is_not_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ptxas = _write_fake_ptxas(tmp_path / "ptxas-blackwell", "import sys; sys.exit(0)")
    _mock_cuda_and_triton(monkeypatch, ptxas_path=ptxas, capability=(11, 0))
    calls = 0

    def _timeout(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])

    monkeypatch.setattr(torch_backend.subprocess, "run", _timeout)
    assert torch_backend.check_triton_ptxas_support("cuda:0", timeout_s=0.1).supported is False
    assert torch_backend.check_triton_ptxas_support("cuda:0", timeout_s=0.1).supported is False
    assert calls == 2

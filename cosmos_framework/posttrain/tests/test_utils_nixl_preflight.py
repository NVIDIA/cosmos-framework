# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""NIXL runtime contract selection: the installed nixl version picks the contract within a CUDA family."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

from cosmos_framework.posttrain.utils import nixl_preflight
from cosmos_framework.posttrain.workers import nixl as nixl_workers

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_SELECTORS = (
    "POSTTRAIN_NIXL_CONTRACT",
    "POSTTRAIN_NIXL_CUDA_FLAVOR",
    "POSTTRAIN_CUDA_FLAVOR",
    "POSTTRAIN_RUNTIME_GROUP",
)
_SUPPORTED = "cu12-1.3.2, cu13-1.3.2, cu13-1.4.1, cu13-1.6.0"

Install = Callable[[dict[str, str], str], None]


@pytest.fixture
def install(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Install:
    """Pin everything validate_nixl_runtime reads except the installed distributions and Torch's CUDA."""
    for key in _SELECTORS:
        monkeypatch.delenv(key, raising=False)
    (tmp_path / "libuct_cuda.so.0").touch()
    monkeypatch.setenv("UCX_TLS", "rc_mlx5,cuda_copy,tcp")
    monkeypatch.setenv("UCX_NET_DEVICES", "mlx5_0:1,eth0")
    monkeypatch.setenv("UCX_MODULE_DIR", str(tmp_path))
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(__version__="0.0.0"))
    monkeypatch.setattr(nixl_workers, "nixl_available", lambda: (True, ""))

    def _install(distributions: dict[str, str], torch_cuda: str) -> None:
        def installed_version(distribution: str) -> str:
            if distribution not in distributions:
                raise PackageNotFoundError(distribution)
            return distributions[distribution]

        monkeypatch.setattr(nixl_preflight, "version", installed_version)
        torch_cuda_version = types.SimpleNamespace(cuda=torch_cuda)
        monkeypatch.setitem(
            sys.modules, "torch", types.SimpleNamespace(__version__="0.0.0", version=torch_cuda_version)
        )

    return _install


@pytest.mark.parametrize(
    "group,contract,torch_cuda",
    [
        ("legacy-cu128", "cu12-1.3.2", "12.8"),
        ("legacy-gr00t", "cu13-1.3.2", "13.0"),
        ("core", "cu13-1.4.1", "13.0"),
        ("core", "cu13-1.6.0", "13.0"),
    ],
)
def test_installed_nixl_selects_its_contract(
    install: Install, monkeypatch: pytest.MonkeyPatch, group: str, contract: str, torch_cuda: str
) -> None:
    pins, _ = nixl_preflight._runtime_contract(contract)
    install(pins, torch_cuda)
    monkeypatch.setenv("POSTTRAIN_RUNTIME_GROUP", group)

    report, failures = nixl_preflight.validate_nixl_runtime()

    assert failures == []
    assert f"nixl_contract={contract}" in report
    assert {f"{distribution}={pinned}" for distribution, pinned in pins.items()} <= set(report)


def test_nixl_141_on_a_legacy_cu128_image_is_rejected(install: Install, monkeypatch: pytest.MonkeyPatch) -> None:
    pins, _ = nixl_preflight._runtime_contract("cu12-1.3.2")
    install({**pins, "nixl": "1.4.1"}, "12.8")
    monkeypatch.setenv("POSTTRAIN_RUNTIME_GROUP", "legacy-cu128")

    report, failures = nixl_preflight.validate_nixl_runtime()

    assert "cuda_flavor=cu128" in report
    assert failures == [
        "no NIXL runtime contract 'cu12-1.4.1' (selected by POSTTRAIN_NIXL_CONTRACT, else by the CUDA flavor and "
        f"the installed nixl version); supported contracts: {_SUPPORTED}"
    ]
    assert "cuda-bindings=12.9.4" in report


def test_nixl_160_requires_the_matching_cu13_backend(install: Install, monkeypatch: pytest.MonkeyPatch) -> None:
    pins, _ = nixl_preflight._runtime_contract("cu13-1.4.1")
    install({**pins, "nixl": "1.6.0"}, "13.0")
    monkeypatch.setenv("POSTTRAIN_RUNTIME_GROUP", "core")
    _, failures = nixl_preflight.validate_nixl_runtime()
    assert failures == ["nixl-cu13==1.4.1, expected the locked version 1.6.0"]

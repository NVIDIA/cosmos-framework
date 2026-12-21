# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU tests of topology detection and NVRX's representable NUMA layouts."""

import json
import subprocess
import sys

import pytest

from cosmos_framework.runtime.launch import nvrx_numa

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(
    ("nodes", "expected"),
    [([0, 0, 1, 1], 2), ([0] * 4 + [1] * 4, 4), ([0, 0, 1, 1, 2, 2, 3, 3], 2), ([0, 1, 2, 3], 1), ([0, 0], 2)],
)
def test_supported_gpu_numa_layouts(nodes: list[int], expected: int) -> None:
    assert nvrx_numa.gpus_per_numa(nodes) == expected


@pytest.mark.parametrize("nodes", [[0, 1, 0, 1], [0, 0, 1], [1, 1]])
def test_unrepresentable_gpu_numa_layouts(nodes: list[int]) -> None:
    with pytest.raises(ValueError, match="consecutive grouping"):
        nvrx_numa.gpus_per_numa(nodes)


def _stub_topology(monkeypatch: pytest.MonkeyPatch, visible_uuids: list[str]) -> None:
    # Physical GPU indices are interleaved. CUDA-visible order can make the same
    # devices consecutive, and CPU NUMA affinity differs from GPU memory NUMA IDs.
    inventory = "0, GPU-a\n1, GPU-c\n2, GPU-b\n3, GPU-d\n"
    topology = (
        "        GPU0 GPU1 GPU2 GPU3 CPU Affinity NUMA Affinity GPU NUMA ID\n"
        "GPU0    X    NV18 NV18 NV18 0-71         0             8\n"
        "GPU1    NV18 X    NV18 NV18 72-143       1             9\n"
        "GPU2    NV18 NV18 X    NV18 0-71         0             10\n"
        "GPU3    NV18 NV18 NV18 X    72-143       1             11\n"
    )

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        environment = kwargs["env"]
        assert isinstance(environment, dict)
        assert environment["CUDA_VISIBLE_DEVICES"] == ",".join(visible_uuids)
        if command[0] == sys.executable:
            output = json.dumps(visible_uuids)
        elif "--query-gpu=index,uuid" in command:
            output = inventory
        else:
            assert command == ["nvidia-smi", "topo", "-m"]
            output = topology
        return subprocess.CompletedProcess(command, 0, stdout=output)

    monkeypatch.setattr(nvrx_numa.shutil, "which", lambda *_args, **_kwargs: "/usr/bin/numactl")
    monkeypatch.setattr(nvrx_numa.subprocess, "run", run)


def test_detection_uses_cuda_order_and_cpu_numa_affinity(monkeypatch: pytest.MonkeyPatch) -> None:
    visible = ["GPU-a", "GPU-b", "GPU-c", "GPU-d"]
    _stub_topology(monkeypatch, visible)
    environment = {"CUDA_VISIBLE_DEVICES": ",".join(visible)}
    nvrx_numa.configure_numa_binding(environment, 4)
    assert environment["NVRX_GPUS_PER_NUMA"] == "2"


def test_unsupported_topology_warns_with_documentation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    visible = ["GPU-a", "GPU-c", "GPU-b", "GPU-d"]
    _stub_topology(monkeypatch, visible)
    environment = {"CUDA_VISIBLE_DEVICES": ",".join(visible)}
    nvrx_numa.configure_numa_binding(environment, 4)
    assert "NVRX_GPUS_PER_NUMA" not in environment
    warning = capsys.readouterr().err
    assert "WARNING" in warning and "[0, 1, 0, 1]" in warning
    assert nvrx_numa.NVRX_NUMA_DOCUMENTATION in warning


def test_explicit_override_skips_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_probe(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Explicit configuration must not probe hardware")

    monkeypatch.setattr(nvrx_numa.shutil, "which", unexpected_probe)
    environment = {"NVRX_GPUS_PER_NUMA": "4"}
    nvrx_numa.configure_numa_binding(environment, 8)
    assert environment == {"NVRX_GPUS_PER_NUMA": "4"}


@pytest.mark.parametrize("missing_numactl", [True, False])
def test_detection_failure_warns_without_preventing_launch(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], missing_numactl: bool
) -> None:
    monkeypatch.setattr(
        nvrx_numa.shutil, "which", lambda *_args, **_kwargs: None if missing_numactl else "/usr/bin/numactl"
    )

    def timeout(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired("GPU topology probe", 30)

    monkeypatch.setattr(nvrx_numa.subprocess, "run", timeout)
    environment: dict[str, str] = {}
    nvrx_numa.configure_numa_binding(environment, 4)
    assert "NVRX_GPUS_PER_NUMA" not in environment
    warning = capsys.readouterr().err
    assert "WARNING" in warning and "Continuing without NVRX NUMA binding" in warning
    assert nvrx_numa.NVRX_NUMA_DOCUMENTATION in warning

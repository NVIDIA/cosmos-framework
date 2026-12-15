# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from cosmos3_serving.model import hardware


@pytest.mark.parametrize(
    ("v2", "v1", "affinity", "expected"),
    [
        ("1600000 100000", None, 224, (16, True)),
        ("190000 100000", None, 224, (2, True)),
        ("50000 100000", None, 224, (1, True)),
        ("3200000 100000", None, 8, (8, True)),
        ("max 100000", None, 224, (224, False)),
        (None, ("800000", "100000"), 224, (8, True)),
        (None, ("-1", "100000"), 224, (224, False)),
        (None, None, 12, (12, False)),
    ],
    ids=["v2", "v2-fraction", "v2-below-one", "v2-over-affinity", "v2-max", "v1",
         "v1-unlimited", "no-cgroup"],
)
def test_cpu_limit_reads_the_cgroup_quota(monkeypatch, tmp_path, v2, v1, affinity, expected):
    paths = {
        "_CGROUP_V2_CPU_MAX": (tmp_path / "cpu.max", v2),
        "_CGROUP_V1_CPU_QUOTA": (tmp_path / "cpu.cfs_quota_us", v1 and v1[0]),
        "_CGROUP_V1_CPU_PERIOD": (tmp_path / "cpu.cfs_period_us", v1 and v1[1]),
    }
    for attribute, (path, content) in paths.items():
        if content is not None:
            path.write_text(f"{content}\n")
        monkeypatch.setattr(hardware, attribute, str(path))
    monkeypatch.setattr(
        hardware.os, "sched_getaffinity", lambda _pid: set(range(affinity)), raising=False
    )
    assert hardware.cpu_limit() == expected


def test_host_sets_all_shared_values_in_its_init():
    devices = [hardware.GPUDeviceInfo("GPU", 100, 100, True, (10, 0))] * 2
    machine = hardware.Host(devices, 64)
    assert machine.unified is True
    assert machine.capability == (10, 0)
    assert machine.sm_version == "sm_100"
    assert machine.usable_total_gib == pytest.approx(70)
    assert machine.system_memory_gib == 64


@pytest.mark.parametrize(
    "devices",
    [
        [hardware.GPUDeviceInfo("a", 80), hardware.GPUDeviceInfo("b", 80)],
        [hardware.GPUDeviceInfo("a", 80), hardware.GPUDeviceInfo("a", 90)],
        [hardware.GPUDeviceInfo("a", 80, unified_memory=True), hardware.GPUDeviceInfo("a", 80)],
        [
            hardware.GPUDeviceInfo("a", 80, capability=(9, 0)),
            hardware.GPUDeviceInfo("a", 80, capability=(8, 9)),
        ],
    ],
)
def test_host_rejects_non_homogeneous_gpus(devices):
    with pytest.raises(ValueError, match="same model"):
        hardware.Host(devices, 64)


def test_host_requires_a_gpu():
    with pytest.raises(ValueError, match="at least one"):
        hardware.Host([], 64)


def _cuda_devices(monkeypatch, *uuids):
    torch = pytest.importorskip("torch")
    properties = [
        SimpleNamespace(
            name="GPU", total_memory=80 * 1024**3, is_integrated=0, uuid=uuid, major=9, minor=0
        )
        for uuid in uuids
    ]
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(properties))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties.__getitem__)
    monkeypatch.setattr(hardware, "system_memory_limit_gib", lambda: 480)


def test_discover_host_matches_nvml_memory_by_uuid(monkeypatch):
    _cuda_devices(monkeypatch, "first", "second")
    monkeypatch.setattr(
        hardware, "_nvml_free_bytes", lambda: {"second": 60 * 1024**3, "first": 81 * 1024**3}
    )
    machine = hardware.discover_host(measure_free_memory=True)
    assert [device.free_vram_gib for device in machine.devices] == [80, 60]


def test_discrete_free_memory_requires_nvml(monkeypatch):
    pynvml = pytest.importorskip("pynvml")
    _cuda_devices(monkeypatch, "first")

    def fail():
        raise pynvml.NVMLError(1)

    monkeypatch.setattr(hardware, "_nvml_free_bytes", fail)
    with pytest.raises(RuntimeError, match="NVML is required"):
        hardware.discover_host(measure_free_memory=True)


def _write(path: Path, size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(b"\0" * size)
    return path


def test_advises_only_files_worth_evicting(tmp_path, monkeypatch):
    big = _write(tmp_path / "blobs" / "shard", hardware._PAGE_CACHE_MIN_FILE_BYTES + 1)
    small = _write(tmp_path / "blobs" / "tokenizer.json", 1024)

    advised_paths = []
    real_fadvise = os.posix_fadvise

    def _record(fd, offset, length, advice):
        advised_paths.append(os.readlink(f"/proc/self/fd/{fd}"))
        return real_fadvise(fd, offset, length, advice)

    monkeypatch.setattr(hardware.os, "posix_fadvise", _record)

    advised = hardware.release_stale_page_cache(tmp_path)

    assert advised == 1
    assert advised_paths == [str(big)]
    assert str(small) not in advised_paths


def test_unreadable_files_do_not_stop_the_sweep(tmp_path, monkeypatch):
    _write(tmp_path / "a" / "shard", hardware._PAGE_CACHE_MIN_FILE_BYTES + 1)
    _write(tmp_path / "b" / "shard", hardware._PAGE_CACHE_MIN_FILE_BYTES + 1)

    real_open = Path.open
    calls = {"n": 0}

    def _flaky_open(path, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError("owned by another user")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _flaky_open)

    advised = hardware.release_stale_page_cache(tmp_path)

    assert advised == 1


def test_missing_directory_is_not_fatal(tmp_path):
    advised = hardware.release_stale_page_cache(tmp_path / "absent")

    assert advised == 0


_GH200_STATUS = "Node:      1\nStatus:    online\nAddress:   400000000000\nSize:      17c0000000\n"


def _fake_procfs(tmp_path, monkeypatch, gpus):
    for bdf, text in gpus.items():
        gpu = tmp_path / bdf
        gpu.mkdir()
        (gpu / "information").write_text("Model: test\n")
        if text is not None:
            (gpu / "numa_status").write_text(text)
    monkeypatch.setattr(hardware, "_NVIDIA_GPU_PROCFS", tmp_path)


@pytest.mark.parametrize(
    ("gpus", "expected"),
    [
        ({"0009:01:00.0": _GH200_STATUS}, True),
        ({"0000:6b:00.0": None}, False),
        ({"0009:01:00.0": "Node:      1\nStatus:    offline\n"}, False),
        ({"0000:01:00.0": "Node:      1\nStatus:    offline\n",
          "0000:02:00.0": _GH200_STATUS}, True),
    ],
    ids=["online", "no-status", "offline", "mixed"],
)
def test_discrete_host_pool_detection(tmp_path, monkeypatch, gpus, expected):
    monkeypatch.setattr(
        pytest.importorskip("torch").cuda, "get_device_properties",
        lambda _index: SimpleNamespace(is_integrated=False),
    )
    _fake_procfs(tmp_path, monkeypatch, gpus)

    assert hardware.gpu_memory_shares_host_pool() is expected


@pytest.mark.parametrize("unreadable_status", [False, True])
def test_unavailable_procfs_is_not_fatal(tmp_path, monkeypatch, unreadable_status):
    monkeypatch.setattr(
        pytest.importorskip("torch").cuda, "get_device_properties",
        lambda _index: SimpleNamespace(is_integrated=False),
    )
    if unreadable_status:
        _fake_procfs(tmp_path, monkeypatch, {"0000:6b:00.0": None})
        (tmp_path / "0000:6b:00.0" / "numa_status").mkdir()
    else:
        monkeypatch.setattr(hardware, "_NVIDIA_GPU_PROCFS", tmp_path / "absent")

    assert hardware.gpu_memory_shares_host_pool() is False


def test_integrated_part_still_qualifies(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pytest.importorskip("torch").cuda, "get_device_properties",
        lambda _index: SimpleNamespace(is_integrated=True),
    )
    monkeypatch.setattr(hardware, "_NVIDIA_GPU_PROCFS", tmp_path / "absent")

    assert hardware.gpu_memory_shares_host_pool() is True


def test_driver_probe_runs_when_torch_raises(tmp_path, monkeypatch):
    def _boom(_index):
        raise RuntimeError("Torch not compiled with CUDA enabled")

    monkeypatch.setattr(pytest.importorskip("torch").cuda, "get_device_properties", _boom)
    _fake_procfs(tmp_path, monkeypatch, {"0009:01:00.0": _GH200_STATUS})

    assert hardware.gpu_memory_shares_host_pool() is True

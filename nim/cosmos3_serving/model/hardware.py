# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import logging
import math
import os
from functools import cache
from pathlib import Path
from typing import NamedTuple

from .profile_contract import UNIFIED_MEMORY_GPU_MEMORY_UTILIZATION

logger = logging.getLogger(__name__)

_GIB = 1024**3


class GPUDeviceInfo(NamedTuple):
    name: str
    total_vram_gib: float
    free_vram_gib: float = 0.0
    unified_memory: bool = False
    capability: tuple[int, int] = (0, 0)


class Host:
    def __init__(self, devices, system_memory_gib: float):
        self.devices = tuple(devices)
        self.system_memory_gib = system_memory_gib
        if not self.devices:
            raise ValueError("Profile selection requires at least one visible GPU.")
        if self.system_memory_gib < 0:
            raise ValueError("System memory must not be negative.")

        first = self.devices[0]
        for device in self.devices[1:]:
            if (
                device.name != first.name
                or device.total_vram_gib != first.total_vram_gib
                or device.unified_memory != first.unified_memory
                or device.capability != first.capability
            ):
                raise ValueError("All visible GPUs must be the same model.")

        self.unified = first.unified_memory
        self.capability = first.capability
        major, minor = self.capability
        self.sm_version = f"sm_{major}{minor}"
        fraction = UNIFIED_MEMORY_GPU_MEMORY_UTILIZATION if self.unified else 1.0
        self.usable_total_gib = first.total_vram_gib * fraction


def _normalized_gpu_uuid(value: object) -> str:
    if isinstance(value, bytes):
        value = value.decode("ascii")
    return str(value).strip().lower().removeprefix("gpu-")


def _nvml_free_bytes() -> dict[str, int]:
    import pynvml

    pynvml.nvmlInit()
    try:
        result = {}
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            uuid = _normalized_gpu_uuid(pynvml.nvmlDeviceGetUUID(handle))
            result[uuid] = int(pynvml.nvmlDeviceGetMemoryInfo(handle).free)
        return result
    finally:
        pynvml.nvmlShutdown()


def _host_available_bytes() -> int:
    with open("/proc/meminfo", encoding="ascii") as meminfo:
        for line in meminfo:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise OSError("/proc/meminfo reports no MemAvailable field.")


def discover_host(*, measure_free_memory: bool = False) -> Host:
    import torch

    free_by_uuid = None
    nvml_error = None
    if measure_free_memory:
        import pynvml

        try:
            free_by_uuid = _nvml_free_bytes()
        except pynvml.NVMLError as exc:
            nvml_error = exc

    count = torch.cuda.device_count()
    properties = [torch.cuda.get_device_properties(index) for index in range(count)]
    if not properties:
        return Host((), system_memory_limit_gib())
    if not measure_free_memory:
        free_memory_gib = [0.0] * count
    elif getattr(properties[0], "is_integrated", 0):
        free_memory_gib = [_host_available_bytes() / _GIB] * count
    else:
        if free_by_uuid is None:
            raise RuntimeError(
                "NVML is required to measure free memory on discrete GPUs."
            ) from nvml_error
        free_memory_gib = []
        for index, device_properties in enumerate(properties):
            uuid = getattr(device_properties, "uuid", None)
            if uuid is None:
                raise RuntimeError(f"CUDA did not report a UUID for device {index}.")
            normalized_uuid = _normalized_gpu_uuid(uuid)
            if normalized_uuid not in free_by_uuid:
                raise RuntimeError(
                    f"NVML did not report CUDA device {index} UUID {uuid!s}."
                )
            free_memory_gib.append(free_by_uuid[normalized_uuid] / _GIB)

    devices = []
    for device_properties, free_gib in zip(properties, free_memory_gib):
        total_gib = device_properties.total_memory / _GIB
        devices.append(
            GPUDeviceInfo(
                name=device_properties.name,
                total_vram_gib=total_gib,
                free_vram_gib=min(free_gib, total_gib),
                unified_memory=bool(
                    getattr(device_properties, "is_integrated", 0)
                ),
                capability=(device_properties.major, device_properties.minor),
            )
        )
    return Host(devices, system_memory_limit_gib())


@cache
def current_host() -> Host:
    """This machine's GPUs, discovered once per process for config defaults."""
    return discover_host()


_NVIDIA_GPU_PROCFS = Path("/proc/driver/nvidia/gpus")


def gpu_memory_shares_host_pool() -> bool:
    import torch

    try:
        if getattr(torch.cuda.get_device_properties(0), "is_integrated", 0):
            return True
    except Exception:
        logger.debug("Could not read is_integrated; asking the driver.", exc_info=True)
    for status in _NVIDIA_GPU_PROCFS.glob("*/numa_status"):
        try:
            lines = status.read_text().splitlines()
        except OSError:
            continue
        if any(line.split() == ["Status:", "online"] for line in lines):
            return True
    return False


_PAGE_CACHE_MIN_FILE_BYTES = 100 * 1024**2


def release_stale_page_cache(root: Path) -> int:
    advised = 0
    for path in root.rglob("*"):
        try:
            if not path.is_file() or path.stat().st_size < _PAGE_CACHE_MIN_FILE_BYTES:
                continue
            with path.open("rb") as file:
                os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            advised += 1
        except OSError:
            continue
    return advised


_CGROUP_MEMORY_LIMIT_FILES = (
    "/sys/fs/cgroup/memory.max",
    "/sys/fs/cgroup/memory/memory.limit_in_bytes",
)


def system_memory_limit_gib() -> float:
    limits = []
    for path in _CGROUP_MEMORY_LIMIT_FILES:
        try:
            limit = int(Path(path).read_text(encoding="utf-8").strip())
            if 0 < limit < 1 << 60:
                limits.append(limit)
        except (OSError, ValueError):
            pass
    if limits:
        return min(limits) / _GIB
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / _GIB
    except (OSError, ValueError) as exc:
        raise RuntimeError("Could not determine the system-memory limit.") from exc


_CGROUP_V2_CPU_MAX = "/sys/fs/cgroup/cpu.max"
_CGROUP_V1_CPU_QUOTA = "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"
_CGROUP_V1_CPU_PERIOD = "/sys/fs/cgroup/cpu/cpu.cfs_period_us"


def _cgroup_cpu_quota() -> float | None:
    try:
        quota, period = Path(_CGROUP_V2_CPU_MAX).read_text(encoding="utf-8").split()
    except (OSError, ValueError):
        try:
            quota = Path(_CGROUP_V1_CPU_QUOTA).read_text(encoding="utf-8").strip()
            period = Path(_CGROUP_V1_CPU_PERIOD).read_text(encoding="utf-8").strip()
        except OSError:
            return None
    try:
        quota_us, period_us = int(quota), int(period)
    except ValueError:
        return None
    if quota_us <= 0 or period_us <= 0:
        return None
    return quota_us / period_us


def cpu_limit() -> tuple[int, bool]:
    """Return the CPUs this process may use and whether a cgroup quota caps them."""
    cpus = len(os.sched_getaffinity(0))
    quota = _cgroup_cpu_quota()
    if quota is None:
        return cpus, False
    return max(1, min(cpus, math.ceil(quota))), True


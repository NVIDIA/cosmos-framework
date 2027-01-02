# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Host-memory headroom of this process and its job cgroup: the ONE reader behind every host-memory log line.

A colocated online job runs every actor inside one Slurm job cgroup (``ConstrainRAMSpace=yes``):
the number that decides whether the kernel kills an actor is the cgroup's usage against its limit,
which counts anonymous memory AND the page cache, not this process's resident set alone. This module
reads both from ``/proc`` and ``/sys/fs/cgroup`` (v2, then the v1 memory controller) and falls back
to ``/proc/meminfo`` when no cgroup limit is readable. Everything is best-effort: a missing file
yields ``None`` for that field and never raises, so a save path can log it unconditionally.

Every host-memory diagnostic in posttrain goes through :func:`host_memory` / :func:`log_host_memory`
and is formatted by :meth:`HostMemory.format`: the checkpoint manager's save and finalize lines, the
LLM trainer's pre-gather line and its consolidated-resume lines. Keeping one reader, one return type
and one formatting path is what makes those series comparable; no other module reads ``/proc`` for
memory figures.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from cosmos_framework.posttrain.utils.log import logger

_GIB = float(2**30)


@dataclass(frozen=True)
class HostMemory:
    """One reading; every field is GiB, ``None`` when its source was unreadable or unlimited."""

    rss_gib: float | None
    cgroup_used_gib: float | None
    cgroup_limit_gib: float | None
    cgroup_source: str | None
    mem_total_gib: float | None
    mem_available_gib: float | None

    def format(self) -> str:
        """Compact ``key=value`` line for a log record."""
        parts = [f"rss={_fmt(self.rss_gib)}GiB"]
        if self.cgroup_used_gib is not None:
            limit = f"/{_fmt(self.cgroup_limit_gib)}GiB" if self.cgroup_limit_gib is not None else "GiB/unlimited"
            pct = f" ({100.0 * self.cgroup_used_gib / self.cgroup_limit_gib:.1f}%)" if self.cgroup_limit_gib else ""
            parts.append(f"cgroup({self.cgroup_source})={_fmt(self.cgroup_used_gib)}{limit}{pct}")
        if self.mem_total_gib is not None:
            parts.append(f"node_available={_fmt(self.mem_available_gib)}/{_fmt(self.mem_total_gib)}GiB")
        return " ".join(parts)


def _fmt(value: float | None) -> str:
    return "?" if value is None else f"{value:.1f}"


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="ascii", errors="replace") as handle:
            return handle.read()
    except OSError:
        return None


def _read_bytes_value(path: str) -> int | None:
    """A single integer byte count; ``None`` when unreadable, non-numeric, or unlimited."""
    text = _read_text(path)
    if text is None:
        return None
    token = text.strip().split()[0] if text.strip() else ""
    if token in ("", "max"):
        return None
    try:
        value = int(token)
    except ValueError:
        return None
    # cgroup v1 reports "no limit" as a very large number (PAGE_COUNTER_MAX * PAGE_SIZE).
    if value >= 2**60:
        return None
    return value


def _meminfo_bytes(text: str, key: str) -> int | None:
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        if name.strip() == key:
            try:
                return int(rest.split()[0]) * 1024
            except (IndexError, ValueError):
                return None
    return None


def _cgroup_paths(proc_root: str) -> tuple[str | None, str | None]:
    """``(v2 path, v1 memory-controller path)`` of this process from ``/proc/self/cgroup``."""
    text = _read_text(os.path.join(proc_root, "self", "cgroup"))
    if text is None:
        return None, None
    v2_path: str | None = None
    v1_path: str | None = None
    for line in text.splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        hierarchy, controllers, path = fields
        if hierarchy == "0" and controllers == "":
            v2_path = path
        elif "memory" in controllers.split(","):
            v1_path = path
    return v2_path, v1_path


def allocated_memory_bytes(proc_root: str = "/proc", cgroup_root: str = "/sys/fs/cgroup") -> int:
    """Effective node allocation, independent of current usage and page cache."""

    def slurm(name: str) -> int:
        try:
            return max(0, int(os.environ.get(name, "0")))
        except ValueError:
            return 0

    mib = slurm("SLURM_MEM_PER_NODE") or slurm("SLURM_MEM_PER_CPU") * slurm("SLURM_CPUS_ON_NODE")
    limits = [mib << 20]
    total = _meminfo_bytes(_read_text(os.path.join(proc_root, "meminfo")) or "", "MemTotal")
    if total is None:
        try:
            total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError):
            total = 0
    limits.append(total)

    # Slurm can leave a task or step unlimited while enforcing the allocation at the job ancestor.
    v2, v1 = _cgroup_paths(proc_root)
    root = Path(cgroup_root)
    for path, mount, filename in (
        (v2, root, "memory.max"),
        (v1, root / "memory", "memory.limit_in_bytes"),
    ):
        relative = Path(os.path.normpath(path or "/").lstrip("/"))
        for directory in (relative, *relative.parents):
            limit = _read_bytes_value(str(mount / directory / filename))
            if limit is not None:
                limits.append(limit)
    return min((value for value in limits if value > 0), default=0)


def _cgroup_memory(proc_root: str, cgroup_root: str) -> tuple[int | None, int | None, str | None]:
    """``(used, limit, source)`` for the innermost cgroup that exposes memory accounting."""
    v2_path, v1_path = _cgroup_paths(proc_root)
    if v2_path is not None:
        base = os.path.join(cgroup_root, v2_path.lstrip("/"))
        used = _read_bytes_value(os.path.join(base, "memory.current"))
        if used is not None:
            return used, _read_bytes_value(os.path.join(base, "memory.max")), "v2"
    if v1_path is not None:
        base = os.path.join(cgroup_root, "memory", v1_path.lstrip("/"))
        used = _read_bytes_value(os.path.join(base, "memory.usage_in_bytes"))
        if used is not None:
            return used, _read_bytes_value(os.path.join(base, "memory.limit_in_bytes")), "v1"
    return None, None, None


def host_memory(proc_root: str = "/proc", cgroup_root: str = "/sys/fs/cgroup") -> HostMemory:
    """Read this process's RSS, its cgroup's memory usage/limit, and the node's meminfo.

    ``proc_root`` and ``cgroup_root`` exist so a test can point the reader at a fixture tree; the
    defaults are the live kernel interfaces. Never raises: unreadable sources become ``None``.
    """
    status = _read_text(os.path.join(proc_root, "self", "status"))
    rss = _meminfo_bytes(status, "VmRSS") if status is not None else None
    used, limit, source = _cgroup_memory(proc_root, cgroup_root)
    meminfo = _read_text(os.path.join(proc_root, "meminfo"))
    total = _meminfo_bytes(meminfo, "MemTotal") if meminfo is not None else None
    available = _meminfo_bytes(meminfo, "MemAvailable") if meminfo is not None else None

    def gib(value: int | None) -> float | None:
        return value / _GIB if value is not None else None

    return HostMemory(
        rss_gib=gib(rss),
        cgroup_used_gib=gib(used),
        cgroup_limit_gib=gib(limit),
        cgroup_source=source,
        mem_total_gib=gib(total),
        mem_available_gib=gib(available),
    )


def log_host_memory(context: str, *, level: int = logging.INFO) -> HostMemory:
    """Log one ``host memory`` reading tagged with ``context`` and return it."""
    reading = host_memory()
    logger.log(level, f"host memory [{context}] {reading.format()}")
    return reading

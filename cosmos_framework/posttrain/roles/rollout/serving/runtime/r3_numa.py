# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Thread-local placement for the R3 scheduler's CPU block pool and busy loop."""

from __future__ import annotations

import ctypes
import logging
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

_LOG = logging.getLogger(__name__)
_NODE_ROOT = Path("/sys/devices/system/node")
_THREAD_STATUS = Path("/proc/thread-self/status")
_MPOL_DEFAULT = 0
_MPOL_BIND = 2


def _indices(ranges: str) -> set[int]:
    if not ranges.strip():  # A memory-only NUMA node has an empty cpulist.
        return set()
    indices = set()
    for item in ranges.strip().split(","):
        start, _, end = item.partition("-")
        indices.update(range(int(start), int(end or start) + 1))
    return indices


def _placement(allowed: set[int], bound_nodes: set[int] | None = None) -> tuple[int, set[int]]:
    """Use the node with most allowed CPUs that can also allocate memory for this thread."""
    status = _THREAD_STATUS.read_text()
    mems = next((line.split(":", 1)[1] for line in status.splitlines() if line.startswith("Mems_allowed_list:")), "")
    eligible = _indices(mems)
    if bound_nodes is not None:
        eligible.intersection_update(bound_nodes)
    choices = []
    for node in sorted(eligible):
        cpus = allowed & _indices((_NODE_ROOT / f"node{node}" / "cpulist").read_text())
        if cpus:
            choices.append((node, cpus))
    if not choices:
        raise OSError("No NUMA node permits both CPU and memory access")
    # With equal CPU budgets, retain the current CPU to avoid a gratuitous migration.
    current_cpu = ctypes.CDLL(None).sched_getcpu()
    return max(choices, key=lambda choice: (len(choice[1]), current_cpu in choice[1]))


def _check(result: int, operation: str) -> None:
    if result != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"{operation}: {os.strerror(err)}")


def _place_block_pool(cleanup: ExitStack) -> tuple[int, set[int], int]:
    numa = ctypes.CDLL("libnuma.so.1", use_errno=True)
    # Use the kernel's mask width, including offline nodes. Preserve the whole
    # launcher mask, even the nodes without any of this task's allowed CPUs.
    possible = numa.numa_num_possible_nodes()
    if possible <= 0:
        raise OSError("Cannot determine NUMA node mask size")
    word_bits = 8 * ctypes.sizeof(ctypes.c_ulong)
    words = (possible + word_bits - 1) // word_bits
    mask_type = ctypes.c_ulong * words
    original_mask = mask_type()
    mode = ctypes.c_int()
    width = ctypes.c_ulong(words * word_bits)
    _check(numa.get_mempolicy(ctypes.byref(mode), original_mask, width, None, 0), "get_mempolicy")
    # Compare the entire mode: flags such as MPOL_F_RELATIVE_NODES change
    # the interpretation of the mask and cannot safely be treated as plain BIND.
    if mode.value not in (_MPOL_DEFAULT, _MPOL_BIND):
        raise OSError(f"Unsupported NUMA memory policy {mode.value}")
    bound_nodes = None
    if mode.value == _MPOL_BIND:
        bound_nodes = {i for i in range(possible) if original_mask[i // word_bits] & (1 << (i % word_bits))}

    original = os.sched_getaffinity(0)
    node, cpus = _placement(original, bound_nodes)
    if node >= possible:
        raise OSError(f"NUMA node {node} exceeds the kernel mask size")
    mask = mask_type()
    mask[node // word_bits] = 1 << (node % word_bits)
    os.sched_setaffinity(0, cpus)
    cleanup.callback(os.sched_setaffinity, 0, original)
    # Linux set_mempolicy subtracts one from maxnode before reading the
    # mask. Include the final bit of the last word (also for restoration).
    maxnode = ctypes.c_ulong(width.value + 1)
    _check(numa.set_mempolicy(_MPOL_BIND, mask, maxnode), "set_mempolicy")

    def restore() -> None:
        if mode.value == _MPOL_DEFAULT:
            result = numa.set_mempolicy(_MPOL_DEFAULT, None, 0)
        else:
            result = numa.set_mempolicy(mode.value, original_mask, maxnode)
        _check(result, "restore set_mempolicy")

    cleanup.callback(restore)
    return node, cpus, mode.value


@contextmanager
def local_block_pool() -> Iterator[set[int] | None]:
    """Bind only during allocation. Restore before EngineCore starts its I/O threads."""
    with ExitStack() as cleanup:
        try:
            node, cpus, mode = _place_block_pool(cleanup)
        except (AttributeError, OSError, ValueError) as exc:
            # A failed restore must propagate: launching other threads in that
            # state would leak the temporary policy to their descendants.
            cleanup.close()
            _LOG.warning("R3 NUMA placement unavailable, retaining launcher policy: %s", exc)
            yield None
            return
        print(f"R3 block pool allocation on NUMA node {node}, CPUs {sorted(cpus)}, prior policy {mode}", flush=True)
        yield cpus


@contextmanager
def scheduler_affinity(cpus: set[int]) -> Iterator[None]:
    """Pin the EngineCore loop after worker creation, leaving the memory policy unchanged."""
    try:
        original = os.sched_getaffinity(0)
        target = original & cpus
        if not target:
            raise OSError("Scheduler no longer has CPUs on the block pool's NUMA node")
        os.sched_setaffinity(0, target)
    except OSError as exc:
        _LOG.warning("R3 scheduler affinity unavailable, retaining launcher policy: %s", exc)
        yield
        return
    try:
        print(f"R3 scheduler thread bound to CPUs {sorted(target)}", flush=True)
        yield
    finally:
        os.sched_setaffinity(0, original)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Optional per-rank observation for a synchronous, staged Agent update."""

from __future__ import annotations

import math
import os
import socket
import sys
import tempfile
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter
from typing import Any

_ACTIVE: ContextVar[Update | None] = ContextVar("agent_update_observer", default=None)
_LOOKUPS: Any = None


def install_triton_meter() -> None:
    """Observe file lookups from the actor and its Inductor subprocesses without sharing caches."""
    global _LOOKUPS
    if _LOOKUPS is not None or os.getenv("TRITON_CACHE_MANAGER"):
        return
    try:
        import triton
        from triton import knobs

        if not triton.__version__.startswith("3.7.") or knobs.cache.manager_class is not None:
            return
        root = os.environ.get("POSTTRAIN_NODE_CACHE_ROOT", "/var/tmp")
        _LOOKUPS = tempfile.NamedTemporaryFile(dir=root, prefix="pt-lookups-")
    except (ImportError, AttributeError, OSError):
        return
    os.environ["POSTTRAIN_TRITON_LOOKUPS"] = _LOOKUPS.name
    os.environ["TRITON_CACHE_MANAGER"] = (
        "cosmos_framework.posttrain.integrations.framework_trainer.triton_meter:ObservedFileCache"
    )


def _triton_events() -> Counter[str] | None:
    if _LOOKUPS is None:
        return None
    try:
        raw = Path(_LOOKUPS.name).read_bytes()
    except OSError:
        return None
    return Counter(hit=raw.count(b"H"), miss=raw.count(b"M"), bypass=raw.count(b"B"))


def _cache_snapshot() -> dict[str, Counter[str] | None]:
    # Reading sys.modules avoids triggering lazy compiler initialization in measured code.
    counters = getattr(sys.modules.get("torch._dynamo.utils"), "counters", None)
    stats: dict[str, Counter[str] | None] = {"triton": _triton_events(), "fxgraph": None, "aotautograd": None}
    if counters is not None:
        for name, category, prefix in (
            ("fxgraph", "inductor", "fxgraph_cache_"),
            ("aotautograd", "aot_autograd", "autograd_cache_"),
        ):
            bucket = counters.get(category, {})
            keys = ["hit", "miss", "bypass"] + (["guard_miss"] if category == "aot_autograd" else [])
            stats[name] = Counter({k: int(bucket.get(prefix + k, 0)) for k in keys})
    return stats


def vision_flops(config: Any, frames: list[list[int]]) -> int:
    """One vision forward. Image placeholders already contribute decoder work."""
    d = config.hidden_size
    embed = config.in_channels * config.temporal_patch_size * config.patch_size**2
    merge = config.spatial_merge_size**2
    total = 0
    for t, h, w in frames:
        n = h * w
        if n % merge:
            raise ValueError("Image patch count is not divisible by the merge area")
        total += t * (
            2 * embed * d * n
            + config.depth * (2 * (4 * d**2 + 2 * d * config.intermediate_size) * n + 4 * d * n**2)
            + 2 * (n // merge) * (merge * d) * (merge * d + config.out_hidden_size)
        )
    return total


def _compile_intervals() -> tuple[float, ...] | None:
    times = getattr(sys.modules.get("torch._dynamo.utils"), "compilation_time_metrics", None)
    return None if times is None else tuple(times.get("_compile.compile_inner", ()))


def cache_delta(
    before: dict[str, Counter[str] | None], after: dict[str, Counter[str] | None]
) -> dict[str, dict[str, int] | None]:
    result = {}
    for key, end in after.items():
        start = before.get(key)
        if end is None or start is None or any(end[k] < start[k] for k in start):
            result[key] = None
        else:
            result[key] = {k: end[k] - start[k] for k in end}
    return result


@contextmanager
def observe(update: Update | None) -> Iterator[None]:
    token = _ACTIVE.set(update)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def active() -> Update | None:
    return _ACTIVE.get()


@contextmanager
def phase(name: str) -> Iterator[None]:
    """Inclusive host time. Background reads may overlap model execution."""
    update = active()
    if update is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        if name in ("data_read", "packing"):
            name = f"{update.stage}_{name}"
        update.add(name, perf_counter() - start)


class Update:
    """One actor, one update. The controller fetches observations after the final train RPC."""

    def __init__(self, step: int) -> None:
        import torch
        import torch.distributed as dist

        self.step = step
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.cuda = torch.cuda.is_available()
        self.device = torch.cuda.get_device_name() if self.cuda else "cpu"
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        self._memory = torch.cuda.memory_stats() if self.cuda else {}
        self._initial = _cache_snapshot()
        self._policy = None
        self._opt = None
        self.phases: dict[str, float] = {}
        self.optimizer_s: float | None = None
        self.compile_s: float | None = None
        self.calls: int | None = None
        self.work = 0
        self.positions = 0
        self.input_tokens = 0
        self.work_known = True
        self.stage = "reference"
        self.started = perf_counter()

    def add(self, name: str, elapsed: float) -> None:
        self.phases[name] = self.phases.get(name, 0.0) + elapsed

    def record_work(self, net: Any, lengths: list[int], scored: int, grid: Any) -> None:
        from cosmos_framework.posttrain.model.decoder_layout import DecoderLayout

        self.input_tokens += sum(lengths)
        self.positions += scored
        config = getattr(net, "config", None)
        # Only the recorded MoE builder installs this geometry. Other policies have no qualified FLOP model.
        if config is None or not hasattr(net, "_recorded_route_shape"):
            self.work_known = False
            return
        text = config.text_config
        self.work += DecoderLayout.from_config(text).forward_flops(text, lengths, scored)
        if grid is not None:
            self.work += vision_flops(config.vision_config, grid.tolist())

    def begin_policy(self) -> None:
        self._policy = _cache_snapshot()
        self.stage = "policy"

    @contextmanager
    def optimizer(self) -> Iterator[None]:
        """Isolate the actual optimizer action, including its rank-converged wait."""
        import torch

        self._opt = _cache_snapshot()
        if self.cuda:
            with phase("pre_optimizer_wait"):
                torch.cuda.synchronize()
        before = _compile_intervals()
        started = perf_counter()
        yield
        if self.cuda:
            torch.cuda.synchronize()
        self.optimizer_s = perf_counter() - started
        self.add("optimizer", self.optimizer_s)
        if "optimizer_action" in self.phases:
            self.add("optimizer_wait", self.optimizer_s - self.phases["optimizer_action"])
        after = _compile_intervals()
        if before is not None and after is not None and after[: len(before)] == before:
            new = after[len(before) :]
            total = math.fsum(new)
            if all(t >= 0 for t in new) and 0 <= total <= self.optimizer_s:
                self.calls = len(new)
                self.compile_s = total

    def finish(self) -> dict[str, Any]:
        import torch

        wall = perf_counter() - self.started
        after = _cache_snapshot()
        memory = torch.cuda.memory_stats() if self.cuda else {}

        def memory_delta(name: str) -> int | None:
            return memory[name] - self._memory[name] if name in memory and name in self._memory else None

        def seconds(key: str) -> float | None:
            return float(os.environ[key]) if key in os.environ else None

        phase_cache = {}
        if self._policy is not None and self._opt is not None:
            phase_cache = {
                "reference": cache_delta(self._initial, self._policy),
                "policy": cache_delta(self._policy, self._opt),
                "optimizer": cache_delta(self._opt, after),
            }
        return {
            "rank": self.rank,
            "step": self.step,
            "host": socket.gethostname(),
            "device": self.device,
            "window_s": wall,
            "phases_s": dict(self.phases),
            "optimizer_s": self.optimizer_s,
            "optimizer_compile_inner_s": self.compile_s,
            "optimizer_compile_calls": self.calls,
            "peak_allocated_bytes": memory.get("allocated_bytes.all.peak"),
            "peak_reserved_bytes": memory.get("reserved_bytes.all.peak"),
            "oom_count": memory_delta("num_ooms"),
            "alloc_retries": memory_delta("num_alloc_retries"),
            "input_tokens": self.input_tokens,
            "scored_tokens": self.positions,
            "forward_flops": self.work if self.work_known else None,
            "cache": cache_delta(self._initial, after),
            "cache_by_phase": phase_cache,
            "cache_setup": {
                "node_s": seconds("POSTTRAIN_CACHE_NODE_S"),
                "init_s": seconds("POSTTRAIN_CACHE_INIT_S"),
                "restore_s": seconds("POSTTRAIN_CACHE_RESTORE_S"),
                "filesystem": os.getenv("POSTTRAIN_CACHE_FS"),
                "paths": {
                    k: os.getenv(k)
                    for k in (
                        "TORCHINDUCTOR_CACHE_DIR",
                        "TRITON_CACHE_DIR",
                        "TRITON_HOME",
                        "CUDA_CACHE_PATH",
                        "PYTORCH_KERNEL_CACHE_PATH",
                        "TORCH_EXTENSIONS_DIR",
                        "NUMBA_CACHE_DIR",
                        "VLLM_CACHE_ROOT",
                        "FLASHINFER_WORKSPACE_BASE",
                    )
                },
                "compile_threads": getattr(sys.modules.get("torch._inductor.config"), "compile_threads", None),
            },
        }

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Bounded CPU read-ahead for immutable recorded policy packs in a staged reference window."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import torch

from cosmos_framework.posttrain.algorithm.primitives.reference_window import ReferenceLogprobWindow
from cosmos_framework.posttrain.integrations.framework_trainer import performance
from cosmos_framework.posttrain.schema.trajectory import RecordedSegment, Trajectory

PackKey = tuple[tuple[str, RecordedSegment], ...]
Prepared = tuple[list[torch.Tensor], dict[str, Any], torch.Tensor]
Load = Callable[[PackKey], Prepared]


def _load(
    loader: Load,
    key: PackKey,
    *,
    first: bool = False,
    route_shape: tuple[int, int] | None = None,
    counts: dict[str, int] | None = None,
) -> Prepared:
    # No CUDA tensors, collectives, trainer state or mutable trajectory annotations in the worker.
    with torch.no_grad(), torch.device("cpu"):
        if first and len(key) == 2:
            from cosmos_framework.posttrain.data.packer.first_routes import first_pack

            with first_pack(route_shape, counts):
                return loader(key)
        return loader(key)


def _read_ahead(loader: Load, key: PackKey, update: performance.Update | None) -> Prepared:
    # Propagate only the measurement scope. The background worker owns no CUDA context.
    with performance.observe(update):
        return _load(loader, key)


class PrefetchWindow(ReferenceLogprobWindow):
    """Consume the original score slots in order and keep at most one CPU pack ahead."""

    _load_cpu: Load
    _parallel_first_routes: bool
    _first_pack: bool

    def __init__(
        self, score: Callable[[list[Trajectory]], torch.Tensor], load: Load, *, parallel_first_routes: bool = False
    ) -> None:
        super().__init__(score)
        self._load_cpu = load
        self._parallel_first_routes = parallel_first_routes
        self.route_counts = {"attempts": 0, "hits": 0}
        self._first_pack = False
        self._pool: ThreadPoolExecutor | None = None
        self._pending: Future[Prepared] | None = None

    def begin(self) -> None:
        super().begin()
        self._first_pack = True

    def _close(self) -> None:
        self._pending = None
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def clear(self) -> None:
        # The trainer calls clear on abort and finish. Never reuse data after a failed window.
        self._close()
        super().clear()

    def take_inputs(
        self, batch: list[Trajectory], *, route_shape: tuple[int, int] | None = None
    ) -> tuple[Prepared, torch.Tensor | None]:
        """Only called inside the original policy RPC's rank-converged input preflight."""
        try:
            key = self._slots[0][0] if self._slots else ()
            # Checks row order, recording digest, exclusions, weight version and replay phase.
            reference = super().take(batch)
            if self._pending is None:
                # Deliberately synchronous. Neither the reference pass nor the handoff reads any policy data.
                data = _load(
                    self._load_cpu,
                    key,
                    first=self._parallel_first_routes and self._first_pack,
                    route_shape=route_shape,
                    counts=self.route_counts,
                )
                self._first_pack = False
            else:
                with performance.phase("prefetch_wait"):
                    data = self._pending.result()
                self._pending = None

            if self._slots:
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recorded-policy")
                self._pending = self._pool.submit(_read_ahead, self._load_cpu, self._slots[0][0], performance.active())
            else:
                # Join inside the last policy RPC, before returning its input and before optimizer timing.
                self._close()
            return data, reference
        except BaseException:
            self.clear()
            raise

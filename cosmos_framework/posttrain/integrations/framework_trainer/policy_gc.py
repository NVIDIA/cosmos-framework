# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Control Python cyclic GC inside individual framework policy RPCs."""

from __future__ import annotations

import gc
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cosmos_framework.posttrain.integrations.framework_trainer.trainer import FrameworkTrainer

_lock = threading.Lock()
_current: ContextVar[_Scope | None] = ContextVar("policy_rpc_gc", default=None)


class _Scope:
    index: int
    count: int
    enabled: bool

    def __init__(self, index: int, count: int) -> None:
        self.index, self.count = index, count
        self.enabled = gc.isenabled()

    def enter(self) -> None:
        gc.disable()

    def restore(self) -> None:
        if self.enabled:
            gc.enable()
        else:
            gc.disable()

    def close(self, failed: bool) -> None:
        # The first collection drains cycles inherited from setup and reference.
        # Middle batches bound the lifetime of new cycles at lower cost.
        generation = 2 if failed or self.index in (1, self.count) else (1 if self.index in (5, 9) else 0)
        try:
            gc.collect(generation)
        finally:
            self.restore()


@contextmanager
def original_optimizer_gc() -> Iterator[None]:
    """Preserve the original optimizer action, including Dynamo's own GC behavior."""
    active = _current.get()
    if active is None:
        yield
        return
    gc.collect(1)
    active.restore()
    try:
        yield
    finally:
        active.enter()


@contextmanager
def policy_rpc(trainer: FrameworkTrainer) -> Iterator[None]:
    """Cover exactly one framework train RPC. Do not suppress GC across RPC boundaries."""
    if not _lock.acquire(blocking=False):
        raise RuntimeError("Concurrent policy train calls in the same actor")
    try:
        index, count = trainer._accum + 1, trainer.grad_accum
        active = _Scope(index, count)
        token = _current.set(active)
        failed = True
        try:
            active.enter()
            yield
            failed = bool(getattr(trainer, "_skip_remaining", 0))
        finally:
            original = sys.exc_info()[1]
            try:
                active.close(failed)
            except BaseException as cleanup:
                if original is None:
                    raise
                original.add_note(f"GC boundary cleanup failed: {cleanup!r}")
            finally:
                _current.reset(token)
    finally:
        _lock.release()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Periodic GC in isolated policy processes, after completed online training cycles."""

from __future__ import annotations

import time

from cosmos_framework.posttrain.control.lifecycle import WorkerGroupGate
from cosmos_framework.posttrain.utils.log import logger
from cosmos_framework.posttrain.workers.worker_group import WorkerGroup


class ManualGC(WorkerGroupGate):
    """Keep automatic GC during warm-up, then collect only on isolated policy workers.

    The local backend shares one process with the driver/rollout and keeps its GC unchanged.
    Warm-up counts completed cycles in this process lifetime, including after a resume.
    """

    def __init__(self, policy: WorkerGroup, every: int, warm_up: int, generation: int) -> None:
        super().__init__(policy)
        self.every: int = every
        self.warm_up: int = warm_up
        self.generation: int = generation
        self.completed: int = 0
        self.active: bool = False

    def on_start(self) -> None:
        if self.every and self.worker.supports_manual_gc and self.warm_up == 0:
            self._collect(0)

    def _collect(self, step: int) -> float:
        started = time.monotonic()
        if not self.active:
            # Mark active before dispatch so partial startup failures still restore surviving actors.
            self.active = True
            self.worker.set_manual_gc(True, self.generation).result()
            logger.info(f"manual_gc enabled worker={self.worker.name} warm_up={self.warm_up} every={self.every}")
        else:
            self.worker.collect_garbage(self.generation).result()
        elapsed = time.monotonic() - started
        logger.info(f"manual_gc step={step} generation={self.generation} elapsed_s={elapsed:.6f}")
        return elapsed

    def on_cycle_end(self, step: int) -> dict[str, float]:
        elapsed = 0.0
        if self.every and self.worker.supports_manual_gc:
            self.completed += 1
            if self.completed >= self.warm_up and (self.completed - self.warm_up) % self.every == 0:
                elapsed = self._collect(step)
        return {"timer/manual_gc_s": elapsed}

    def on_end(self) -> None:
        if self.active:
            self.worker.set_manual_gc(False, self.generation).result()

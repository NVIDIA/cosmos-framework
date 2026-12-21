# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A framework checkpointer whose background writes finish only when the test says so.

Wrapped in a `FrameworkCheckpointStore`, it makes the posttrain manager take the asynchronous route on CPU: `save`
returns with the shards "in flight" and the control tail (`trainer.pt`, the pointer) deferred until `commit_pending`
(or `wait_for_async_save`, which the manager's commit calls) delivers the receipt. Shared by the store tests and the
PPO multi-role coordinator test; it is a test fixture, not production code.
"""

from __future__ import annotations

from pathlib import Path

from cosmos_framework.checkpoint.dcp import SaveDone
from cosmos_framework.posttrain.checkpoint.store_framework import FrameworkCheckpointStore


class BackgroundCheckpointer:
    """A checkpointer whose component saves finish only when the test says so (``complete``)."""

    def __init__(self, root: Path, *, fail: bool = False) -> None:
        from cosmos_framework.checkpoint.dcp import AsyncMode

        del root  # the real write goes to the location the manager names; the root is the test's own bookkeeping
        self.async_mode = AsyncMode.ASYNC_WITH_PINNED_MEM
        self.on_save_complete = None
        self.pending: tuple[str, dict] | None = None
        self.finished = False
        self.fail = fail
        self.deferred_save_failure = None  # the framework parks a failed receipt here instead of delivering it
        self.finalized = False
        self._sync = FrameworkCheckpointStore(project="p", group="g", name="n").checkpointer  # does the real write

    def save_components(
        self, location: str, components: dict, *, iteration: int, update_latest: bool, pickled_components
    ) -> None:
        assert self.pending is None, "the framework drains the previous save before accepting another"
        self.pending = (location, {name: state for name, state in components.items()})
        self.finished = False
        self.iteration = iteration

    def complete(self) -> None:
        self.finished = True

    def _deliver(self) -> None:
        assert self.pending is not None
        location, components = self.pending
        if not self.fail:
            self._sync.save_components(
                location, components, iteration=self.iteration, update_latest=False, pickled_components=()
            )
        self.pending = None
        if self.on_save_complete is not None:
            self.on_save_complete(SaveDone(self.iteration, 0.0, not self.fail))

    def poll_async_save(self) -> None:
        if self.pending is None or not self.finished:
            return
        if self.fail:
            self.deferred_save_failure = SaveDone(self.iteration, 0.0, False)
            return
        self._deliver()

    def wait_for_async_save(self) -> None:
        if self.pending is None:
            return
        fail = self.fail
        self._deliver()
        self.deferred_save_failure = None
        if fail:
            raise RuntimeError("Previous checkpoint save failed. Exiting...")

    def completed_components(self, location: str):
        return self._sync.completed_components(location)

    def finalize(self) -> None:
        self.finalized = True

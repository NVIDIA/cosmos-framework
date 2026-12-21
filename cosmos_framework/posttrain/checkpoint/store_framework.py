# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The local primary checkpoint store whose DCP writes go through the cosmos_framework checkpointer.

posttrain's checkpoint transaction is layered: the controller decides when and what to save, ``CheckpointManager``
owns formats, publication, retention and the control files (``trainer.pt``, ``data.pt``, ``latest_checkpoint.txt``),
and a :class:`CheckpointStore` turns components into bytes. This store replaces only that last layer for the embedded
framework trainer backend (``rl.trainer_backend="framework"``): the sharded components are written by the framework's
``DistributedCheckpointer.save_components`` -- its DCP save planner (shards deduplicated to the lowest rank, plans
cached across saves), its saving and completion markers, and with ``rl.save_async`` its background writer (pinned
host-memory staging, one writer process per rank) -- while everything above, including which directory is "latest"
and when, stays posttrain's. Reads stay the framework's DCP reader with the expert-layout planner, exactly as the
local store already reads. The object-store primary store already writes and reads through the framework's S3
storage layer and is unchanged.

Asynchronous writes change *when* the transaction can commit, not what it commits: the manager defers its control
tail (control files, pointer, retention, upload) until every rank's background write has reported, and polls for that
from the trainer's microbatch path (:meth:`CheckpointManager.poll_async`), where all ranks are converged.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from cosmos_framework.posttrain.checkpoint.store import LocalCheckpointStore

if TYPE_CHECKING:
    from cosmos_framework.checkpoint.dcp import DistributedCheckpointer, SaveDone


def _process_group_initialized() -> bool:
    import torch.distributed as dist

    return dist.is_initialized()


_ITERATION_IN_NAME = re.compile(r"iter_(\d+)")


def _framework_location(iter_hint: str) -> str:
    """The location handed to the framework: a complete path, so the framework never prefixes its own ``save_dirname``.

    posttrain resolves its directories relative to the process (a relative output root is legal) and
    writes its control files at that path; the framework reads a relative location as a name under ``save_dirname``.
    Normalizing once here keeps both sides on one directory.
    """
    if iter_hint.startswith("s3://"):
        return iter_hint
    return os.path.abspath(iter_hint)


def _iteration_label(iter_hint: str) -> int:
    """The iteration a save's receipt is labelled with: the ``iter_N`` segment of the location's name, wherever it sits.

    posttrain's own locations end in ``iter_N``; its staging directories wrap the name
    (``.iter_N.external-copy-<uuid>.staging``) and must be accepted too -- the label only tags the receipt, posttrain
    never reads it back. A location without an iteration segment is labelled 0.
    """
    match = _ITERATION_IN_NAME.search(os.path.basename(iter_hint.rstrip("/")))
    return int(match.group(1)) if match else 0


def build_framework_checkpointer(
    *, project: str, group: str, name: str, save_async: bool = False
) -> DistributedCheckpointer:
    """A framework checkpointer for component-level writes under posttrain's own directories.

    The job identity only labels the checkpointer: every write names a complete location and never asks the
    framework to move a pointer, so the framework's own ``save_dirname`` is not written to. ``save_async`` turns on
    the framework's background writer, which needs the trainer ranks' process group (it spawns one writer process per
    rank and a store on rank 0); a process without one -- a controller that only resolves paths -- writes synchronously.
    """
    from cosmos_framework.checkpoint.dcp import DistributedCheckpointer
    from cosmos_framework.configs.core.config import CheckpointConfig, JobConfig

    return DistributedCheckpointer(
        CheckpointConfig(dcp_async_mode_enabled=bool(save_async) and _process_group_initialized()),
        JobConfig(project=project, group=group, name=name, wandb_mode="disabled"),
    )


class FrameworkCheckpointStore(LocalCheckpointStore):
    """Local primary store writing its DCP components through the framework checkpointer.

    Component writes are collective: every rank calls :meth:`save_dcp_components` with the same names, the framework
    marks the iteration directory as being written, writes each component's shards and records the completion marker
    listing them. posttrain's control files and latest pointer follow in ``CheckpointManager`` as before, so a
    checkpoint is complete for resume by posttrain's rule (``trainer.pt`` beside the model) and carries the framework's
    marker as well.

    The checkpointer is built on the first write: a manager that only resolves paths or reads (the controller's
    lifecycle manager, a reader) never spawns the framework's writer process. With the background writer on,
    :meth:`save_dcp_components` returns once the shards are staged; the write is then *in flight*
    (:meth:`write_in_flight`) until this rank's receipt arrives (:meth:`poll_write`), and the manager commits the
    control tail only after every rank has one. A failed background write surfaces from :meth:`finish_in_flight`,
    where every rank arrives together.
    """

    backend: str = "framework"

    def __init__(
        self,
        *,
        project: str = "",
        group: str = "",
        name: str = "",
        save_async: bool = False,
        checkpointer: Any | None = None,
    ) -> None:
        self._identity = {"project": project, "group": group, "name": name}
        self._save_async = bool(save_async)
        self._checkpointer: Any | None = None
        self._marker_reader: Any | None = None
        self._in_flight: str | None = None
        self._receipt: SaveDone | None = None
        if checkpointer is not None:
            self._checkpointer = checkpointer
            checkpointer.on_save_complete = self._on_save_complete

    @property
    def checkpointer(self) -> Any:
        """The framework checkpointer this store writes through, built (and its writer process spawned) on first use."""
        if self._checkpointer is None:
            self._checkpointer = build_framework_checkpointer(**self._identity, save_async=self._save_async)
            self._checkpointer.on_save_complete = self._on_save_complete
        return self._checkpointer

    @property
    def may_defer_writes(self) -> bool:
        """Whether a save through a store configured like this one can return with its shards still in a background
        writer. Read on the controller's manager, which never writes itself, to decide whether a save's commit and
        credit have to be asked of the trainer ranks that performed it (`CheckpointCoordinator`); the effective
        mode (`async_enabled`) depends on the process group and is only known on those ranks."""
        return self._save_async

    @property
    def async_enabled(self) -> bool:
        """Whether this store's writes go (or will go) through the framework's background writer."""
        from cosmos_framework.checkpoint.dcp import AsyncMode

        if self._checkpointer is None:
            return self._save_async and _process_group_initialized()
        return getattr(self._checkpointer, "async_mode", AsyncMode.DISABLED) != AsyncMode.DISABLED

    def _on_save_complete(self, done: SaveDone) -> None:
        self._receipt = done

    def save_dcp_component(self, iter_hint: str, name: str, state: dict[str, Any]) -> None:
        self.save_dcp_components(iter_hint, {name: state})

    def save_dcp_components(self, iter_hint: str, components: Mapping[str, dict[str, Any]]) -> None:
        """Collectively write every DCP component of one save, under one saving mark and one completion marker."""
        # The same prelude as the local store's per-component write: a previous asynchronous archive/retention pass
        # may still be pruning, and DCP's communicator allocations bypass PyTorch's allocator.
        from cosmos_framework.posttrain.checkpoint.worker import wait_for_pending

        wait_for_pending()
        import torch

        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        if self._in_flight is not None:
            # The framework drains its own writer before accepting the next save; the manager also finishes the
            # deferred tail first (`commit_pending`), so this only guards a caller that bypassed it.
            self.finish_in_flight()
        self._receipt = None
        location = _framework_location(iter_hint)
        self.checkpointer.save_components(
            location,
            dict(components),
            iteration=_iteration_label(iter_hint),
            update_latest=False,
            pickled_components=(),
        )
        if self.async_enabled:
            self._in_flight = location
            return
        self._receipt = None  # a synchronous receipt was delivered already; nothing stays in flight

    def write_in_flight(self) -> str | None:
        """The location whose shards the background writer still holds on this rank, or ``None``."""
        return self._in_flight

    def poll_write(self) -> bool:
        """Take this rank's receipt if its background write has finished; True when nothing is (left) in flight.

        Never blocks and never raises on a failed write: that verdict is :meth:`finish_in_flight`'s, where all ranks
        meet (the framework defers the failure the same way).
        """
        return self.write_outcome() is not None

    def write_outcome(self) -> bool | None:
        """This rank's verdict on its in-flight write without blocking: ``None`` while the writer is still busy,
        ``True`` once it reported success, ``False`` once it reported failure (the framework parks a failed receipt
        in ``deferred_save_failure`` instead of delivering it). Nothing in flight counts as ``True``.

        A verdict is rank-local -- rank 0 alone writes the completion marker after the shard barrier, so it can fail
        where its peers succeeded -- which is why the manager agrees on it across ranks before acting.
        """
        if self._in_flight is None:
            return True
        self.checkpointer.poll_async_save()
        if self._receipt is not None:
            return bool(self._receipt.succeeded)
        if getattr(self.checkpointer, "deferred_save_failure", None) is not None:
            return False
        return None

    def finish_in_flight(self) -> None:
        """Block until this rank's in-flight write has reported, raising if it failed; clear the in-flight state.

        Collective in the sense every rank must call it for the same save: the framework's wait raises on a failed
        receipt and every rank reaches it together through the manager's deferred-tail path or its next save.
        """
        if self._in_flight is None:
            return
        try:
            self.checkpointer.wait_for_async_save()  # raises when the background write failed
            if self._receipt is not None and not self._receipt.succeeded:
                raise RuntimeError(f"framework checkpoint write failed for {self._in_flight}: {self._receipt}")
        finally:
            self._in_flight = None
            self._receipt = None

    def completed_dcp_components(self, iter_location: str) -> list[str] | None:
        """The DCP components the framework's completion marker records for ``iter_location`` (``None`` when the
        framework never completed a write there; posttrain's own completeness rule is ``is_complete_iter_dir``)."""
        if self._checkpointer is None and self._marker_reader is None:
            # Reading a marker must not spawn a writer process: a synchronous checkpointer serves reads.
            self._marker_reader = build_framework_checkpointer(**self._identity, save_async=False)
        reader = self._checkpointer if self._checkpointer is not None else self._marker_reader
        return reader.completed_components(_framework_location(iter_location))

    def finalize(self) -> None:
        """Drain the in-flight write and stop the framework's background writer (its process and store socket)."""
        if self._checkpointer is None:
            return
        self.finish_in_flight()
        self._checkpointer.finalize()

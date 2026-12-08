# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Keep-N retention for the trainer's own cadence checkpoints.

``WallClockCheckpoint`` prunes only the wall-clock saves it tagged; ``save_iter`` milestones accumulated for the
whole run. This callback applies :mod:`cosmos_framework.checkpoint.retention` to every checkpoint
under ``save_dirname`` after each confirmed save (``on_save_checkpoint_success``, i.e. after the async receipt and
after the pointer moved): first the optimizer state of all but the newest ``keep_optimizer_last`` checkpoints, then
all but the newest ``keep_last`` checkpoints entirely. ``iter_*`` and ``epoch_*`` saves are two families retained
independently, each with the same N. The pointer's target, the checkpoint this run resumed from and -- when an
:class:`~cosmos_framework.callbacks.checkpoint_archive.ArchiveCheckpoints` callback is configured
-- any checkpoint not yet archived are never touched, and nothing is removed while the checkpoint just confirmed is
not complete (its completion marker absent or its saving marker present), so retention never advances over a
checkpoint that may not load. Directories numbered past the run's current position (leftovers of an attempt the
run resumed behind) are not "newest": they are pruned first and never counted towards N; for ``epoch_*`` the position
is the epoch just saved, or ``iteration // steps_per_epoch`` when an iteration save confirms. A save whose directory
the checkpointer did not name is not acted on.
"""

from __future__ import annotations

import os
import posixpath

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.callbacks.checkpoint_archive import archive_guard
from cosmos_framework.checkpoint import retention
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log

COMPLETION_MARKER = "checkpoint_complete.json"
SAVING_MARKER = "checkpoint_saving.json"


class KeepLastCheckpoints(Callback):
    """Prune cadence checkpoints to the newest N (and their optimizer state to the newest M).

    Args:
        keep_last: Checkpoint directories to keep per family; ``0`` keeps all.
        keep_optimizer_last: Checkpoints whose optimizer component is kept per family; ``0`` keeps all.
        require_archived: Only reduce checkpoints that carry an upload marker (see ``ArchiveCheckpoints``). ``None``
            (the default) turns this on exactly when an ``ArchiveCheckpoints`` callback is configured on the trainer,
            so "never delete the only copy" needs no second switch; ``True``/``False`` force it either way (with no
            archive and ``True``, nothing is ever pruned).
    """

    def __init__(self, keep_last: int = 0, keep_optimizer_last: int = 0, require_archived: bool | None = None) -> None:
        super().__init__()
        self._keep_last = max(0, int(keep_last))
        self._keep_optimizer_last = max(0, int(keep_optimizer_last))
        self._require_archived = None if require_archived is None else bool(require_archived)

    @property
    def enabled(self) -> bool:
        return self._keep_last > 0 or self._keep_optimizer_last > 0

    def _root(self) -> str:
        return self.trainer.checkpointer.save_dirname

    def require_archived(self) -> bool:
        """The effective setting: explicit, else whether an ``ArchiveCheckpoints`` callback is configured."""
        if self._require_archived is not None:
            return self._require_archived
        return archive_guard(self.trainer) is not None

    def _epoch_position(self, confirmed: str, iteration: int) -> int | None:
        """The run's position in the ``epoch_*`` family: the epoch just saved, else the epoch the confirmed
        iteration save falls in (``trainer.steps_per_epoch``), else unknown (no epoch leftover is called stale)."""
        if confirmed.startswith(retention.EPOCH_PREFIX):
            return retention.checkpoint_number(confirmed, retention.EPOCH_PREFIX)
        steps_per_epoch = getattr(self.trainer, "steps_per_epoch", None)
        return int(iteration) // int(steps_per_epoch) if steps_per_epoch else None

    def _backend_key(self) -> str | None:
        return getattr(self.trainer.checkpointer, "save_s3_backend_key", None)

    def _join(self, *parts: str) -> str:
        root = self._root()
        return posixpath.join(root, *parts) if root.startswith("s3://") else os.path.join(root, *parts)

    def _latest_name(self) -> str | None:
        read = getattr(self.trainer.checkpointer, "latest_checkpoint_name", None)
        latest = read() if callable(read) else None
        return latest.strip() if latest else None

    def _protected(self) -> set[str]:
        names: set[str] = set()
        resumed = getattr(self.trainer.checkpointer, "resumed_checkpoint_path", None)
        if isinstance(resumed, str) and resumed:
            names.add(os.path.basename(resumed.rstrip("/")))
        return names

    def _complete(self, name: str) -> bool:
        """The checkpoint just confirmed must be complete before anything older is reduced."""
        key = self._backend_key()
        try:
            if easy_io.exists(self._join(name, SAVING_MARKER), backend_key=key):
                return False
            return bool(easy_io.exists(self._join(name, COMPLETION_MARKER), backend_key=key))
        except Exception as error:  # noqa: BLE001 -- an unanswerable probe is not a pass
            log.warning(f"[KeepLastCheckpoints] could not probe {name}: {error}")
            return False

    def _archived(self, dirname: str) -> bool:
        """An archive marker counts only while it covers the directory as it is now (every payload file at its
        recorded size); a marker left by an earlier write of the same checkpoint name does not license deletion.
        With an ``ArchiveCheckpoints`` callback configured the decision is that callback's (:func:`archive_guard`):
        the marker must also name ITS destination, so a run resumed with another bucket, prefix or endpoint never
        deletes a checkpoint the new destination has no copy of. Without one (``require_archived=True`` next to an
        external uploader) the marker's coverage of the files is all there is to check."""
        guard = archive_guard(self.trainer)
        if guard is not None:
            return guard(dirname)
        from cosmos_framework.checkpoint.archive import upload_marker_covers

        return upload_marker_covers(dirname)

    def on_save_checkpoint_success(self, iteration: int = 0, elapsed_time: float = 0) -> None:
        del elapsed_time
        if not self.enabled or not distributed.is_rank0():
            return
        root = self._root()
        key = self._backend_key()
        saved = getattr(self.trainer.checkpointer, "last_saved_checkpoint_name", None)
        if not saved:
            log.warning(
                f"[KeepLastCheckpoints] the checkpointer did not name the directory of the save confirmed at iteration "
                f"{iteration}; retention waits for the next save."
            )
            return
        confirmed = str(saved)
        if not self._complete(confirmed):
            log.info(f"[KeepLastCheckpoints] {confirmed} is not complete yet; retention waits for the next save.")
            return
        latest = self._latest_name()
        protected = self._protected()
        archived = self._archived if self.require_archived() else None
        # Each family is positioned by the run's current place in it, so leftovers past it are stale, not newest.
        families = (
            (retention.ITERATION_PREFIX, int(iteration)),
            (retention.EPOCH_PREFIX, self._epoch_position(confirmed, iteration)),
        )
        for prefix, current in families:
            if not retention.list_iterations(root, backend_key=key, prefix=prefix):
                continue
            try:
                retention.prune_optimizer_state(
                    root,
                    self._keep_optimizer_last,
                    latest=latest,
                    backend_key=key,
                    archived=archived,
                    protected=protected,
                    prefix=prefix,
                    current=current,
                )
                retention.prune_iterations(
                    root,
                    self._keep_last,
                    latest=latest,
                    backend_key=key,
                    archived=archived,
                    protected=protected,
                    prefix=prefix,
                    current=current,
                )
            except Exception as error:  # noqa: BLE001 -- retention must never take down training
                log.error(f"[KeepLastCheckpoints] retention failed under {root}: {error}")

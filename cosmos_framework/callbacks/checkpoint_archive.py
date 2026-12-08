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

"""Archive each confirmed local checkpoint to an object store in the background.

After a save is confirmed (``on_save_checkpoint_success``: the async receipt is in and the pointer has moved), rank 0
queues the directory the checkpointer wrote (``iter_*`` or ``epoch_*``, read from the checkpointer's
``last_saved_checkpoint_name``) for :func:`~cosmos_framework.checkpoint.archive.upload_checkpoint_dir`
on a single worker thread, which copies it to ``s3://bucket/prefix/<name>`` and writes the ``.uploaded`` marker last.
Uploads are serialized in save order so the marker of an older checkpoint never lands after a newer one's.
``on_app_end`` drains the queue: it runs after ``checkpointer.finalize()``, which is where the receipt of the last
asynchronous save (the train-end or emergency checkpoint) arrives, so a run that finishes normally leaves every
checkpoint archived. The worker is not a daemon thread: an interpreter exit waits for an upload in flight rather than
killing it half-way. On a path that never drains (an exception unwound the main thread, or a callback before this one
raised in ``on_app_end``) the worker still finishes the uploads already queued and then exits on its own once the
main thread has ended, so it never keeps the interpreter alive on an empty queue. A run killed mid-upload leaves no
marker for that checkpoint, and ``KeepLastCheckpoints`` (``require_archived``, on by default when this callback is
configured) keeps its local copy. A failed upload is logged and leaves the local copy in place; it is never fatal to
training. A save whose directory name the checkpointer did not report is not archived (logged): the name is never
guessed from the iteration.

Only meaningful for a local ``save_dirname``: a checkpointer that already saves to the object store has nothing to
archive, and the callback stays idle with a log line.
"""

from __future__ import annotations

import datetime
import os
import queue
import threading
from collections.abc import Callable
from typing import Any

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.checkpoint.archive import (
    destination_identity,
    invalidate_upload_marker,
    upload_checkpoint_dir,
    upload_marker_covers,
)
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.pipelines.base import PipelineBase


def archive_guard(trainer: Any) -> Callable[[str], bool] | None:
    """The one archive-eligibility decision every retention owner consults before deleting a local checkpoint.

    When an :class:`ArchiveCheckpoints` callback is configured on ``trainer``, returns the predicate a directory must
    pass to be deletable: its upload marker covers it as it is now AND names this callback's destination
    (:meth:`ArchiveCheckpoints.covers`), so neither a checkpoint queued or mid-upload nor one archived by an earlier
    run to another bucket/prefix/endpoint is ever the only copy that goes. ``None`` when there is nothing to protect: no archive
    configured, or the checkpointer already saves to the object store (``s3://`` ``save_dirname``), where the archive
    callback idles and remote checkpoints carry no local marker that could ever pass the test. ``KeepLastCheckpoints``
    and ``WallClockCheckpoint``'s own pruning both go through this, so a timed save cannot be deleted out from under
    an upload by either of them.
    """
    save_dirname = getattr(getattr(trainer, "checkpointer", None), "save_dirname", "")
    if str(save_dirname).startswith("s3://"):
        return None
    callbacks = getattr(getattr(trainer, "callbacks", None), "_callbacks", None) or ()
    for callback in callbacks:
        if isinstance(callback, ArchiveCheckpoints):
            return callback.covers
    return None


def archive_destination_label(trainer: Any) -> str | None:
    """The configured archive destination as a comparable label (endpoint authority, bucket, prefix root), or ``None``
    when :func:`archive_guard` would be ``None`` or the destination cannot be resolved. Retention records it in a
    deleting marker so a restart can tell a deletion authorized against THIS destination from one authorized against
    another (or none)."""
    if archive_guard(trainer) is None:
        return None
    for callback in getattr(getattr(trainer, "callbacks", None), "_callbacks", None) or ():
        if isinstance(callback, ArchiveCheckpoints):
            return callback.destination_label()
    return None


class ArchiveCheckpoints(Callback):
    """Upload each confirmed checkpoint directory to ``s3://bucket/prefix/`` with a completion marker.

    Args:
        bucket: Destination bucket.
        prefix: Destination prefix; the checkpoint directory name is appended. Empty selects ``job.path``
            (``<project>/<group>/<name>``) followed by ``checkpoints``, mirroring the local layout.
        credentials: Path of the object-store credentials file.
        hash_files: Record SHA-256 digests in the marker (reads every file twice).
    """

    def __init__(self, bucket: str, prefix: str = "", credentials: str = "", hash_files: bool = False) -> None:
        super().__init__()
        if not bucket or not credentials:
            raise ValueError("ArchiveCheckpoints needs a bucket and a credentials path")
        self._bucket = bucket
        self._prefix = prefix.strip("/")
        self._credentials = credentials
        self._hash_files = hash_files
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        # Directories queued or being uploaded right now; a rewrite of one of them waits for the upload first.
        self._in_flight: set[str] = set()
        self._in_flight_lock = threading.Lock()
        self.archived: list[str] = []
        self.failed: list[str] = []

    def _destination_prefix(self, name: str) -> str:
        base = self._prefix or f"{self.config.job.path.strip('/')}/checkpoints"
        return f"{base}/{name}"

    def _active(self) -> bool:
        return distributed.is_rank0() and not str(self.trainer.checkpointer.save_dirname).startswith("s3://")

    def covers(self, dirname: str) -> bool:
        """Whether ``dirname``'s upload marker proves a copy at THIS callback's destination (bucket, prefix and
        endpoint authority) of the files as they are now. A marker left by a run that archived elsewhere proves
        nothing about this destination; an unreadable credentials file proves nothing either (nothing is deleted)."""
        try:
            destination = destination_identity(
                self._bucket, self._destination_prefix(os.path.basename(dirname.rstrip("/"))), self._credentials
            )
        except (OSError, ValueError) as error:
            log.warning(f"[ArchiveCheckpoints] cannot resolve the archive destination of {dirname}: {error}")
            return False
        return upload_marker_covers(dirname, destination)

    def destination_label(self) -> str | None:
        """``authority/bucket/prefix-root`` of this callback's destination, or ``None`` when it cannot be resolved."""
        try:
            identity = destination_identity(self._bucket, self._destination_prefix("").rstrip("/"), self._credentials)
        except (OSError, ValueError):
            return None
        return "/".join(str(identity[key]) for key in sorted(identity))

    def on_train_start(self, model: PipelineBase, iteration: int = 0) -> None:
        del model, iteration
        if not distributed.is_rank0():
            return
        if str(self.trainer.checkpointer.save_dirname).startswith("s3://"):
            log.info("[ArchiveCheckpoints] checkpoints already save to the object store; nothing to archive.")

    #: How long the ranks wait for each other at a save start while rank 0 lets an upload of the directory about to be
    #: rewritten finish: sized for an upload, not for a collective (the training group's timeout would expire first).
    REWRITE_WAIT = datetime.timedelta(hours=12)

    def on_save_checkpoint_start(self, model: PipelineBase, iteration: int = 0) -> None:
        """A save into a directory that already carries a marker (a fallback resume re-saving the same iteration)
        rewrites it in place: drop the marker first so it can never vouch for the new bytes; the upload after this
        save's confirmation writes a fresh one. Rank 0 does that work; then every rank waits for the others (gloo,
        upload-sized timeout), so no rank enters the save's collectives while rank 0 is still waiting for an upload
        of that directory to finish."""
        del model
        if str(self.trainer.checkpointer.save_dirname).startswith("s3://"):
            return
        if self._active():
            self._let_the_upload_finish_and_invalidate(iteration)
        distributed.wait_for_every_rank(self.REWRITE_WAIT)

    def _let_the_upload_finish_and_invalidate(self, iteration: int) -> None:
        pending = getattr(self.trainer.checkpointer, "_pending_checkpoint_name", None)
        if not pending:
            log.warning(
                f"[ArchiveCheckpoints] the checkpointer did not name the directory of the save at iteration {iteration}; "
                "no archive marker can be invalidated for it."
            )
            return
        dirname = os.path.join(self.trainer.checkpointer.save_dirname, str(pending))
        with self._in_flight_lock:
            uploading = dirname in self._in_flight
        if uploading:
            # The worker is reading this directory (a wall-clock save of the final iteration followed by the
            # train-end save of the same directory): let that upload finish before the files change under it, so
            # the marker it writes describes the bytes it read, and the rewrite's own upload follows.
            log.info(f"[ArchiveCheckpoints] {dirname} is being uploaded; waiting for it before the rewrite.")
            self._queue.join()
        if os.path.isdir(dirname) and invalidate_upload_marker(dirname):
            log.info(f"[ArchiveCheckpoints] {dirname} is being rewritten; its archive marker was removed.")

    def _saved_directory_name(self) -> str | None:
        """The directory the checkpointer wrote for this confirmed save (``iter_N`` or ``epoch_N``, its
        ``last_saved_checkpoint_name``), or ``None`` when it did not report one: the name is never derived from the
        iteration, which would archive a directory this save may not have written."""
        name = getattr(self.trainer.checkpointer, "last_saved_checkpoint_name", None)
        return str(name) if name else None

    def on_save_checkpoint_success(self, iteration: int = 0, elapsed_time: float = 0) -> None:
        del elapsed_time
        if not self._active():
            return
        name = self._saved_directory_name()
        if name is None:
            log.warning(
                f"[ArchiveCheckpoints] the checkpointer did not name the directory of the save confirmed at iteration "
                f"{iteration}; nothing is archived for it."
            )
            return
        dirname = os.path.join(self.trainer.checkpointer.save_dirname, name)
        if not os.path.isdir(dirname):
            log.warning(f"[ArchiveCheckpoints] {dirname} does not exist; nothing to archive for iteration {iteration}.")
            return
        if self._thread is None:
            self._thread = threading.Thread(target=self._worker, name="checkpoint-archive", daemon=False)
            self._thread.start()
        with self._in_flight_lock:
            self._in_flight.add(dirname)
        self._queue.put(dirname)

    def _worker(self) -> None:
        while True:
            try:
                dirname = self._queue.get(timeout=1.0)
            except queue.Empty:
                if not threading.main_thread().is_alive():
                    # Nothing queued and the main thread is gone without a drain (an exception path): a non-daemon
                    # thread blocked on `get()` would keep the interpreter alive forever. Uploads queued before the
                    # main thread ended were taken above and completed; only the idle wait ends here.
                    log.warning(
                        "[ArchiveCheckpoints] the main thread ended without draining; the archive worker exits."
                    )
                    return
                continue
            try:
                if dirname is None:
                    return
                upload_checkpoint_dir(
                    dirname,
                    bucket=self._bucket,
                    prefix=self._destination_prefix(os.path.basename(dirname)),
                    credentials=self._credentials,
                    hash_files=self._hash_files,
                )
                self.archived.append(dirname)
            except Exception as error:  # noqa: BLE001 -- an upload failure keeps the local copy, never ends training
                self.failed.append(dirname)
                log.error(f"[ArchiveCheckpoints] upload of {dirname} failed: {error}")
            finally:
                if dirname is not None:
                    with self._in_flight_lock:
                        self._in_flight.discard(dirname)
                self._queue.task_done()

    def drain(self) -> None:
        """Wait for every queued upload and stop the worker; a later confirmed save starts a new worker."""
        if self._thread is None:
            return
        self._queue.join()
        self._queue.put(None)
        self._thread.join()
        self._thread = None
        log.info(f"[ArchiveCheckpoints] archived {len(self.archived)} checkpoints, {len(self.failed)} failed.")

    def on_app_end(self) -> None:
        # After `checkpointer.finalize()` (Trainer.finalize order: on_train_end, checkpointer.finalize, on_app_end):
        # the receipt of the last asynchronous save has been dispatched by then, so its upload is in the queue.
        self.drain()

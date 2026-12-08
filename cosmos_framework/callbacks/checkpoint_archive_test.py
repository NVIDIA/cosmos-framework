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

"""CPU tests for ArchiveCheckpoints: confirmed saves are uploaded in order on a (non-daemon) background thread, the
drain happens at app end -- after the checkpointer finalized, so the last asynchronous save's receipt is in -- the
directory archived is the one the checkpointer wrote (`epoch_*` too), a failure keeps going, and a checkpointer that
already saves to the object store leaves the callback idle."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmos_framework.callbacks import checkpoint_archive

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _callback(root: str, *, prefix: str = "") -> checkpoint_archive.ArchiveCheckpoints:
    callback = checkpoint_archive.ArchiveCheckpoints(bucket="bucket", prefix=prefix, credentials="/creds.json")
    callback.trainer = SimpleNamespace(
        checkpointer=SimpleNamespace(save_dirname=root, last_saved_checkpoint_name=None, _pending_checkpoint_name=None)
    )
    callback.config = SimpleNamespace(job=SimpleNamespace(path="proj/group/run"))
    return callback


def _confirm(callback: checkpoint_archive.ArchiveCheckpoints, iteration: int, name: str | None = None) -> None:
    """A confirmed save the way the checkpointer reports it: the directory name first, then the success event."""
    callback.trainer.checkpointer.last_saved_checkpoint_name = name or f"iter_{iteration:09}"
    callback.on_save_checkpoint_success(iteration=iteration)


def test_confirmed_saves_are_archived_in_order_and_drained_at_app_end(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple[str, str]] = []

    def fake_upload(dirname, *, bucket, prefix, credentials, hash_files):
        calls.append((dirname, f"s3://{bucket}/{prefix}"))
        return {}

    monkeypatch.setattr(checkpoint_archive, "upload_checkpoint_dir", fake_upload)
    for iteration in (3, 6):
        (tmp_path / f"iter_{iteration:09}").mkdir()
    callback = _callback(str(tmp_path))
    callback.on_train_start(None)
    _confirm(callback, 3)
    _confirm(callback, 6)
    _confirm(callback, 9)  # no directory: logged, not queued
    callback.on_train_end(None, iteration=9)  # does not drain: the async train-end receipt is still to come
    callback.on_app_end()
    assert calls == [
        (str(tmp_path / "iter_000000003"), "s3://bucket/proj/group/run/checkpoints/iter_000000003"),
        (str(tmp_path / "iter_000000006"), "s3://bucket/proj/group/run/checkpoints/iter_000000006"),
    ]
    assert callback.archived == [str(tmp_path / "iter_000000003"), str(tmp_path / "iter_000000006")]
    assert callback.failed == []


def test_an_upload_failure_keeps_the_local_copy_and_the_callback_alive(tmp_path: Path, monkeypatch) -> None:
    def failing_upload(dirname, **kwargs):
        if dirname.endswith("3"):
            raise OSError("bucket unreachable")
        return {}

    monkeypatch.setattr(checkpoint_archive, "upload_checkpoint_dir", failing_upload)
    for iteration in (3, 6):
        (tmp_path / f"iter_{iteration:09}").mkdir()
    callback = _callback(str(tmp_path), prefix="custom/prefix")
    _confirm(callback, 3)
    _confirm(callback, 6)
    callback.on_app_end()
    assert callback.failed == [str(tmp_path / "iter_000000003")]
    assert callback.archived == [str(tmp_path / "iter_000000006")]
    assert (tmp_path / "iter_000000003").exists()


def test_object_store_save_dirname_leaves_the_callback_idle(monkeypatch) -> None:
    monkeypatch.setattr(checkpoint_archive, "upload_checkpoint_dir", lambda *a, **k: pytest.fail("must not upload"))
    callback = _callback("s3://bucket/proj/checkpoints")
    callback.on_train_start(None)
    _confirm(callback, 3)
    callback.on_app_end()
    assert callback.archived == [] and callback.failed == []


def test_constructor_requires_a_bucket_and_credentials() -> None:
    with pytest.raises(ValueError):
        checkpoint_archive.ArchiveCheckpoints(bucket="", credentials="/c")
    with pytest.raises(ValueError):
        checkpoint_archive.ArchiveCheckpoints(bucket="b", credentials="")


def test_the_last_async_receipt_after_train_end_is_still_archived_before_exit(tmp_path: Path, monkeypatch) -> None:
    """`Trainer.finalize` runs on_train_end, then `checkpointer.finalize()` (where the final asynchronous save's
    receipt arrives and dispatches on_save_checkpoint_success), then on_app_end: the emergency/train-end checkpoint
    confirmed in between must be uploaded by the drain, on a worker that an interpreter exit would wait for."""
    calls: list[str] = []
    monkeypatch.setattr(
        checkpoint_archive, "upload_checkpoint_dir", lambda dirname, **kwargs: calls.append(dirname) or {}
    )
    for name in ("iter_000000003", "iter_000000005"):
        (tmp_path / name).mkdir()
    callback = _callback(str(tmp_path))
    _confirm(callback, 3)
    callback.on_train_end(None, iteration=5)
    _confirm(callback, 5)  # the receipt taken by checkpointer.finalize()
    assert callback._thread is not None and not callback._thread.daemon
    callback.on_app_end()
    assert calls == [str(tmp_path / "iter_000000003"), str(tmp_path / "iter_000000005")]
    assert callback._thread is None


def test_the_directory_the_checkpointer_wrote_is_archived_not_a_name_derived_from_the_iteration(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        checkpoint_archive, "upload_checkpoint_dir", lambda dirname, **kwargs: calls.append(dirname) or {}
    )
    (tmp_path / "epoch_2").mkdir()
    callback = _callback(str(tmp_path))
    _confirm(callback, 400, name="epoch_2")
    callback.on_app_end()
    assert calls == [str(tmp_path / "epoch_2")]


def test_a_rewrite_of_an_archived_directory_drops_its_marker_before_the_save(tmp_path: Path, monkeypatch) -> None:
    from cosmos_framework.checkpoint import archive

    monkeypatch.setattr(checkpoint_archive, "upload_checkpoint_dir", lambda dirname, **kwargs: {})
    directory = tmp_path / "iter_000000003"
    directory.mkdir()
    (directory / "trainer.pt").write_bytes(b"t")
    archive.write_upload_marker(
        str(directory),
        destination={"kind": "object_store", "bucket": "b", "prefix": "p"},
        files={"trainer.pt": {"size": 1}},
    )
    callback = _callback(str(tmp_path))
    callback.trainer.checkpointer._pending_checkpoint_name = "iter_000000003"
    callback.on_save_checkpoint_start(None, iteration=3)  # a fallback resume re-saves iteration 3 in place
    assert archive.read_upload_marker(str(directory)) is None
    callback.on_save_checkpoint_start(None, iteration=9)  # nothing there yet: nothing to drop
    callback.on_app_end()


def test_a_save_whose_directory_the_checkpointer_did_not_name_is_not_archived(tmp_path: Path, monkeypatch) -> None:
    """No name, no guess: `iter_<iteration>` may not be what this save wrote (an epoch save, a different clock)."""
    from cosmos_framework.checkpoint import archive

    monkeypatch.setattr(
        checkpoint_archive, "upload_checkpoint_dir", lambda *a, **k: pytest.fail("nothing may be archived")
    )
    directory = tmp_path / "iter_000000003"
    directory.mkdir()
    (directory / "trainer.pt").write_bytes(b"t")
    archive.write_upload_marker(
        str(directory),
        destination={"kind": "object_store", "bucket": "b", "prefix": "p"},
        files={"trainer.pt": {"size": 1}},
    )
    callback = _callback(str(tmp_path))
    callback.on_save_checkpoint_start(None, iteration=3)  # no pending name: the marker is not touched either
    assert archive.read_upload_marker(str(directory)) is not None
    callback.on_save_checkpoint_success(iteration=3)  # last_saved_checkpoint_name is None
    callback.on_app_end()
    assert callback.archived == [] and callback.failed == [] and callback._thread is None


def test_the_worker_finishes_queued_uploads_and_exits_when_the_main_thread_ends_without_a_drain(
    tmp_path: Path, monkeypatch
) -> None:
    """An exception path never reaches on_app_end: the non-daemon worker must not hold the interpreter on an empty
    queue, but what was queued before the main thread ended is still uploaded."""
    calls: list[str] = []

    def slow_upload(dirname, **kwargs):
        time.sleep(0.2)
        calls.append(dirname)
        return {}

    monkeypatch.setattr(checkpoint_archive, "upload_checkpoint_dir", slow_upload)
    for name in ("iter_000000003", "iter_000000006"):
        (tmp_path / name).mkdir()
    callback = _callback(str(tmp_path))
    _confirm(callback, 3)
    _confirm(callback, 6)
    worker = callback._thread
    assert worker is not None and worker.is_alive()
    # The main thread "ends" (as seen by the worker's idle check) while two uploads are queued; no drain follows.
    monkeypatch.setattr(threading, "main_thread", lambda: SimpleNamespace(is_alive=lambda: False))
    worker.join(timeout=10.0)
    assert not worker.is_alive(), "the worker must exit on its own once idle with the main thread gone"
    assert calls == [str(tmp_path / "iter_000000003"), str(tmp_path / "iter_000000006")]


def test_archive_guard_is_the_shared_eligibility_decision(tmp_path: Path) -> None:
    """Present exactly when an ArchiveCheckpoints callback is configured, and then the marker-coverage test that
    KeepLastCheckpoints and WallClockCheckpoint both consult before deleting a local checkpoint."""
    from cosmos_framework.checkpoint import archive

    assert checkpoint_archive.archive_guard(SimpleNamespace(callbacks=SimpleNamespace(_callbacks=[]))) is None
    assert checkpoint_archive.archive_guard(SimpleNamespace()) is None
    credentials = tmp_path / "creds.json"
    credentials.write_text('{"endpoint_url": "https://storage.example.com"}')
    configured = checkpoint_archive.ArchiveCheckpoints(bucket="bucket", prefix="proj/run", credentials=str(credentials))
    configured.config = SimpleNamespace(job=SimpleNamespace(path="proj/group/run"))
    guard = checkpoint_archive.archive_guard(SimpleNamespace(callbacks=SimpleNamespace(_callbacks=[configured])))
    assert guard == configured.covers
    # A checkpointer that saves to the object store has nothing to archive (the callback idles) and remote
    # checkpoints carry no local marker: no guard, so retention keeps pruning there.
    assert (
        checkpoint_archive.archive_guard(
            SimpleNamespace(
                checkpointer=SimpleNamespace(save_dirname="s3://bucket/ckpt"),
                callbacks=SimpleNamespace(_callbacks=[configured]),
            )
        )
        is None
    )
    directory = tmp_path / "iter_000000003"
    directory.mkdir()
    (directory / "trainer.pt").write_bytes(b"t")
    assert not guard(str(directory))
    # A marker left by a run that archived to ANOTHER destination (bucket, prefix or endpoint) proves nothing here.
    elsewhere = archive.destination_identity("other-bucket", "proj/run/iter_000000003", str(credentials))
    archive.write_upload_marker(str(directory), destination=elsewhere, files={"trainer.pt": {"size": 1}})
    assert not guard(str(directory))
    here = archive.destination_identity("bucket", "proj/run/iter_000000003", str(credentials))
    archive.write_upload_marker(str(directory), destination=here, files={"trainer.pt": {"size": 1}})
    assert guard(str(directory))
    # Unreadable credentials: the destination cannot be resolved, so nothing is deletable.
    unreadable = checkpoint_archive.ArchiveCheckpoints(bucket="bucket", prefix="proj/run", credentials="/absent.json")
    assert not unreadable.covers(str(directory))


def test_a_rewrite_waits_for_an_upload_already_reading_the_directory(tmp_path: Path, monkeypatch) -> None:
    """A wall-clock save of the final iteration followed by the train-end save of the same directory: the start
    event finds that directory queued or mid-upload and waits for the worker before the files change under it."""
    import time

    uploaded: list[tuple[str, float]] = []

    def slow_upload(dirname, **kwargs):
        time.sleep(0.5)
        uploaded.append((dirname, time.monotonic()))
        return {}

    monkeypatch.setattr(checkpoint_archive, "upload_checkpoint_dir", slow_upload)
    directory = tmp_path / "iter_000000007"
    directory.mkdir()
    callback = _callback(str(tmp_path))
    _confirm(callback, 7)
    callback.trainer.checkpointer._pending_checkpoint_name = "iter_000000007"
    before = time.monotonic()
    callback.on_save_checkpoint_start(None, iteration=7)  # the rewrite announces itself while the upload runs
    assert uploaded and time.monotonic() - before >= 0.4
    callback.on_app_end()


def _rewrite_rank(rank: int, world: int, rendezvous: str, root: str, queue) -> None:
    import torch.distributed as dist

    from cosmos_framework.callbacks import checkpoint_archive as archive

    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world)
    try:
        callback = archive.ArchiveCheckpoints(bucket="bucket", prefix="", credentials="/creds.json")
        callback.trainer = SimpleNamespace(
            checkpointer=SimpleNamespace(
                save_dirname=root,
                last_saved_checkpoint_name="iter_000000007",
                _pending_checkpoint_name="iter_000000007",
            )
        )
        callback.config = SimpleNamespace(job=SimpleNamespace(path="proj/group/run"))
        if rank == 0:

            def slow_upload(dirname, **kwargs):
                time.sleep(1.5)
                return {}

            archive.upload_checkpoint_dir = slow_upload
            callback.on_save_checkpoint_success(iteration=7)  # rank 0 is uploading iter_000000007
        started = time.monotonic()
        callback.on_save_checkpoint_start(None, iteration=7)  # the same directory is about to be rewritten
        queue.put((rank, time.monotonic() - started))
        if rank == 0:
            callback.on_app_end()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_every_rank_waits_for_rank_0_s_upload_before_the_rewrite_save(tmp_path: Path) -> None:
    """Rank 0 lets the upload of the directory finish before the rewrite; the other ranks must not enter the save's
    collectives meanwhile (their training-group timeout would expire), so they wait for rank 0 on the gloo group."""
    import torch.multiprocessing as mp

    (tmp_path / "iter_000000007").mkdir()
    context = mp.get_context("spawn")
    queue = context.Queue()
    processes = [
        context.Process(target=_rewrite_rank, args=(rank, 2, str(tmp_path / "rendezvous"), str(tmp_path), queue))
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    elapsed = {}
    for _ in processes:
        rank, seconds = queue.get(timeout=120)
        elapsed[rank] = seconds
    for process in processes:
        process.join(timeout=30)
    assert elapsed[0] >= 1.3, f"rank 0 did not wait for its upload ({elapsed[0]:.2f}s)"
    assert elapsed[1] >= 1.3, f"rank 1 entered the save after {elapsed[1]:.2f}s, before rank 0's upload finished"

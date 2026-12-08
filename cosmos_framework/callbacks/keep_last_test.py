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

"""CPU tests for KeepLastCheckpoints on a local save directory: retention runs after a confirmed save, waits while
the confirmed checkpoint is incomplete, protects the pointer's target and the resume source, gates on the archive
marker when asked, retains `epoch_*` saves as their own family, and treats directories numbered past the run's
current iteration as stale leftovers rather than as the newest checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmos_framework.callbacks.keep_last import COMPLETION_MARKER, SAVING_MARKER, KeepLastCheckpoints
from cosmos_framework.checkpoint.archive import write_upload_marker

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _checkpoint(root: Path, iteration: int, *, complete: bool = True) -> Path:
    directory = root / f"iter_{iteration:09}"
    (directory / "model").mkdir(parents=True)
    (directory / "optim").mkdir()
    (directory / "optim" / "__0_0.distcp").write_bytes(b"o")
    if complete:
        (directory / COMPLETION_MARKER).write_text(json.dumps({"components": ["model", "optim"]}))
    else:
        (directory / SAVING_MARKER).write_text("{}")
    return directory


def _callback(
    root: Path,
    *,
    latest: int,
    resumed: int | None = None,
    saved: str | None = None,
    steps_per_epoch: int | None = None,
    callbacks: list | None = None,
    **kwargs,
) -> KeepLastCheckpoints:
    """``saved`` is the directory the checkpointer reports for the confirmed save (``iter_<latest>`` unless given)."""
    callback = KeepLastCheckpoints(**kwargs)
    callback.trainer = SimpleNamespace(
        checkpointer=SimpleNamespace(
            save_dirname=str(root),
            save_s3_backend_key=None,
            latest_checkpoint_name=lambda: f"iter_{latest:09}",
            last_saved_checkpoint_name=saved or f"iter_{latest:09}",
            resumed_checkpoint_path=f"{root}/iter_{resumed:09}" if resumed is not None else None,
        ),
        steps_per_epoch=steps_per_epoch,
        callbacks=SimpleNamespace(_callbacks=list(callbacks or [])),
    )
    callback.config = SimpleNamespace(checkpoint=SimpleNamespace(save_iter=0))
    return callback


def test_disabled_by_default_and_prunes_optimizer_then_iterations(tmp_path: Path) -> None:
    assert not KeepLastCheckpoints().enabled
    dirs = {i: _checkpoint(tmp_path, i) for i in range(1, 7)}
    callback = _callback(tmp_path, latest=6, keep_last=3, keep_optimizer_last=1)
    callback.on_save_checkpoint_success(iteration=6)
    assert not dirs[1].exists() and not dirs[2].exists() and not dirs[3].exists()
    assert dirs[4].exists() and dirs[5].exists() and dirs[6].exists()
    assert not (dirs[4] / "optim").exists() and not (dirs[5] / "optim").exists() and (dirs[6] / "optim").exists()


def test_retention_waits_while_the_newest_checkpoint_is_incomplete(tmp_path: Path) -> None:
    dirs = {i: _checkpoint(tmp_path, i) for i in range(1, 4)}
    _checkpoint(tmp_path, 4, complete=False)
    callback = _callback(tmp_path, latest=3, saved="iter_000000004", keep_last=1)
    callback.on_save_checkpoint_success(iteration=4)
    assert all(dirs[i].exists() for i in (1, 2, 3))


def test_pointer_target_and_resume_source_are_protected(tmp_path: Path) -> None:
    dirs = {i: _checkpoint(tmp_path, i) for i in range(1, 6)}
    callback = _callback(tmp_path, latest=2, resumed=1, saved="iter_000000005", keep_last=1, keep_optimizer_last=1)
    callback.on_save_checkpoint_success(iteration=5)
    assert dirs[1].exists() and (dirs[1] / "optim").exists()  # resume source
    assert dirs[2].exists() and (dirs[2] / "optim").exists()  # pointer target
    assert not dirs[3].exists() and not dirs[4].exists() and dirs[5].exists()


def test_require_archived_keeps_unarchived_checkpoints(tmp_path: Path) -> None:
    dirs = {i: _checkpoint(tmp_path, i) for i in range(1, 4)}
    from cosmos_framework.checkpoint.archive import payload_inventory

    destination = {"kind": "object_store", "bucket": "b", "prefix": "p"}
    covering = {relative: {"size": size, "sha256": None} for relative, size in payload_inventory(str(dirs[1])).items()}
    write_upload_marker(str(dirs[1]), destination=destination, files=covering)
    # A marker left by an earlier write of the same checkpoint name (a fallback resume rewrote the directory) no
    # longer covers the files as they are now and does not license deletion.
    stale = {relative: {"size": size + 1, "sha256": None} for relative, size in payload_inventory(str(dirs[2])).items()}
    write_upload_marker(str(dirs[2]), destination=destination, files=stale)
    callback = _callback(tmp_path, latest=3, keep_last=1, require_archived=True)
    callback.on_save_checkpoint_success(iteration=3)
    assert not dirs[1].exists()  # archived and covered: may go
    assert dirs[2].exists()  # marker does not cover the current bytes: the only trustworthy copy stays


def test_require_archived_follows_the_archive_callback_unless_set(tmp_path: Path) -> None:
    """With an ArchiveCheckpoints callback configured, "never delete the only copy" needs no second switch; an
    explicit value still wins either way."""
    from cosmos_framework.callbacks.checkpoint_archive import ArchiveCheckpoints

    archive = ArchiveCheckpoints(bucket="b", credentials="/c")
    assert not _callback(tmp_path, latest=1).require_archived()
    assert _callback(tmp_path, latest=1, callbacks=[archive]).require_archived()
    assert not _callback(tmp_path, latest=1, callbacks=[archive], require_archived=False).require_archived()
    assert _callback(tmp_path, latest=1, require_archived=True).require_archived()

    dirs = {i: _checkpoint(tmp_path, i) for i in range(1, 4)}  # none archived
    _callback(tmp_path, latest=3, keep_last=1, callbacks=[archive]).on_save_checkpoint_success(iteration=3)
    assert all(dirs[i].exists() for i in (1, 2, 3)), "unarchived checkpoints are the only copies"
    _callback(tmp_path, latest=3, keep_last=1, callbacks=[archive], require_archived=False).on_save_checkpoint_success(
        iteration=3
    )
    assert not dirs[1].exists() and not dirs[2].exists() and dirs[3].exists()


def test_with_an_archive_callback_the_marker_must_name_its_destination(tmp_path: Path) -> None:
    """A run resumed with another bucket, prefix or endpoint: markers of the earlier destination cover the files but
    prove nothing about the new one, so retention keeps those checkpoints; a marker of this destination licenses."""
    from cosmos_framework.callbacks.checkpoint_archive import ArchiveCheckpoints
    from cosmos_framework.checkpoint.archive import destination_identity, payload_inventory

    credentials = tmp_path / "creds.json"
    credentials.write_text('{"endpoint_url": "https://storage.example.com"}')
    archive = ArchiveCheckpoints(bucket="bucket", prefix="proj/run", credentials=str(credentials))
    archive.config = SimpleNamespace(job=SimpleNamespace(path="proj/group/run"))
    dirs = {i: _checkpoint(tmp_path, i) for i in range(1, 4)}

    def covering(directory: Path) -> dict:
        return {rel: {"size": size, "sha256": None} for rel, size in payload_inventory(str(directory)).items()}

    elsewhere = destination_identity("old-bucket", "proj/run/iter_000000001", str(credentials))
    write_upload_marker(str(dirs[1]), destination=elsewhere, files=covering(dirs[1]))
    here = destination_identity("bucket", "proj/run/iter_000000002", str(credentials))
    write_upload_marker(str(dirs[2]), destination=here, files=covering(dirs[2]))
    _callback(tmp_path, latest=3, keep_last=1, callbacks=[archive]).on_save_checkpoint_success(iteration=3)
    assert dirs[1].exists(), "archived elsewhere: the new destination has no copy"
    assert not dirs[2].exists(), "archived here and covered: may go"
    assert dirs[3].exists()


def test_a_save_whose_directory_the_checkpointer_did_not_name_prunes_nothing(tmp_path: Path) -> None:
    dirs = {i: _checkpoint(tmp_path, i) for i in range(1, 4)}
    callback = _callback(tmp_path, latest=3, keep_last=1)
    callback.trainer.checkpointer.last_saved_checkpoint_name = None
    callback.on_save_checkpoint_success(iteration=3)
    assert all(dirs[i].exists() for i in (1, 2, 3))


def test_leftovers_numbered_past_the_current_iteration_are_stale_not_newest(tmp_path: Path) -> None:
    """Resumed from iter_4 while iter_8 and iter_9 of the superseded attempt are still there: after the run saves
    iter_6, "newest 2" means iter_5 and iter_6 -- the leftovers go first, the run's own checkpoints stay."""
    dirs = {i: _checkpoint(tmp_path, i) for i in (3, 4, 5, 6, 8, 9)}
    callback = _callback(tmp_path, latest=6, resumed=4, keep_last=2, keep_optimizer_last=1)
    callback.on_save_checkpoint_success(iteration=6)
    assert not dirs[8].exists() and not dirs[9].exists() and not dirs[3].exists()
    assert dirs[4].exists() and (dirs[4] / "optim").exists()  # resume source, protected
    assert dirs[5].exists() and not (dirs[5] / "optim").exists()
    assert dirs[6].exists() and (dirs[6] / "optim").exists()


def test_epoch_saves_are_their_own_family(tmp_path: Path) -> None:
    for epoch in (1, 2, 3):
        directory = tmp_path / f"epoch_{epoch}"
        (directory / "model").mkdir(parents=True)
        (directory / "optim").mkdir()
        (directory / COMPLETION_MARKER).write_text(json.dumps({"components": ["model", "optim"]}))
    iters = {i: _checkpoint(tmp_path, i) for i in (10, 20)}
    callback = _callback(tmp_path, latest=20, saved="epoch_3", keep_last=1, keep_optimizer_last=1)
    callback.on_save_checkpoint_success(iteration=300)
    assert not (tmp_path / "epoch_1").exists() and not (tmp_path / "epoch_2").exists()
    assert (tmp_path / "epoch_3" / "optim").exists()
    assert not iters[10].exists() and iters[20].exists() and (iters[20] / "optim").exists()


def _epoch(root: Path, epoch: int) -> Path:
    directory = root / f"epoch_{epoch}"
    (directory / "model").mkdir(parents=True)
    (directory / "optim").mkdir()
    (directory / COMPLETION_MARKER).write_text(json.dumps({"components": ["model", "optim"]}))
    return directory


def test_epoch_leftovers_past_the_current_epoch_are_stale_not_newest(tmp_path: Path) -> None:
    """The epoch twin of the iteration rule: resumed behind epochs 4 and 5 of a superseded attempt, the run's epoch-3
    save makes "newest 2" epochs 2 and 3; the leftovers go first. An iteration save positions the epoch family
    through `trainer.steps_per_epoch`."""
    epochs = {e: _epoch(tmp_path, e) for e in (1, 2, 3, 4, 5)}
    callback = _callback(tmp_path, latest=300, saved="epoch_3", keep_last=2, keep_optimizer_last=1)
    callback.on_save_checkpoint_success(iteration=300)
    assert not epochs[4].exists() and not epochs[5].exists() and not epochs[1].exists()
    assert epochs[2].exists() and not (epochs[2] / "optim").exists()
    assert epochs[3].exists() and (epochs[3] / "optim").exists()

    later = {e: _epoch(tmp_path / "b", e) for e in (1, 2, 3, 5, 6)}
    _checkpoint(tmp_path / "b", 350)
    callback = _callback(tmp_path / "b", latest=350, steps_per_epoch=100, keep_last=2)
    callback.on_save_checkpoint_success(iteration=350)  # confirmed iter_350: epoch position 3
    assert not later[5].exists() and not later[6].exists() and not later[1].exists()
    assert later[2].exists() and later[3].exists()

    unknown = {e: _epoch(tmp_path / "c", e) for e in (1, 2, 5)}
    _checkpoint(tmp_path / "c", 350)
    _callback(tmp_path / "c", latest=350, keep_last=2).on_save_checkpoint_success(iteration=350)  # no epoch clock
    assert not unknown[1].exists() and unknown[2].exists() and unknown[5].exists(), "no leftover is called stale"

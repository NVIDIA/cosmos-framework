# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""DCP integration tests for DistributedCheckpointer through the VFM-side VLM path.

The save/restore test lives next to ``dcp.py`` because it validates DCP save/restore
behavior, but it intentionally launches ``scripts.train`` to exercise the full VLM
training wiring: optimizer state, scheduler state, trainer/RNG state, and dataloader
callback state.

``TestAsyncSaveConfirmation`` is a unit test rather than part of that run: when an async
save is confirmed is a queue-handling question, and reproducing the case that matters --
a job killed between one save landing and the next starting -- means killing a job.
"""

import json
import pickle
import queue
from collections.abc import Collection
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch

from cosmos_framework.checkpoint import dcp as dcp_module
from cosmos_framework.contracts.state import CheckpointerPort


@pytest.mark.L0
@pytest.mark.parametrize(
    ("keys_to_skip_loading", "expected_warnings"),
    [
        (None, []),
        ([], []),
        (
            ["action2llm"],
            [
                "keys_to_skip_loading=['action2llm']; checkpoint parameters matching these patterns will not be "
                "loaded. Set keys_to_skip_loading=[] to load all matching modules."
            ],
        ),
    ],
)
def test_custom_load_planner_warns_only_for_configured_skip_keys(
    monkeypatch: pytest.MonkeyPatch,
    keys_to_skip_loading: list[str] | None,
    expected_warnings: list[str],
) -> None:
    warnings: list[str] = []

    def capture_warning(message: str) -> None:
        warnings.append(message)

    monkeypatch.setattr(dcp_module.log, "warning", capture_warning)

    dcp_module.CustomLoadPlanner(keys_to_skip_loading=keys_to_skip_loading)

    assert warnings == expected_warnings


@pytest.mark.L0
@pytest.mark.CPU
def test_strict_warm_start_skips_only_the_new_key_and_fails_on_any_other_missing_key(tmp_path: Path) -> None:
    """Strict load with ``keys_to_skip_loading`` exempts only the matching new key (radar5 warm start)."""
    from torch.distributed.checkpoint import CheckpointException, load, save

    checkpoint_id = str(tmp_path / "model")
    save({"net.weight": torch.full((2,), 3.0)}, checkpoint_id=checkpoint_id, no_dist=True)

    # The checkpoint lacks only the skipped per-sensor embedding: the load succeeds and fills every other key.
    state = {"net.weight": torch.zeros(2), "net.radar_sensor_embed": torch.zeros(5)}
    planner = dcp_module.CustomLoadPlanner(allow_partial_load=False, keys_to_skip_loading=["radar_sensor_embed"])
    load(state, checkpoint_id=checkpoint_id, planner=planner, no_dist=True)
    assert torch.equal(state["net.weight"], torch.full((2,), 3.0))
    assert torch.equal(state["net.radar_sensor_embed"], torch.zeros(5))

    # A different missing key is not exempted and must raise.
    state = {
        "net.weight": torch.zeros(2),
        "net.radar_sensor_embed": torch.zeros(5),
        "net.other_new_weight": torch.zeros(2),
    }
    planner = dcp_module.CustomLoadPlanner(allow_partial_load=False, keys_to_skip_loading=["radar_sensor_embed"])
    with pytest.raises(CheckpointException, match="Missing key in checkpoint state_dict: net.other_new_weight"):
        load(state, checkpoint_id=checkpoint_id, planner=planner, no_dist=True)


@pytest.mark.L0
def test_optimizer_load_preparation_reaches_inner_optimizer() -> None:
    inner_optimizer = SimpleNamespace(prepare_state_dict_for_checkpoint_load=mock.Mock())
    optimizer = SimpleNamespace(optimizers=[inner_optimizer])
    state_dict = {"state.net.head.step": 0}
    checkpoint_keys = {"state.net.head.exp_avg"}

    dcp_module._prepare_optimizer_state_dict_for_load(optimizer, state_dict, checkpoint_keys)

    inner_optimizer.prepare_state_dict_for_checkpoint_load.assert_called_once_with(state_dict, checkpoint_keys)


def _async_checkpointer(*results: dcp_module.SaveDone) -> dcp_module.DistributedCheckpointer:
    """An async-mode checkpointer with ``results`` already reported by the background writer.

    Built without ``__init__``, which spawns the background process and needs a live process
    group. A ``queue.Queue`` stands in for the multiprocessing queue: both raise
    ``queue.Empty`` for an absent result, which is the only behavior these tests turn on.
    """
    checkpointer = object.__new__(dcp_module.DistributedCheckpointer)
    checkpointer.ssd_snapshot = None
    checkpointer.mapped_snapshot = None
    checkpointer.async_mode = dcp_module.AsyncMode.ASYNC_WITH_PINNED_MEM
    checkpointer.callbacks = mock.MagicMock()
    checkpointer.mp_queue_recv = queue.Queue()
    # Set by _checkpoint_async_with_pinned_memory once a state dict has been handed over.
    checkpointer.checkpoint_in_progress = True
    checkpointer.deferred_save_failure = None
    for result in results:
        checkpointer.mp_queue_recv.put(result)
    return checkpointer


def _resume_checkpointer(save_dirname: str) -> dcp_module.DistributedCheckpointer:
    """A DistributedCheckpointer with only what same-job resume reads: a local save directory, no object store."""
    checkpointer = object.__new__(dcp_module.DistributedCheckpointer)
    checkpointer.ssd_snapshot = None
    checkpointer.mapped_snapshot = None
    checkpointer._local_dirname = save_dirname  # save_dirname (a property) resolves to it without an object store
    checkpointer.save_to_object_store = False
    checkpointer.save_s3_backend_key = None
    checkpointer.config_checkpoint = SimpleNamespace(save_to_object_store=SimpleNamespace(bucket=""))
    checkpointer.load_path = ""
    checkpointer.keys_not_to_resume = []
    return checkpointer


@pytest.mark.L0
@pytest.mark.CPU
def test_latest_checkpoint_update_preserves_previous_pointer_on_failure(tmp_path: Path) -> None:
    checkpointer = _resume_checkpointer(str(tmp_path / "checkpoints"))
    pointer = Path(checkpointer.save_dirname) / "latest_checkpoint.txt"
    checkpointer._write_latest_checkpoint_file("iter_000000010")

    def interrupted_replace(source: str, destination: str) -> None:
        assert Path(source).parent == pointer.parent
        assert Path(source).read_text() == "iter_000000020\n"
        assert destination == str(pointer)
        assert checkpointer.latest_checkpoint_name() == "iter_000000010"
        raise OSError("Interrupted before pointer replacement")

    with mock.patch.object(dcp_module.os, "replace", side_effect=interrupted_replace):
        with pytest.raises(OSError, match="Interrupted before pointer replacement"):
            checkpointer._write_latest_checkpoint_file("iter_000000020")

    assert checkpointer.latest_checkpoint_name() == "iter_000000010"
    checkpointer._write_latest_checkpoint_file("iter_000000020")
    assert checkpointer.latest_checkpoint_name() == "iter_000000020"
    assert list(pointer.parent.iterdir()) == [pointer]


@pytest.mark.L0
def test_ssd_worker_repeated_saves_and_failure_do_not_corrupt_latest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpointer = _resume_checkpointer(str(tmp_path / "checkpoints"))
    checkpointer.config_checkpoint.dcp_staging_chunk_bytes = 4096
    checkpointer.async_mode = dcp_module.AsyncMode.ASYNC_WITH_SSD
    checkpointer.callbacks = None
    stager = dcp_module.SSDStager(tmp_path / "staging", 0, 4096)
    try:
        for iteration in (1, 2, 3):
            name = f"iter_{iteration:09}"
            output = Path(checkpointer.save_dirname) / name
            state = {
                "model": ({"weight": torch.full((4096,), float(iteration))}, str(output / "model")),  # [4096]
                "optim": ({"moment": torch.full((4096,), 2.0 * iteration)}, str(output / "optim")),  # [4096]
                "trainer": ({"iteration": iteration}, str(output / "trainer")),
            }
            snapshot = stager.stage(state)
            checkpointer.ssd_snapshot = snapshot
            mapped = dcp_module.MappedSnapshot(snapshot)
            checkpointer.mapped_snapshot = mapped
            try:
                if iteration == 3:

                    def fail_write(*args: Any, **kwargs: Any) -> None:
                        raise OSError("injected SSD writer failure")

                    monkeypatch.setattr(dcp_module.SSDStreamingWriter, "_write_data", fail_write)
                    with pytest.raises(dcp_module.dcp.CheckpointException, match="injected SSD writer failure"):
                        checkpointer.save_state_dict_worker(mapped.state, name)
                    assert not (output / dcp_module.COMPLETION_MARKER).exists()
                    assert (output / dcp_module.SAVING_MARKER).exists()
                else:
                    checkpointer.save_state_dict_worker(mapped.state, name)
                    assert (output / dcp_module.COMPLETION_MARKER).exists()
                    assert not (output / dcp_module.SAVING_MARKER).exists()
                    restored = {"weight": torch.zeros(4096)}  # [4096]
                    dcp_module.dcp.load(restored, checkpoint_id=output / "model")
                    torch.testing.assert_close(restored["weight"], state["model"][0]["weight"], rtol=0, atol=0)
            finally:
                mapped.close()
                checkpointer.mapped_snapshot = None
                checkpointer._report_save_result(dcp_module.SaveDone(iteration, 0.0, iteration != 3))
            assert not snapshot.directory.exists()
        assert (Path(checkpointer.save_dirname) / "latest_checkpoint.txt").read_text().strip() == "iter_000000002"
    finally:
        stager.close()


def _write_checkpoint(
    save_dirname,
    name: str,
    committed: tuple[str, ...],
    components: tuple[str, ...] = ("model", "optim", "scheduler", "trainer"),
    marker: bool = False,
) -> None:
    """A checkpoint directory with real DCP ``.metadata`` files (one shard per component) for ``committed``."""
    from torch.distributed.checkpoint.filesystem import _StorageInfo
    from torch.distributed.checkpoint.metadata import Metadata, MetadataIndex

    for key in components:
        part = save_dirname / name / key
        part.mkdir(parents=True)
        (part / "__0_0.distcp").write_bytes(b"shard")
        if key in committed:
            metadata = Metadata(
                state_dict_metadata={}, storage_data={MetadataIndex(f"{key}.w"): _StorageInfo("__0_0.distcp", 0, 5)}
            )
            (part / ".metadata").write_bytes(pickle.dumps(metadata))
    if marker:
        (save_dirname / name / dcp_module.COMPLETION_MARKER).write_text(json.dumps({"components": sorted(components)}))


@pytest.mark.L0
class TestResumeFromCompleteCheckpoint:
    """Same-job resume loads only a checkpoint that finished saving and still has its files.

    DCP writes a component's ``.metadata`` after all ranks have written their shards, and a save now records its
    components in ``checkpoint_complete.json`` before ``latest_checkpoint.txt`` moves. A pointer that names an
    unusable checkpoint falls back to the newest complete one before it rather than failing inside DCP on every
    restart.
    """

    ALL = ("model", "optim", "scheduler", "trainer")

    def test_complete_latest_is_used(self, tmp_path) -> None:
        _write_checkpoint(tmp_path, "iter_000001000", self.ALL)
        _write_checkpoint(tmp_path, "iter_000002000", self.ALL, marker=True)
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000002000\n")

        keys, source = _resume_checkpointer(str(tmp_path)).keys_to_resume_during_load()

        assert source.path == str(tmp_path / "iter_000002000")
        assert not source.warm_start
        assert set(keys) == set(dcp_module.DistributedCheckpointer.CHECKPOINT_KEYS)

    def test_incomplete_latest_falls_back_to_newest_complete(self, tmp_path) -> None:
        _write_checkpoint(tmp_path, "iter_000001000", self.ALL)
        _write_checkpoint(tmp_path, "iter_000002000", self.ALL)
        _write_checkpoint(tmp_path, "iter_000003000", ("model", "optim", "scheduler"))  # trainer never committed
        _write_checkpoint(tmp_path, "iter_000004000", ())  # a later save that never finished is never considered
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000003000\n")

        _, source = _resume_checkpointer(str(tmp_path)).keys_to_resume_during_load()

        assert source.path == str(tmp_path / "iter_000002000")

    def test_marker_lists_components_that_have_not_been_created(self, tmp_path) -> None:
        _write_checkpoint(tmp_path, "iter_000001000", self.ALL, marker=True)
        _write_checkpoint(tmp_path, "iter_000002000", ("model",), components=("model",))  # killed before optim
        (tmp_path / "iter_000002000" / dcp_module.COMPLETION_MARKER).write_text(json.dumps({"components": self.ALL}))
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000002000\n")

        _, source = _resume_checkpointer(str(tmp_path)).keys_to_resume_during_load()

        assert source.path == str(tmp_path / "iter_000001000")

    def test_distillation_layout_is_accepted(self, tmp_path) -> None:
        layout = ("model", "trainer", "optim_net", "optim_fake_score", "scheduler_net", "scheduler_fake_score")
        _write_checkpoint(tmp_path, "iter_000001000", layout, components=layout)  # legacy: no marker
        _write_checkpoint(tmp_path, "iter_000002000", layout, components=layout, marker=True)
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000002000\n")
        checkpointer = _resume_checkpointer(str(tmp_path))

        assert checkpointer.keys_to_resume_during_load()[1].path == str(tmp_path / "iter_000002000")
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000001000\n")
        assert checkpointer.keys_to_resume_during_load()[1].path == str(tmp_path / "iter_000001000")

    def test_fallback_skips_deleting_and_shard_less_checkpoints(self, tmp_path) -> None:
        _write_checkpoint(tmp_path, "iter_000001000", self.ALL)
        _write_checkpoint(tmp_path, "iter_000002000", self.ALL)
        (tmp_path / "iter_000002000" / "model" / "__0_0.distcp").unlink()  # .metadata kept, shard deleted
        _write_checkpoint(tmp_path, "iter_000003000", self.ALL)
        (tmp_path / "iter_000003000" / dcp_module.DELETING_MARKER).write_text("{}")  # retention deletion interrupted
        _write_checkpoint(tmp_path, "iter_000004000", ("model",))
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000004000\n")

        _, source = _resume_checkpointer(str(tmp_path)).keys_to_resume_during_load()

        assert source.path == str(tmp_path / "iter_000001000")

    def test_pointer_target_with_a_lost_shard_falls_back(self, tmp_path) -> None:
        _write_checkpoint(tmp_path, "iter_000001000", self.ALL, marker=True)
        _write_checkpoint(tmp_path, "iter_000002000", self.ALL, marker=True)
        (tmp_path / "iter_000002000" / "optim" / "__0_0.distcp").unlink()  # marker and .metadata kept
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000002000\n")

        _, source = _resume_checkpointer(str(tmp_path)).keys_to_resume_during_load()

        assert source.path == str(tmp_path / "iter_000001000")

    def test_save_killed_before_later_components_exist_is_rejected(self, tmp_path) -> None:
        _write_checkpoint(tmp_path, "iter_000001000", self.ALL)
        _write_checkpoint(tmp_path, "iter_000002000", ("model",), components=("model",))  # optim/ never created
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000003000\n")  # its directory is gone entirely

        _, source = _resume_checkpointer(str(tmp_path)).keys_to_resume_during_load()

        assert source.path == str(tmp_path / "iter_000001000")

    def test_truncated_shard_is_rejected(self, tmp_path) -> None:
        _write_checkpoint(tmp_path, "iter_000001000", self.ALL, marker=True)
        _write_checkpoint(tmp_path, "iter_000002000", self.ALL, marker=True)
        (tmp_path / "iter_000002000" / "model" / "__0_0.distcp").write_bytes(b"s")  # .metadata places 5 bytes in it
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000002000\n")

        _, source = _resume_checkpointer(str(tmp_path)).keys_to_resume_during_load()

        assert source.path == str(tmp_path / "iter_000001000")

    def test_unreadable_metadata_skips_the_candidate(self, tmp_path) -> None:
        _write_checkpoint(tmp_path, "iter_000001000", self.ALL)
        _write_checkpoint(tmp_path, "iter_000002000", self.ALL)
        (tmp_path / "iter_000002000" / "trainer" / ".metadata").write_bytes(b"not a pickle")
        _write_checkpoint(tmp_path, "iter_000003000", ())
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000003000\n")

        _, source = _resume_checkpointer(str(tmp_path)).keys_to_resume_during_load()

        assert source.path == str(tmp_path / "iter_000001000")

    def test_only_rank_zero_checks_and_the_choice_is_broadcast(self, tmp_path, monkeypatch) -> None:
        checkpointer = _resume_checkpointer(str(tmp_path))
        chosen = checkpointer._same_job_load_source(str(tmp_path / "iter_000001000"))
        calls = []
        monkeypatch.setattr(dcp_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dcp_module.dist, "get_world_size", lambda: 4)
        monkeypatch.setattr(checkpointer, "_select_complete_same_job_source", lambda name: calls.append(name) or chosen)

        def broadcast_from_rank0(objects, src):
            assert src == 0
            objects[0] = chosen

        monkeypatch.setattr(dcp_module.dist, "broadcast_object_list", broadcast_from_rank0)
        monkeypatch.setattr(dcp_module.dist, "get_rank", lambda: 3)
        assert checkpointer._complete_same_job_source("iter_000002000") == chosen
        assert calls == []  # rank 3 never touches storage
        monkeypatch.setattr(dcp_module.dist, "get_rank", lambda: 0)
        monkeypatch.setattr(dcp_module.dist, "broadcast_object_list", lambda objects, src: None)
        assert checkpointer._complete_same_job_source("iter_000002000") == chosen
        assert calls == ["iter_000002000"]

    def test_rank_zero_failure_is_raised_on_every_rank(self, tmp_path, monkeypatch) -> None:
        checkpointer = _resume_checkpointer(str(tmp_path))
        monkeypatch.setattr(dcp_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dcp_module.dist, "get_world_size", lambda: 2)
        monkeypatch.setattr(dcp_module.dist, "get_rank", lambda: 1)

        def broadcast_error(objects, src):
            objects[0] = RuntimeError("RuntimeError: nothing complete")

        monkeypatch.setattr(dcp_module.dist, "broadcast_object_list", broadcast_error)
        with pytest.raises(RuntimeError, match="nothing complete"):
            checkpointer._complete_same_job_source("iter_000002000")

    def test_completion_waits_for_every_rank(self, tmp_path, monkeypatch) -> None:
        checkpointer = _resume_checkpointer(str(tmp_path))
        order = []
        monkeypatch.setattr(dcp_module.dcp, "save", lambda *a, **k: order.append("dcp.save"))
        monkeypatch.setattr(checkpointer, "get_storage_writer", lambda path: None)
        monkeypatch.setattr(checkpointer, "_save_as_pkl", lambda obj, path: order.append("pickle"))
        monkeypatch.setattr(dcp_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(dcp_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dcp_module.dist, "barrier", lambda: order.append("barrier"))
        monkeypatch.setattr(dcp_module.dist, "get_backend", lambda: "gloo")
        monkeypatch.setattr(dcp_module.dist, "get_world_size", lambda: 2)
        # The wait for the saving marker is the cross-rank agreement on its outcome; no rank fails here.
        monkeypatch.setattr(dcp_module.dist, "all_reduce", lambda *args, **kwargs: order.append("agree"))
        monkeypatch.setattr(checkpointer, "_write_latest_checkpoint_file", lambda name: order.append("latest"))
        monkeypatch.setattr(
            checkpointer, "_write_checkpoint_marker", lambda name, marker, content: order.append(marker)
        )
        monkeypatch.setattr(
            checkpointer, "_remove_checkpoint_marker", lambda name, marker: order.append(f"rm {marker}")
        )

        checkpointer.save_state_dict_worker({"model": ({}, "x"), "dataloader": ({}, "y")}, "iter_000000010")

        saving, complete = dcp_module.SAVING_MARKER, dcp_module.COMPLETION_MARKER
        assert order == [saving, "agree", "dcp.save", "pickle", "barrier", complete, f"rm {saving}", "latest"]

    def test_async_save_marks_before_writing_dataloader_pickles(self, tmp_path, monkeypatch) -> None:
        checkpointer = _resume_checkpointer(str(tmp_path))
        checkpointer.async_mode = dcp_module.AsyncMode.ASYNC_WITH_PINNED_MEM
        checkpointer.callbacks = None
        order = []
        stub = SimpleNamespace(state_dict=lambda: {})
        monkeypatch.setattr(checkpointer, "_wait_for_previous_async_checkpoint", lambda: None)
        monkeypatch.setattr(dcp_module, "ModelWrapper", lambda model: stub)
        monkeypatch.setattr(dcp_module, "get_rand_state_dict", lambda: {})
        monkeypatch.setattr(dcp_module.dist, "get_rank", lambda: 0)
        monkeypatch.setattr(
            dcp_module, "_DataloaderWrapper", lambda callbacks: SimpleNamespace(has_state=lambda: True, state_dict=dict)
        )
        monkeypatch.setattr(dcp_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(
            checkpointer, "_write_checkpoint_marker", lambda name, marker, content: order.append(marker)
        )
        monkeypatch.setattr(checkpointer, "_save_as_pkl", lambda obj, path: order.append("pickle"))
        monkeypatch.setattr(checkpointer, "_checkpoint_async_with_pinned_memory", lambda name, d: order.append("async"))

        checkpointer.save(None, stub, stub, stub, iteration=10)

        assert order == [dcp_module.SAVING_MARKER, "pickle", "async"]

    def test_cut_short_dataloader_pickle_is_rejected(self, tmp_path) -> None:
        _write_checkpoint(tmp_path, "iter_000001000", self.ALL)
        _write_checkpoint(tmp_path, "iter_000002000", self.ALL)
        for name in ("iter_000001000", "iter_000002000"):
            (tmp_path / name / "dataloader").mkdir()
            (tmp_path / name / "dataloader" / "rank_0.pkl").write_bytes(pickle.dumps({"epoch": 3}))
        (tmp_path / "iter_000002000" / "dataloader" / "rank_1.pkl").write_bytes(pickle.dumps({"epoch": 3})[:-4])
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000002000\n")
        checkpointer = _resume_checkpointer(str(tmp_path))

        assert checkpointer.keys_to_resume_during_load()[1].path == str(tmp_path / "iter_000001000")

        # A cut that happens to end on a "." inside a string payload is caught too.
        full = pickle.dumps({"shards": "shard.tar"})
        (tmp_path / "iter_000002000" / "dataloader" / "rank_1.pkl").write_bytes(full[: full.index(b".tar") + 1])
        assert checkpointer.keys_to_resume_during_load()[1].path == str(tmp_path / "iter_000001000")

    def test_missing_rank_pickle_is_rejected(self, tmp_path) -> None:
        state = pickle.dumps({"epoch": 3})
        _write_checkpoint(tmp_path, "iter_000001000", self.ALL)
        _write_checkpoint(tmp_path, "iter_000002000", self.ALL, marker=True)
        _write_checkpoint(tmp_path, "iter_000003000", self.ALL)
        for name, ranks in (("iter_000001000", (0, 1, 2)), ("iter_000002000", (0,)), ("iter_000003000", (0, 2))):
            (tmp_path / name / "dataloader").mkdir()
            for rank in ranks:
                (tmp_path / name / "dataloader" / f"rank_{rank}.pkl").write_bytes(state)
        marker = tmp_path / "iter_000002000" / dcp_module.COMPLETION_MARKER
        marker.write_text(json.dumps({"components": list(self.ALL), "world_size": 2}))  # rank 1 never wrote
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000003000\n")  # legacy, rank 1 missing in the middle

        _, source = _resume_checkpointer(str(tmp_path)).keys_to_resume_during_load()

        assert source.path == str(tmp_path / "iter_000001000")

    def test_stale_pickles_of_ranks_beyond_the_recorded_save_are_ignored(self, tmp_path) -> None:
        """A one-rank save over a directory a two-rank run had written (replay after a fallback) leaves the old
        rank_1.pkl behind, cut short here. Resume never reads it, so the complete one-rank save is used."""
        _write_checkpoint(tmp_path, "iter_000001000", self.ALL)
        _write_checkpoint(tmp_path, "iter_000002000", self.ALL, marker=True)
        for name in ("iter_000001000", "iter_000002000"):
            (tmp_path / name / "dataloader").mkdir()
            (tmp_path / name / "dataloader" / "rank_0.pkl").write_bytes(pickle.dumps({"epoch": 3}))
        (tmp_path / "iter_000002000" / "dataloader" / "rank_1.pkl").write_bytes(pickle.dumps({"epoch": 2})[:-4])
        marker = tmp_path / "iter_000002000" / dcp_module.COMPLETION_MARKER
        marker.write_text(json.dumps({"components": list(self.ALL), "world_size": 1}))
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000002000\n")

        _, source = _resume_checkpointer(str(tmp_path)).keys_to_resume_during_load()

        assert source.path == str(tmp_path / "iter_000002000")

    @pytest.mark.parametrize("distillation", [False, True])
    def test_a_rank_beyond_the_recorded_save_does_not_load_a_stale_pickle(
        self, tmp_path, monkeypatch, distillation
    ) -> None:
        """Resuming that one-rank save with two ranks: rank 1 did not write it, so the stale rank_1.pkl is not loaded
        (as the resume check ignores it); rank 1 starts without dataloader state, as with no file. The same holds for
        the distillation checkpointer's loader."""
        _write_checkpoint(tmp_path, "iter_000002000", self.ALL, marker=True)
        (tmp_path / "iter_000002000" / "dataloader").mkdir()
        (tmp_path / "iter_000002000" / "dataloader" / "rank_0.pkl").write_bytes(pickle.dumps({"epoch": 3}))
        (tmp_path / "iter_000002000" / "dataloader" / "rank_1.pkl").write_bytes(pickle.dumps({"epoch": 2})[:-4])
        marker = tmp_path / "iter_000002000" / dcp_module.COMPLETION_MARKER
        marker.write_text(json.dumps({"components": list(self.ALL), "world_size": 1}))
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000002000\n")
        checkpointer = _resume_checkpointer(str(tmp_path))
        _, source = checkpointer.keys_to_resume_during_load()
        if distillation:
            from cosmos_framework.checkpoint.interactive import distill as dcp_distill

            checkpointer.__class__ = dcp_distill.DistributedCheckpointer
            monkeypatch.setattr(dcp_distill, "_DataloaderWrapper", lambda callbacks: wrapper)
            monkeypatch.setattr(dcp_distill.dist, "barrier", lambda: None)
        checkpointer.callbacks = None
        checkpointer.config_checkpoint = SimpleNamespace(strict_resume=True, keys_to_skip_loading=[])
        monkeypatch.setattr(checkpointer, "keys_to_resume_during_load", lambda: ({"dataloader"}, source))
        monkeypatch.setattr(checkpointer, "_check_checkpoint_exists", lambda source: None)
        monkeypatch.setattr(checkpointer, "get_storage_reader", lambda path, source: None)
        monkeypatch.setattr(dcp_module.dist, "barrier", lambda: None)
        loaded: list[dict] = []
        wrapper = SimpleNamespace(has_state=lambda: True, load_state_dict=loaded.append)
        monkeypatch.setattr(dcp_module, "_DataloaderWrapper", lambda callbacks: wrapper)
        model = SimpleNamespace(model_dict=dict)
        for rank, expected in ((0, [{"epoch": 3}]), (1, [])):
            loaded.clear()
            monkeypatch.setattr(dcp_module.dist, "get_rank", lambda rank=rank: rank)
            checkpointer.load(model=model)
            assert loaded == expected

    def test_a_rank_beyond_the_recorded_save_takes_a_saved_rank_state_when_the_handler_accepts_one(
        self, tmp_path, monkeypatch
    ) -> None:
        """With a handler that accepts another rank's state (``accepts_other_rank_state``), rank 1 of a resume that has more
        ranks than the one-rank save resumes from the saved rank 0's state, never from the stale rank_1.pkl."""
        _write_checkpoint(tmp_path, "iter_000002000", self.ALL, marker=True)
        (tmp_path / "iter_000002000" / "dataloader").mkdir()
        (tmp_path / "iter_000002000" / "dataloader" / "rank_0.pkl").write_bytes(
            pickle.dumps({"epoch": 3, "world_size": 1})
        )
        (tmp_path / "iter_000002000" / "dataloader" / "rank_1.pkl").write_bytes(pickle.dumps({"epoch": 2})[:-4])
        marker = tmp_path / "iter_000002000" / dcp_module.COMPLETION_MARKER
        marker.write_text(json.dumps({"components": list(self.ALL), "world_size": 1}))
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000002000\n")
        checkpointer = _resume_checkpointer(str(tmp_path))
        _, source = checkpointer.keys_to_resume_during_load()
        checkpointer.callbacks = None
        checkpointer.config_checkpoint = SimpleNamespace(strict_resume=True, keys_to_skip_loading=[])
        monkeypatch.setattr(checkpointer, "keys_to_resume_during_load", lambda: ({"dataloader"}, source))
        monkeypatch.setattr(checkpointer, "_check_checkpoint_exists", lambda source: None)
        monkeypatch.setattr(checkpointer, "get_storage_reader", lambda path, source: None)
        monkeypatch.setattr(dcp_module.dist, "barrier", lambda: None)
        loaded: list[dict] = []
        wrapper = SimpleNamespace(
            has_state=lambda: True,
            load_state_dict=loaded.append,
            _callback=SimpleNamespace(accepts_other_rank_state=True),
        )
        monkeypatch.setattr(dcp_module, "_DataloaderWrapper", lambda callbacks: wrapper)
        model = SimpleNamespace(model_dict=dict)
        for rank in (0, 1):
            loaded.clear()
            monkeypatch.setattr(dcp_module.dist, "get_rank", lambda rank=rank: rank)
            checkpointer.load(model=model)
            assert loaded == [{"epoch": 3, "world_size": 1}]

    def test_missing_trailing_rank_pickle_in_an_older_checkpoint_is_rejected(self, tmp_path) -> None:
        from torch.distributed.checkpoint.filesystem import _StorageInfo
        from torch.distributed.checkpoint.metadata import Metadata, MetadataIndex

        state = pickle.dumps({"epoch": 3})
        for name, ranks in (("iter_000001000", (0, 1)), ("iter_000002000", (0,))):  # no completion markers
            _write_checkpoint(tmp_path, name, self.ALL)
            trainer = Metadata(
                state_dict_metadata={"iteration": None, "rng_state_0.torch": None, "rng_state_1.torch": None},
                storage_data={MetadataIndex("trainer.w"): _StorageInfo("__0_0.distcp", 0, 5)},
            )
            (tmp_path / name / "trainer" / ".metadata").write_bytes(pickle.dumps(trainer))
            (tmp_path / name / "dataloader").mkdir()
            for rank in ranks:
                (tmp_path / name / "dataloader" / f"rank_{rank}.pkl").write_bytes(state)
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000002000\n")

        _, source = _resume_checkpointer(str(tmp_path)).keys_to_resume_during_load()

        assert source.path == str(tmp_path / "iter_000001000")

    def test_markers_match_the_retention_callback(self) -> None:
        from cosmos_framework.callbacks import wall_clock_checkpoint

        assert dcp_module.DELETING_MARKER == wall_clock_checkpoint.DELETING_MARKER
        assert dcp_module.SAVING_MARKER == wall_clock_checkpoint.SAVING_MARKER

    def test_fallback_is_recorded_for_retention(self, tmp_path) -> None:
        _write_checkpoint(tmp_path, "iter_000001000", self.ALL, marker=True)
        _write_checkpoint(tmp_path, "iter_000002000", self.ALL, marker=True)
        (tmp_path / "iter_000002000" / dcp_module.SAVING_MARKER).write_text("{}")
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000002000\n")
        checkpointer = _resume_checkpointer(str(tmp_path))

        checkpointer.keys_to_resume_during_load()

        assert checkpointer.resumed_checkpoint_path == str(tmp_path / "iter_000001000")

    def test_no_complete_checkpoint_raises_with_the_reason(self, tmp_path) -> None:
        _write_checkpoint(tmp_path, "iter_000001000", ("model",))
        _write_checkpoint(tmp_path, "iter_000002000", ())
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000002000\n")

        with pytest.raises(RuntimeError, match="none of the 1 earlier iter_"):
            _resume_checkpointer(str(tmp_path)).keys_to_resume_during_load()

    def test_epoch_checkpoints_fall_back_among_epochs_only(self, tmp_path) -> None:
        _write_checkpoint(tmp_path, "epoch_1", self.ALL)
        _write_checkpoint(tmp_path, "iter_000000500", self.ALL)
        _write_checkpoint(tmp_path, "epoch_2", ("model",))
        (tmp_path / "latest_checkpoint.txt").write_text("epoch_2\n")

        _, source = _resume_checkpointer(str(tmp_path)).keys_to_resume_during_load()

        assert source.path == str(tmp_path / "epoch_1")

    def test_save_writes_the_completion_marker_before_the_pointer(self, tmp_path, monkeypatch) -> None:
        checkpointer = _resume_checkpointer(str(tmp_path))
        order = []
        monkeypatch.setattr(dcp_module.dcp, "save", lambda *a, **k: order.append("dcp.save"))
        monkeypatch.setattr(checkpointer, "get_storage_writer", lambda path: None)
        monkeypatch.setattr(dcp_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(checkpointer, "_write_latest_checkpoint_file", lambda name: order.append(f"latest {name}"))
        (tmp_path / "iter_000000010").mkdir()

        checkpointer.save_state_dict_worker(
            {"model": ({}, str(tmp_path / "iter_000000010" / "model")), "optim": ({}, "x")}, "iter_000000010"
        )

        marker = json.loads((tmp_path / "iter_000000010" / dcp_module.COMPLETION_MARKER).read_text())
        assert marker == {"components": ["model", "optim"], "world_size": 1}
        assert not (tmp_path / "iter_000000010" / dcp_module.SAVING_MARKER).exists()
        assert order == ["dcp.save", "dcp.save", "latest iter_000000010"]

    def test_save_marks_the_directory_while_writing(self, tmp_path, monkeypatch) -> None:
        checkpointer = _resume_checkpointer(str(tmp_path))
        seen = []
        saving = tmp_path / "iter_000000010" / dcp_module.SAVING_MARKER
        monkeypatch.setattr(dcp_module.dcp, "save", lambda *a, **k: seen.append(saving.exists()))
        monkeypatch.setattr(checkpointer, "get_storage_writer", lambda path: None)
        monkeypatch.setattr(dcp_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(checkpointer, "_write_latest_checkpoint_file", lambda name: None)

        checkpointer.save_state_dict_worker({"model": ({}, "x"), "optim": ({}, "y")}, "iter_000000010")

        assert seen == [True, True]

    def test_half_replaced_checkpoint_is_rejected(self, tmp_path) -> None:
        _write_checkpoint(tmp_path, "iter_000001000", self.ALL, marker=True)
        _write_checkpoint(tmp_path, "iter_000002000", self.ALL, marker=True)  # old marker + .metadata still there
        (tmp_path / "iter_000002000" / dcp_module.SAVING_MARKER).write_text("{}")  # a re-save was killed
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000002000\n")

        _, source = _resume_checkpointer(str(tmp_path)).keys_to_resume_during_load()

        assert source.path == str(tmp_path / "iter_000001000")

    @pytest.mark.parametrize(
        "content",
        [{"components": []}, {"components": None}, {"components": "model"}, {"components": ["model", 3]}, {}, []],
        ids=["empty", "null", "string", "non-string-name", "no-components", "not-an-object"],
    )
    def test_damaged_completion_marker_makes_the_checkpoint_unusable(self, tmp_path, content) -> None:
        _write_checkpoint(tmp_path, "iter_000001000", self.ALL, marker=True)
        _write_checkpoint(tmp_path, "iter_000002000", ("model", "optim", "scheduler"))  # trainer never committed
        (tmp_path / "iter_000002000" / dcp_module.COMPLETION_MARKER).write_text(json.dumps(content))
        _write_checkpoint(tmp_path, "iter_000003000", ("model",), marker=True)
        checkpointer = _resume_checkpointer(str(tmp_path))

        for pointer in ("iter_000002000", "iter_000003000"):  # damaged pointer target, then damaged fallback candidate
            (tmp_path / "latest_checkpoint.txt").write_text(f"{pointer}\n")
            assert checkpointer.keys_to_resume_during_load()[1].path == str(tmp_path / "iter_000001000")

    def test_distillation_save_killed_between_schedulers_is_rejected(self, tmp_path) -> None:
        layout = ("model", "trainer", "optim_net", "optim_fake_score", "scheduler_net", "scheduler_fake_score")
        _write_checkpoint(tmp_path, "iter_000001000", layout, components=layout)
        partial = layout[:-1]  # scheduler_fake_score never created
        _write_checkpoint(tmp_path, "iter_000002000", partial, components=partial)
        (tmp_path / "latest_checkpoint.txt").write_text("iter_000003000\n")

        _, source = _resume_checkpointer(str(tmp_path)).keys_to_resume_during_load()

        assert source.path == str(tmp_path / "iter_000001000")


@pytest.mark.L0
class TestAsyncSaveConfirmation:
    """A background save is confirmed when it lands, not when the next save drains it.

    Confirmation is what dispatches ``on_save_checkpoint_success``, which drives OneLogger's
    productive-iteration count and lets wall-clock retention advance. Deferring it to the
    next save meant a job killed in between (preemption, cancellation, timeout, node
    failure) never credited a checkpoint that was already durable on disk.
    """

    def test_poll_confirms_a_landed_save(self) -> None:
        checkpointer = _async_checkpointer(dcp_module.SaveDone(58500, 124.5, True))

        checkpointer.poll_async_save()

        checkpointer.callbacks.on_save_checkpoint_success.assert_called_once_with(iteration=58500, elapsed_time=124.5)
        assert checkpointer.checkpoint_in_progress is False

    def test_poll_leaves_a_save_that_is_still_writing(self) -> None:
        checkpointer = _async_checkpointer()

        checkpointer.poll_async_save()

        checkpointer.callbacks.on_save_checkpoint_success.assert_not_called()
        assert checkpointer.checkpoint_in_progress is True

    def test_the_next_wait_does_not_confirm_the_same_save_twice(self) -> None:
        """The blocking drain at the top of the next save must find nothing left to do."""
        checkpointer = _async_checkpointer(dcp_module.SaveDone(58500, 124.5, True))

        checkpointer.poll_async_save()
        checkpointer._wait_for_previous_async_checkpoint()

        checkpointer.callbacks.on_save_checkpoint_success.assert_called_once()

    def test_poll_defers_a_failed_save_instead_of_ending_the_job(self) -> None:
        """Each rank polls its own writer, so raising here would strand the ranks still writing."""
        failure = dcp_module.SaveDone(58500, 3.0, False)
        checkpointer = _async_checkpointer(failure)

        checkpointer.poll_async_save()

        checkpointer.callbacks.on_save_checkpoint_success.assert_not_called()
        assert checkpointer.deferred_save_failure is failure
        assert checkpointer.checkpoint_in_progress is True

    def test_a_deferred_failure_ends_the_job_at_the_next_save(self) -> None:
        """Where every rank adjudicates the same save at the same iteration."""
        checkpointer = _async_checkpointer(dcp_module.SaveDone(58500, 3.0, False))
        checkpointer.poll_async_save()
        checkpointer.mp_queue_recv = mock.MagicMock()

        with pytest.raises(RuntimeError, match="Previous checkpoint save failed"):
            checkpointer._wait_for_previous_async_checkpoint()

        # The verdict came from the deferred result, not from a second read of the queue.
        checkpointer.mp_queue_recv.get.assert_not_called()
        assert checkpointer.deferred_save_failure is None

    def test_a_deferred_failure_stops_the_poll_from_probing_the_queue(self) -> None:
        checkpointer = _async_checkpointer(dcp_module.SaveDone(58500, 3.0, False))
        checkpointer.poll_async_save()
        checkpointer.mp_queue_recv = mock.MagicMock()

        checkpointer.poll_async_save()

        checkpointer.mp_queue_recv.get_nowait.assert_not_called()

    def test_poll_is_inert_when_async_checkpointing_is_off(self) -> None:
        """Neither the queue nor the in-progress flag exists outside async mode."""
        checkpointer = object.__new__(dcp_module.DistributedCheckpointer)
        checkpointer.async_mode = dcp_module.AsyncMode.DISABLED

        checkpointer.poll_async_save()

    def test_an_unreadable_queue_is_left_to_the_blocking_wait(self) -> None:
        """Only that path has the timeout needed to tell a slow save from a dead writer."""
        checkpointer = _async_checkpointer()
        checkpointer.mp_queue_recv = mock.MagicMock()
        checkpointer.mp_queue_recv.get_nowait.side_effect = OSError("handle is closed")

        checkpointer.poll_async_save()

        assert checkpointer.checkpoint_in_progress is True

    def _finalizing_checkpointer(self, *, outstanding: bool, exitcode: int) -> dcp_module.DistributedCheckpointer:
        checkpointer = _async_checkpointer()
        checkpointer.save_thread = None
        checkpointer.ssd_stager = None
        checkpointer.background_listen_socket = None
        checkpointer.checkpoint_in_progress = outstanding
        checkpointer.mp = SimpleNamespace(is_alive=lambda: False, exitcode=exitcode)
        return checkpointer

    def test_finalize_fails_when_the_writer_died_with_a_save_outstanding(self) -> None:
        """A writer that exited (OOM-killed, crashed) after a state dict was handed over never confirms that save.
        With ``save_every=0`` or a run shortened by a termination signal it is the only resumable checkpoint, so a
        quiet finalize would report success without one: it fails instead."""
        checkpointer = self._finalizing_checkpointer(outstanding=True, exitcode=-9)

        with pytest.raises(RuntimeError, match=r"writer exited with a save still outstanding \(exit code -9\)"):
            checkpointer.finalize()

    def test_finalize_is_quiet_when_the_dead_writer_had_nothing_outstanding(self) -> None:
        checkpointer = self._finalizing_checkpointer(outstanding=False, exitcode=0)

        checkpointer.finalize()


@pytest.mark.L0
@pytest.mark.parametrize("resume", [False, True])
def test_checkpoint_overlap_restores_data_position_before_loading_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume: bool
) -> None:
    checkpointer = _resume_checkpointer(str(tmp_path))
    checkpointer.callbacks = None
    checkpointer.config_checkpoint = SimpleNamespace(strict_resume=True, dcp_load_dedup=False, load_ema_to_reg=False)
    source = SimpleNamespace(path=str(tmp_path), warm_start=False, backend_key=None) if resume else None
    if resume:
        (tmp_path / dcp_module.COMPLETION_MARKER).write_text(
            json.dumps({"components": ["model", "optim", "scheduler", "trainer", "dataloader"], "world_size": 1})
        )
    keys = {"model", "optim", "scheduler", "trainer", "dataloader"} if resume else set()
    monkeypatch.setattr(checkpointer, "keys_to_resume_during_load", lambda: (keys, source))
    monkeypatch.setattr(checkpointer, "_check_checkpoint_exists", lambda source: None)
    monkeypatch.setattr(checkpointer, "_dataloader_pickle_to_load", lambda path, source: "rank_0.pkl")
    monkeypatch.setattr(dcp_module.dist, "barrier", lambda: None)
    monkeypatch.setattr(dcp_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dcp_module.easy_io, "exists", lambda *args, **kwargs: True)
    # The dataloader state is read as bytes and unpickled through the allow-list (_load_pkl).
    monkeypatch.setattr(dcp_module.easy_io, "get", lambda *args, **kwargs: pickle.dumps({"cursor": 17}))
    events: list[str] = []
    monkeypatch.setattr(
        checkpointer,
        "get_storage_reader",
        lambda path, source: SimpleNamespace(
            key=Path(path).name, read_metadata=lambda: SimpleNamespace(state_dict_metadata={"iteration": None})
        ),
    )

    def load_state(state: dict[str, Any], *, storage_reader: Any, **kwargs: Any) -> None:
        events.append(storage_reader.key)
        if storage_reader.key == "trainer":
            state["iteration"] = 128

    monkeypatch.setattr(dcp_module.dcp, "load", load_state)
    stub = SimpleNamespace(
        state_dict=lambda: {}, load_state_dict=lambda state: SimpleNamespace(missing_keys=[], unexpected_keys=[])
    )
    monkeypatch.setattr(dcp_module, "ModelWrapper", lambda model: stub)
    monkeypatch.setattr(dcp_module, "_expand_loaded_kv_heads", lambda *args: None)
    monkeypatch.setattr(
        dcp_module,
        "_DataloaderWrapper",
        lambda callbacks: SimpleNamespace(
            has_state=lambda: True, load_state_dict=lambda state: events.append("cursor")
        ),
    )
    iteration = checkpointer.load(
        stub, stub, stub, stub, on_data_state_loaded=lambda iteration: events.append(f"prefetch:{iteration}")
    )
    assert iteration == (128 if resume else 0)
    assert events == (
        ["cursor", "trainer", "prefetch:128", "model", "optim", "scheduler"] if resume else ["prefetch:0"]
    )


class _ToyFilteredBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj_moe_gen = torch.nn.Linear(8, 8, bias=False)
        self.other_proj = torch.nn.Linear(8, 8, bias=False)
        self.register_buffer("expert_bias", torch.zeros(4, dtype=torch.float32))


class _ToyFilteredModel(torch.nn.Module):
    """Minimal net (+ optional net_ema) module matching OmniMoTModel's state-dict prefix convention."""

    def __init__(self, *, with_lora: bool, with_ema: bool, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        from cosmos_framework.runtime.transforms.lora import (
            init_lora_weights_post_materialization,
            inject_lora_pre_fsdp,
        )

        self.net = _ToyFilteredBlock()
        if with_lora:
            inject_lora_pre_fsdp(self.net, lora_rank=rank, lora_alpha=alpha, lora_target_modules="q_proj_moe_gen")
            init_lora_weights_post_materialization(self.net)
        self.net_ema: _ToyFilteredBlock | None = None
        if with_ema:
            self.net_ema = _ToyFilteredBlock()
            if with_lora:
                inject_lora_pre_fsdp(
                    self.net_ema, lora_rank=rank, lora_alpha=alpha, lora_target_modules="q_proj_moe_gen"
                )
                init_lora_weights_post_materialization(self.net_ema)
            for p in self.net_ema.parameters():
                p.requires_grad_(False)


def _make_local_filtered_checkpointer(
    save_root: Path,
    *,
    load_path: str,
    model_save_key_filter: list[str],
    load_ema_to_reg: bool = False,
    keys_to_skip_loading: list[str] | None = None,
    strict_resume: bool = True,
    dcp_load_dedup: bool = False,
    checkpointer_class: type[dcp_module.DistributedCheckpointer] = dcp_module.DistributedCheckpointer,
    monkeypatch: pytest.MonkeyPatch,
) -> dcp_module.DistributedCheckpointer:
    from cosmos_framework.configs.core.config import CheckpointConfig, JobConfig

    cfg_ckpt = CheckpointConfig(
        load_path=load_path,
        load_training_state=False,
        load_ema_to_reg=load_ema_to_reg,
        keys_to_skip_loading=list(keys_to_skip_loading or []),
        model_save_key_filter=list(model_save_key_filter),
        strict_resume=strict_resume,
        dcp_load_dedup=dcp_load_dedup,
        dcp_async_mode_enabled=False,
    )
    cfg_job = JobConfig(project="test", group="test", name="filtered")
    monkeypatch.setattr(dcp_module.distributed, "is_rank0", lambda: True)
    monkeypatch.setattr(dcp_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dcp_module.dist, "barrier", lambda: None)
    checkpointer = checkpointer_class(cfg_ckpt, cfg_job, callbacks=None, disable_async=True)
    checkpointer._local_dirname = str(save_root / "checkpoints")
    Path(checkpointer.save_dirname).mkdir(parents=True, exist_ok=True)
    return checkpointer


def _save_base_dcp(base_dir: Path, *, reg_val: float, ema_val: float, bias_reg: float, bias_ema: float) -> None:
    base = _ToyFilteredModel(with_lora=False, with_ema=True)
    with torch.no_grad():
        for p in base.net.parameters():
            p.fill_(reg_val)
        base.net.expert_bias.fill_(bias_reg)
        assert base.net_ema is not None
        for p in base.net_ema.parameters():
            p.fill_(ema_val)
        base.net_ema.expert_bias.fill_(bias_ema)
    model_dir = base_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    dcp_module.dcp.save(
        dcp_module.ModelWrapper(base).state_dict(),
        storage_writer=dcp_module.FileSystemWriter(str(model_dir)),
        no_dist=True,
    )


def _dummy_training_objects(model: torch.nn.Module) -> tuple[Any, Any, Any]:
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(trainable, lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
    scaler = SimpleNamespace(state_dict=lambda: {"scale": 1.0}, load_state_dict=lambda s: None)
    return opt, sched, scaler


@pytest.mark.L0
@pytest.mark.CPU
class TestModelSaveKeyFilter:
    """Comprehensive L0 matrix for ``CheckpointConfig.model_save_key_filter``."""

    def test_init_rejects_invalid_configs_and_unsupported_subclasses(self, tmp_path: Path) -> None:
        from cosmos_framework.configs.core.config import CheckpointConfig, JobConfig

        job = JobConfig(project="t", group="t", name="t")
        with pytest.raises(ValueError, match="non-empty DCP checkpoint.load_path"):
            dcp_module.DistributedCheckpointer(
                CheckpointConfig(load_path="", model_save_key_filter=["lora_"]), job, disable_async=True
            )
        with pytest.raises(ValueError, match="legacy single-file checkpoint"):
            dcp_module.DistributedCheckpointer(
                CheckpointConfig(load_path="/tmp/base.pt", model_save_key_filter=["lora_"]), job, disable_async=True
            )
        with pytest.raises(ValueError, match="non-empty strings"):
            dcp_module.DistributedCheckpointer(
                CheckpointConfig(load_path=str(tmp_path), model_save_key_filter=[""]), job, disable_async=True
            )

        class CustomCheckpointer(dcp_module.DistributedCheckpointer):
            def save(self, *args: Any, **kwargs: Any) -> None:
                return None

        with pytest.raises(ValueError, match="does not support checkpoint.model_save_key_filter"):
            CustomCheckpointer(
                CheckpointConfig(load_path=str(tmp_path), model_save_key_filter=["lora_"]), job, disable_async=True
            )
        with pytest.raises(ValueError, match="keys_not_to_resume"):
            dcp_module.DistributedCheckpointer(
                CheckpointConfig(
                    load_path=str(tmp_path), model_save_key_filter=["lora_"], keys_not_to_resume=["model"]
                ),
                job,
                disable_async=True,
            )

    def test_save_rejects_uncovered_trainable_parameters(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        base_dir = tmp_path / "base" / "iter_000000100"
        _save_base_dcp(base_dir, reg_val=0.1, ema_val=0.2, bias_reg=1.0, bias_ema=2.0)
        model = _ToyFilteredModel(with_lora=True, with_ema=False)
        model.net.other_proj.weight.requires_grad_(True)
        opt, sched, scaler = _dummy_training_objects(model)
        ckpt = _make_local_filtered_checkpointer(
            tmp_path / "run",
            load_path=str(base_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            monkeypatch=monkeypatch,
        )
        with pytest.raises(ValueError, match="does not cover 1 trainable parameter"):
            ckpt.save(model, opt, sched, scaler, iteration=10)

    @pytest.mark.parametrize(
        ("with_ema", "load_ema_to_reg", "dedup"),
        [
            (True, True, False),  # EMA module on + load_ema_to_reg=True (the usual adapter fine-tuning setup)
            (False, True, False),  # EMA module off: load_ema_to_reg reads net_ema.* straight into net.*
            (True, True, True),  # dcp_load_dedup=True
        ],
        ids=["ema_on_load_ema", "ema_off_direct_read", "ema_on_dedup"],
    )
    def test_filtered_save_and_resume_roundtrip_matches_uninterrupted_state(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        with_ema: bool,
        load_ema_to_reg: bool,
        dedup: bool,
    ) -> None:
        base_dir = tmp_path / "base" / "checkpoints" / "iter_000000100"
        _save_base_dcp(base_dir, reg_val=0.125, ema_val=0.5, bias_reg=1.0, bias_ema=2.25)

        run_root = tmp_path / "run"
        ckpt = _make_local_filtered_checkpointer(
            run_root,
            load_path=str(base_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=load_ema_to_reg,
            keys_to_skip_loading=["lora_"],
            dcp_load_dedup=dedup,
            monkeypatch=monkeypatch,
        )
        if dedup:
            monkeypatch.setattr(dcp_module.dist, "broadcast", lambda *a, **k: None)
            monkeypatch.setattr(dcp_module.dist, "broadcast_object_list", lambda *a, **k: None)

        model = _ToyFilteredModel(with_lora=True, with_ema=with_ema, rank=4, alpha=8.0)
        opt, sched, scaler = _dummy_training_objects(model)
        assert ckpt.load(model, opt, sched, scaler) == 0

        # Simulate LoRA + expert_bias + EMA updates while frozen base stays untouched.
        with torch.no_grad():
            model.net.q_proj_moe_gen.lora_A.weight.fill_(0.75)
            model.net.q_proj_moe_gen.lora_B.weight.fill_(0.375)
            model.net.expert_bias.fill_(3.5)
            if model.net_ema is not None:
                model.net_ema.q_proj_moe_gen.lora_A.weight.fill_(0.625)
                model.net_ema.q_proj_moe_gen.lora_B.weight.fill_(0.25)
                model.net_ema.expert_bias.fill_(3.0)

        expected_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ckpt.save(model, opt, sched, scaler, iteration=50)

        iter_dir = run_root / "checkpoints" / "iter_000000050"
        # Disk model DCP contains ONLY filtered keys (no frozen base weights).
        saved_meta = dcp_module.FileSystemReader(str(iter_dir / "model")).read_metadata().state_dict_metadata
        assert all("lora_" in k or "expert_bias" in k for k in saved_meta)
        assert not any(k.endswith("other_proj.weight") or k.endswith("q_proj_moe_gen.weight") for k in saved_meta)

        # Completion marker locks filter, base path, and LoRA metadata.
        marker = json.loads((iter_dir / dcp_module.COMPLETION_MARKER).read_text())
        assert marker["model_save_key_filter"] == ["lora_", "expert_bias"]
        assert marker["base_checkpoint_path"] == str(base_dir)
        assert marker["lora_metadata"]["rank"] == 4
        assert marker["lora_metadata"]["alpha"] == 8.0
        assert marker["lora_metadata"]["use_rslora"] is False

        # Resume into a freshly scrambled model and assert key-by-key full state_dict equality.
        resumed = _ToyFilteredModel(with_lora=True, with_ema=with_ema, rank=4, alpha=8.0)
        with torch.no_grad():
            for p in resumed.parameters():
                p.fill_(-7.0)
            for b in resumed.buffers():
                b.fill_(-7.0)
        resumed_opt, resumed_sched, resumed_scaler = _dummy_training_objects(resumed)
        ckpt2 = _make_local_filtered_checkpointer(
            run_root,
            load_path=str(base_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=load_ema_to_reg,
            keys_to_skip_loading=["lora_"],
            dcp_load_dedup=dedup,
            monkeypatch=monkeypatch,
        )
        assert ckpt2.load(resumed, resumed_opt, resumed_sched, resumed_scaler) == 50
        actual_state = resumed.state_dict()
        assert set(actual_state) == set(expected_state)
        for key in expected_state:
            assert torch.equal(actual_state[key], expected_state[key]), f"mismatch at {key}"

    def test_relative_donor_skips_survive_locked_base_replay(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        _save_base_dcp(tmp_path / "donor", reg_val=0.125, ema_val=0.5, bias_reg=1.0, bias_ema=2.25)

        def make_loader() -> CheckpointerPort:
            loader = _make_local_filtered_checkpointer(
                tmp_path / "run",
                load_path="donor",
                model_save_key_filter=["lora_", "expert_bias"],
                keys_to_skip_loading=["lora_", "expert_bias"],
                monkeypatch=monkeypatch,
            )
            loader.skip_keys_from_checkpoint = "donor"
            return loader

        # The donor has four bias entries. Only the filtered checkpoint can restore the resized buffer.
        model = _ToyFilteredModel(with_lora=True, with_ema=False)
        model.net.expert_bias = torch.full((8,), 3.5)  # [8]
        training = _dummy_training_objects(model)
        loader = make_loader()
        assert loader.load(model, *training) == 0
        loader.save(model, *training, iteration=50)

        resumed = _ToyFilteredModel(with_lora=True, with_ema=False)
        resumed.net.expert_bias = torch.zeros(8)  # [8]
        assert make_loader().load(resumed, *_dummy_training_objects(resumed)) == 50
        torch.testing.assert_close(resumed.net.expert_bias, model.net.expert_bias)

    def test_bucket_relative_s3_donor_skips_optimizer_state(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Bucket-relative S3 donor paths match _resolve_warm_start_path() in _keys_to_skip_for_source."""
        from torch.distributed.checkpoint.filesystem import FileSystemReader
        from torch.distributed.checkpoint.state_dict_saver import save

        from cosmos_framework.configs.core.config import (
            CheckpointConfig,
            JobConfig,
            ObjectStoreConfig,
        )
        from cosmos_framework.trainer.optimization.optimizer_factory import OptimizersContainer

        rel_donor = "exp/donor/checkpoints/iter_000000010"
        s3_donor = f"s3://example-bucket/{rel_donor}"
        rel_checkpoints_donor = "exp/donor/checkpoints"
        s3_checkpoints_donor = f"s3://example-bucket/{rel_checkpoints_donor}"
        existing_s3_paths = {s3_donor, s3_checkpoints_donor}

        monkeypatch.setattr(dcp_module.dist, "barrier", lambda: None)
        monkeypatch.setattr(dcp_module.easy_io, "set_s3_backend", lambda **_kwargs: None)
        monkeypatch.setattr(dcp_module.easy_io, "exists", lambda path, **_kwargs: path in existing_s3_paths)

        def build() -> tuple[Any, OptimizersContainer]:
            model: Any = torch.nn.ModuleDict()
            net: Any = torch.nn.Module()
            net.router_moe_gen = torch.nn.Linear(2, 1, bias=False)
            model["net"] = net
            opt = OptimizersContainer(model, "adamw", keys_to_select=["moe_gen"], lr=1e-4, fused=True)
            return model, opt

        donor_dir = tmp_path / "donor"
        donor_model, donor_opt = build()
        save(dcp_module.ModelWrapper(donor_model).state_dict(), checkpoint_id=donor_dir / "model")
        donor_opt.state_dict()
        for state in donor_opt.optimizers[0].state.values():
            state["exp_avg"].fill_(0.5)
            state["exp_avg_sq"].fill_(0.25)
            state["step"].fill_(10)
        save(donor_opt.state_dict(), checkpoint_id=donor_dir / "optim")

        def run_load(skip_donor: str, *, load_path: str = rel_donor, expected_resolved: str = s3_donor) -> float:
            config = CheckpointConfig(
                load_path=load_path,
                load_training_state=True,
                keys_to_skip_loading=["state.net.router_moe_gen"],
                load_from_object_store=ObjectStoreConfig(enabled=True, bucket="example-bucket"),
            )
            loader = dcp_module.DistributedCheckpointer(config, JobConfig(), skip_keys_from_checkpoint=skip_donor)
            resolved = loader._resolve_warm_start_path()
            assert resolved == expected_resolved
            source = dcp_module.CheckpointLoadSource(
                path=resolved,
                backend_key=loader.load_s3_backend_key,
                object_store=config.load_from_object_store,
                warm_start=True,
            )
            monkeypatch.setattr(loader, "keys_to_resume_during_load", lambda: ({"model", "optim"}, source))
            monkeypatch.setattr(
                loader,
                "get_storage_reader",
                lambda ckpt_path, _src: FileSystemReader(str(donor_dir / Path(ckpt_path).name)),
            )
            model, opt = build()
            loader.load(model, opt)
            param_state = opt.optimizers[0].state.get(model.net.router_moe_gen.weight)
            if not param_state:
                return 0.0
            return float(param_state["exp_avg"].abs().max().item())

        # Matching bucket-relative donor, matching job root, and matching s3:// URI all skip router exp_avg.
        assert run_load(rel_donor) == 0.0
        assert run_load("exp/donor") == 0.0
        assert run_load(s3_donor) == 0.0
        # Exact canonical match must still work for a standalone S3 checkpoint path ending in /checkpoints.
        assert (
            run_load(rel_checkpoints_donor, load_path=rel_checkpoints_donor, expected_resolved=s3_checkpoints_donor)
            == 0.0
        )
        assert (
            run_load(s3_checkpoints_donor, load_path=s3_checkpoints_donor, expected_resolved=s3_checkpoints_donor)
            == 0.0
        )
        # A different bucket-relative donor or different bucket restores the saved moment instead.
        assert run_load("exp/other/checkpoints/iter_000000010") == 0.5
        assert run_load(f"s3://my-bucket/{rel_donor}") == 0.5

    def test_locked_base_path_ignores_later_base_latest_pointer_advance(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base_job = tmp_path / "base_job"
        base_100 = base_job / "checkpoints" / "iter_000000100"
        base_200 = base_job / "checkpoints" / "iter_000000200"
        _save_base_dcp(base_100, reg_val=0.1, ema_val=0.25, bias_reg=1.0, bias_ema=2.0)
        _save_base_dcp(base_200, reg_val=0.9, ema_val=0.95, bias_reg=9.0, bias_ema=9.5)
        (base_job / "checkpoints" / "latest_checkpoint.txt").write_text("iter_000000100\n")

        run_root = tmp_path / "run"
        ckpt = _make_local_filtered_checkpointer(
            run_root,
            load_path=str(base_job),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        model = _ToyFilteredModel(with_lora=True, with_ema=True)
        opt, sched, scaler = _dummy_training_objects(model)
        assert ckpt.load(model, opt, sched, scaler) == 0
        with torch.no_grad():
            model.net.q_proj_moe_gen.lora_B.weight.fill_(0.5)
        ckpt.save(model, opt, sched, scaler, iteration=20)

        # Base job advances latest_checkpoint.txt while our adapter job restarts.
        (base_job / "checkpoints" / "latest_checkpoint.txt").write_text("iter_000000200\n")

        resumed = _ToyFilteredModel(with_lora=True, with_ema=True)
        r_opt, r_sched, r_scaler = _dummy_training_objects(resumed)
        ckpt2 = _make_local_filtered_checkpointer(
            run_root,
            load_path=str(base_job),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        assert ckpt2.load(resumed, r_opt, r_sched, r_scaler) == 20
        # Still restored locked base_100 (0.25), NOT drifted base_200 (0.95).
        assert torch.allclose(resumed.net.other_proj.weight, torch.full_like(resumed.net.other_proj.weight, 0.25))

    def test_marker_filter_mismatch_rejected_even_with_strict_resume_false(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base_dir = tmp_path / "base" / "iter_000000100"
        _save_base_dcp(base_dir, reg_val=0.1, ema_val=0.2, bias_reg=1.0, bias_ema=2.0)
        run_root = tmp_path / "run"
        ckpt = _make_local_filtered_checkpointer(
            run_root,
            load_path=str(base_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        model = _ToyFilteredModel(with_lora=True, with_ema=True)
        opt, sched, scaler = _dummy_training_objects(model)
        ckpt.load(model, opt, sched, scaler)
        ckpt.save(model, opt, sched, scaler, iteration=10)

        # Drop filter on resume with strict_resume=False -> must still fail loudly.
        ckpt_no_filter = _make_local_filtered_checkpointer(
            run_root,
            load_path=str(base_dir),
            model_save_key_filter=[],
            strict_resume=False,
            monkeypatch=monkeypatch,
        )
        with pytest.raises(ValueError, match="was saved with model_save_key_filter"):
            ckpt_no_filter.load(model, opt, sched, scaler)

    def test_filter_enabled_over_full_checkpoint_rejected_and_marker_without_filter_record_warns_and_locks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base_dir = tmp_path / "base" / "iter_000000100"
        _save_base_dcp(base_dir, reg_val=0.1, ema_val=0.4, bias_reg=1.0, bias_ema=2.0)

        # Case 1: full checkpoint saved without filter, then filter enabled mid-run -> reject.
        full_run = tmp_path / "full_run"
        ckpt_full = _make_local_filtered_checkpointer(
            full_run,
            load_path=str(base_dir),
            model_save_key_filter=[],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        model = _ToyFilteredModel(with_lora=True, with_ema=True)
        opt, sched, scaler = _dummy_training_objects(model)
        ckpt_full.load(model, opt, sched, scaler)
        ckpt_full.save(model, opt, sched, scaler, iteration=10)

        ckpt_enable_filter = _make_local_filtered_checkpointer(
            full_run,
            load_path=str(base_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        with pytest.raises(ValueError, match="non-filtered model keys"):
            ckpt_enable_filter.load(model, opt, sched, scaler)

        # Case 2: a checkpoint that holds only filtered keys but whose marker has no filter record -> warn,
        # restore the base, record filter and base at the next save.
        unrecorded_run = tmp_path / "unrecorded_run"
        ckpt_unrecorded = _make_local_filtered_checkpointer(
            unrecorded_run,
            load_path=str(base_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        ckpt_unrecorded.load(model, opt, sched, scaler)
        with torch.no_grad():
            model.net.q_proj_moe_gen.lora_B.weight.fill_(0.875)
        ckpt_unrecorded.save(model, opt, sched, scaler, iteration=10)
        marker_path = unrecorded_run / "checkpoints" / "iter_000000010" / dcp_module.COMPLETION_MARKER
        marker_path.write_text(json.dumps({"components": ["model", "optim", "scheduler", "trainer"], "world_size": 1}))

        resumed = _ToyFilteredModel(with_lora=True, with_ema=True)
        r_opt, r_sched, r_scaler = _dummy_training_objects(resumed)
        ckpt_unrecorded_resume = _make_local_filtered_checkpointer(
            unrecorded_run,
            load_path=str(base_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        assert ckpt_unrecorded_resume.load(resumed, r_opt, r_sched, r_scaler) == 10
        assert torch.allclose(resumed.net.other_proj.weight, torch.full_like(resumed.net.other_proj.weight, 0.4))
        assert torch.allclose(
            resumed.net.q_proj_moe_gen.lora_B.weight,
            torch.full_like(resumed.net.q_proj_moe_gen.lora_B.weight, 0.875),
        )
        ckpt_unrecorded_resume.save(resumed, r_opt, r_sched, r_scaler, iteration=20)
        new_marker = json.loads(
            (unrecorded_run / "checkpoints" / "iter_000000020" / dcp_module.COMPLETION_MARKER).read_text()
        )
        assert new_marker["model_save_key_filter"] == ["lora_", "expert_bias"]
        assert new_marker["base_checkpoint_path"] == str(base_dir)

    def test_fallback_to_earlier_filtered_checkpoint_when_latest_damaged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base_dir = tmp_path / "base" / "iter_000000100"
        _save_base_dcp(base_dir, reg_val=0.1, ema_val=0.3, bias_reg=1.0, bias_ema=2.0)
        run_root = tmp_path / "run"
        ckpt = _make_local_filtered_checkpointer(
            run_root,
            load_path=str(base_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        model = _ToyFilteredModel(with_lora=True, with_ema=True)
        opt, sched, scaler = _dummy_training_objects(model)
        ckpt.load(model, opt, sched, scaler)
        with torch.no_grad():
            model.net.q_proj_moe_gen.lora_B.weight.fill_(0.25)
        ckpt.save(model, opt, sched, scaler, iteration=10)
        with torch.no_grad():
            model.net.q_proj_moe_gen.lora_B.weight.fill_(0.75)
        ckpt.save(model, opt, sched, scaler, iteration=20)
        # Corrupt latest checkpoint with a dangling saving marker.
        (run_root / "checkpoints" / "iter_000000020" / dcp_module.SAVING_MARKER).write_text("{}")

        resumed = _ToyFilteredModel(with_lora=True, with_ema=True)
        r_opt, r_sched, r_scaler = _dummy_training_objects(resumed)
        ckpt2 = _make_local_filtered_checkpointer(
            run_root,
            load_path=str(base_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        assert ckpt2.load(resumed, r_opt, r_sched, r_scaler) == 10
        assert torch.allclose(
            resumed.net.q_proj_moe_gen.lora_B.weight,
            torch.full_like(resumed.net.q_proj_moe_gen.lora_B.weight, 0.25),
        )

    @pytest.mark.parametrize(
        "new_job_filter", [[], ["lora_", "expert_bias"]], ids=["new_job_without_filter", "new_job_with_filter"]
    )
    def test_warm_start_from_filtered_checkpoint_rejected_even_with_strict_resume_false(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, new_job_filter: list[str]
    ) -> None:
        """A new job whose ``load_path`` is another job's filtered checkpoint must not start: with
        ``strict_resume=False`` the partial load would otherwise leave the base weights uninitialized silently."""
        base_dir = tmp_path / "base" / "checkpoints" / "iter_000000100"
        _save_base_dcp(base_dir, reg_val=0.125, ema_val=0.5, bias_reg=1.0, bias_ema=2.25)
        adapter_run = tmp_path / "adapter_run"
        ckpt = _make_local_filtered_checkpointer(
            adapter_run,
            load_path=str(base_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        model = _ToyFilteredModel(with_lora=True, with_ema=True)
        opt, sched, scaler = _dummy_training_objects(model)
        assert ckpt.load(model, opt, sched, scaler) == 0
        with torch.no_grad():
            model.net.q_proj_moe_gen.lora_B.weight.fill_(0.375)
        ckpt.save(model, opt, sched, scaler, iteration=10)
        filtered_iter = adapter_run / "checkpoints" / "iter_000000010"

        new_model = _ToyFilteredModel(with_lora=True, with_ema=True)
        with torch.no_grad():
            for parameter in new_model.parameters():
                parameter.fill_(-7.0)
        n_opt, n_sched, n_scaler = _dummy_training_objects(new_model)
        new_job = _make_local_filtered_checkpointer(
            tmp_path / "new_run",
            load_path=str(filtered_iter),
            model_save_key_filter=new_job_filter,
            strict_resume=False,
            monkeypatch=monkeypatch,
        )
        with pytest.raises(ValueError, match="cannot initialize a model on its own") as raised:
            new_job.load(new_model, n_opt, n_sched, n_scaler)
        assert str(base_dir) in str(raised.value)  # the message names the full base to warm-start from
        # Nothing was loaded before the refusal.
        assert torch.all(new_model.net.q_proj_moe_gen.lora_B.weight == -7.0)

    def test_warm_start_from_full_checkpoint_with_completion_marker_is_accepted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The refusal above reads the source's completion marker; a marker without a filter record changes
        nothing for an ordinary warm start."""
        base_dir = tmp_path / "base" / "iter_000000100"
        _save_base_dcp(base_dir, reg_val=0.125, ema_val=0.5, bias_reg=1.0, bias_ema=2.25)
        full_run = tmp_path / "full_run"
        ckpt = _make_local_filtered_checkpointer(
            full_run, load_path=str(base_dir), model_save_key_filter=[], monkeypatch=monkeypatch
        )
        model = _ToyFilteredModel(with_lora=False, with_ema=True)
        opt, sched, scaler = _dummy_training_objects(model)
        assert ckpt.load(model, opt, sched, scaler) == 0
        with torch.no_grad():
            model.net.other_proj.weight.fill_(0.75)
        ckpt.save(model, opt, sched, scaler, iteration=10)
        full_iter = full_run / "checkpoints" / "iter_000000010"
        assert "model_save_key_filter" not in json.loads((full_iter / dcp_module.COMPLETION_MARKER).read_text())

        new_model = _ToyFilteredModel(with_lora=False, with_ema=True)
        n_opt, n_sched, n_scaler = _dummy_training_objects(new_model)
        new_job = _make_local_filtered_checkpointer(
            tmp_path / "new_run", load_path=str(full_iter), model_save_key_filter=[], monkeypatch=monkeypatch
        )
        assert new_job.load(new_model, n_opt, n_sched, n_scaler) == 0
        assert torch.all(new_model.net.other_proj.weight == 0.75)

    def test_unfiltered_sync_save_calls_the_worker_without_completion_metadata(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without a filter the synchronous save calls ``save_state_dict_worker`` with the arguments it always
        used, so a subclass that overrides the worker without the ``completion_metadata`` keyword still saves."""
        base_dir = tmp_path / "base" / "iter_000000100"
        _save_base_dcp(base_dir, reg_val=0.1, ema_val=0.2, bias_reg=1.0, bias_ema=2.0)
        worker_calls: list[str] = []

        class WorkerOverride(dcp_module.DistributedCheckpointer):
            def save_state_dict_worker(
                self,
                to_save_dict: dict[str, tuple[Any, str]],
                checkpoint_file: str,
                *,
                update_latest: bool = True,
                pickled_keys: Collection[str] = ("dataloader",),
            ) -> None:
                worker_calls.append(checkpoint_file)
                super().save_state_dict_worker(
                    to_save_dict, checkpoint_file, update_latest=update_latest, pickled_keys=pickled_keys
                )

        ckpt = _make_local_filtered_checkpointer(
            tmp_path / "run",
            load_path=str(base_dir),
            model_save_key_filter=[],
            checkpointer_class=WorkerOverride,
            monkeypatch=monkeypatch,
        )
        model = _ToyFilteredModel(with_lora=False, with_ema=True)
        opt, sched, scaler = _dummy_training_objects(model)
        assert ckpt.load(model, opt, sched, scaler) == 0
        ckpt.save(model, opt, sched, scaler, iteration=10)

        assert worker_calls == ["iter_000000010"]
        iter_dir = tmp_path / "run" / "checkpoints" / "iter_000000010"
        marker = json.loads((iter_dir / dcp_module.COMPLETION_MARKER).read_text())
        assert set(marker) == {"components", "world_size"}
        saved_keys = dcp_module.FileSystemReader(str(iter_dir / "model")).read_metadata().state_dict_metadata
        assert set(saved_keys) == set(dcp_module.ModelWrapper(model).state_dict())

    def test_async_enqueue_and_worker_preserve_filtered_completion_metadata(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        checkpointer = _resume_checkpointer(str(tmp_path))
        sent: list[Any] = []
        checkpointer.mp_queue_send = SimpleNamespace(put_nowait=sent.append)
        checkpointer._component_save_hints = None
        meta = {
            "model_save_key_filter": ["lora_", "expert_bias"],
            "base_checkpoint_path": "/base/iter_000000100",
            "lora_metadata": {"rank": 16, "alpha": 32.0, "use_rslora": False},
        }
        staged = {"model": ({}, str(tmp_path / "iter_000000030" / "model")), "trainer": ({"iteration": 30}, "t")}
        checkpointer._pending_completion_metadata = meta
        checkpointer._enqueue_save(staged, "iter_000000030")
        assert len(sent) == 1 and isinstance(sent[0], dcp_module.ComponentSaveJob)
        resolved = dcp_module._resolve_save_job(sent[0])
        assert resolved[2] == 30 and resolved[3] is True
        assert sent[0].completion_metadata == meta

        # Verify save_state_dict_worker writes completion_metadata into COMPLETION_MARKER. The hand-over through the
        # background writer loop, for pinned-memory and SSD staging, is covered by the next test.
        monkeypatch.setattr(dcp_module.dcp, "save", lambda *a, **k: None)
        monkeypatch.setattr(checkpointer, "get_storage_writer", lambda path: None)
        monkeypatch.setattr(dcp_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(checkpointer, "_write_latest_checkpoint_file", lambda name: None)
        (tmp_path / "iter_000000030").mkdir()
        checkpointer.save_state_dict_worker(
            staged,
            "iter_000000030",
            update_latest=resolved[3],
            pickled_keys=resolved[4],
            completion_metadata=sent[0].completion_metadata,
        )
        marker = json.loads((tmp_path / "iter_000000030" / dcp_module.COMPLETION_MARKER).read_text())
        assert marker["model_save_key_filter"] == ["lora_", "expert_bias"]
        assert marker["base_checkpoint_path"] == "/base/iter_000000100"
        assert marker["lora_metadata"]["alpha"] == 32.0

    @pytest.mark.parametrize("use_ssd", [False, True], ids=["pinned_memory", "ssd_staging"])
    def test_background_writer_loop_hands_completion_metadata_to_the_worker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_ssd: bool
    ) -> None:
        """``_enqueue_save`` -> queue -> ``save_checkpoint_in_background`` -> ``save_state_dict_worker``: the path an
        asynchronous filtered save takes, for both staging modes."""
        meta = {
            "model_save_key_filter": ["lora_", "expert_bias"],
            "base_checkpoint_path": "/base/iter_000000100",
            "lora_metadata": {"rank": 16, "alpha": 32.0, "use_rslora": False},
        }
        receiver: Any = queue.Queue()
        sender: Any = queue.Queue()
        checkpointer = _resume_checkpointer(str(tmp_path))
        checkpointer.mp_queue_send = SimpleNamespace(put_nowait=receiver.put)
        checkpointer._component_save_hints = None
        checkpointer._pending_completion_metadata = meta
        state = {
            "model": ({"weight": torch.arange(8)}, "unused/model"),  # [8]
            "trainer": ({"iteration": 30}, "unused/trainer"),
        }
        stager = dcp_module.SSDStager(tmp_path / "staging", 0, 4096) if use_ssd else None
        seen: dict[str, Any] = {}

        def write(staged: dict[str, Any], checkpoint_path: str, **kwargs: Any) -> None:
            seen.update(kwargs, checkpoint_path=checkpoint_path, components=sorted(staged))

        handler = SimpleNamespace(mapped_snapshot=None, ssd_snapshot=None, save_state_dict_worker=write)
        try:
            checkpointer._enqueue_save(stager.stage(state) if stager is not None else state, "iter_000000030")
            receiver.put(dcp_module.Terminate())
            monkeypatch.setenv("LOCAL_RANK", "0")
            monkeypatch.setenv("RANK", "0")
            monkeypatch.setenv("WORLD_SIZE", "1")
            monkeypatch.setattr(torch.cuda, "set_device", lambda *_: None)
            monkeypatch.setattr(dcp_module, "build_background_store", lambda *_: None)
            monkeypatch.setattr(dcp_module.dist, "init_process_group", lambda **_: None)
            monkeypatch.setattr(dcp_module.dist, "destroy_process_group", lambda: None)
            monkeypatch.setattr(dcp_module, "DistributedCheckpointer", lambda **_: handler)
            config: Any = SimpleNamespace()
            dcp_module.save_checkpoint_in_background(receiver, sender, config, config, None, 0)
            result = sender.get_nowait()
        finally:
            if stager is not None:
                stager.close()
        assert result.succeeded and result.iteration == 30
        assert seen["completion_metadata"] == meta
        assert seen["update_latest"] is True and tuple(seen["pickled_keys"]) == ("dataloader",)
        assert seen["checkpoint_path"] == "iter_000000030" and seen["components"] == ["model", "trainer"]

    def test_filtered_resume_validates_lora_metadata_base_ema_save_without_load_and_kv_pairs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base_dir = tmp_path / "base" / "iter_000000100"
        _save_base_dcp(base_dir, reg_val=0.125, ema_val=0.5, bias_reg=1.0, bias_ema=2.25)
        run_root = tmp_path / "run"

        # 1. Filtered save without a prior base load must fail loudly rather than synthesizing an unloaded base.
        model_no_load = _ToyFilteredModel(with_lora=True, with_ema=True, rank=4, alpha=8.0)
        opt_nl, sched_nl, scaler_nl = _dummy_training_objects(model_no_load)
        ckpt_nl = _make_local_filtered_checkpointer(
            tmp_path / "unloaded_run",
            load_path=str(base_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        with pytest.raises(RuntimeError, match="requires load\\(\\) to restore the frozen base"):
            ckpt_nl.save(model_no_load, opt_nl, sched_nl, scaler_nl, iteration=5)

        # 2. Save a valid filtered checkpoint with alpha=8 and base_load_ema_to_reg=True.
        ckpt = _make_local_filtered_checkpointer(
            run_root,
            load_path=str(base_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        model = _ToyFilteredModel(with_lora=True, with_ema=True, rank=4, alpha=8.0)
        opt, sched, scaler = _dummy_training_objects(model)
        assert ckpt.load(model, opt, sched, scaler) == 0
        ckpt.save(model, opt, sched, scaler, iteration=10)
        marker = json.loads((run_root / "checkpoints" / "iter_000000010" / dcp_module.COMPLETION_MARKER).read_text())
        assert marker["base_load_ema_to_reg"] is True

        # 3. Resuming with a changed lora_alpha must be rejected before restoring weights.
        wrong_alpha = _ToyFilteredModel(with_lora=True, with_ema=True, rank=4, alpha=64.0)
        wa_opt, wa_sched, wa_scaler = _dummy_training_objects(wrong_alpha)
        ckpt_wa = _make_local_filtered_checkpointer(
            run_root,
            load_path=str(base_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        with pytest.raises(ValueError, match="LoRA alpha mismatch"):
            ckpt_wa.load(wrong_alpha, wa_opt, wa_sched, wa_scaler)

        # 4. Resuming with a different base load_ema_to_reg namespace must be rejected.
        same_alpha = _ToyFilteredModel(with_lora=True, with_ema=True, rank=4, alpha=8.0)
        sa_opt, sa_sched, sa_scaler = _dummy_training_objects(same_alpha)
        ckpt_wrong_ema = _make_local_filtered_checkpointer(
            run_root,
            load_path=str(base_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=False,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        with pytest.raises(ValueError, match="base_load_ema_to_reg"):
            ckpt_wrong_ema.load(same_alpha, sa_opt, sa_sched, sa_scaler)

        # 5. Path traversal & subjob nesting under job roots are rejected; skip-vs-filter & KV pairs validated.
        assert dcp_module._base_path_matches_configured_load_path("/base/../other/iter_2", "/base", None) is False
        assert (
            dcp_module._base_path_matches_configured_load_path(
                "s3://bucket/job/subjob/checkpoints/iter_1", "job", "bucket"
            )
            is False
        )
        assert (
            dcp_module._base_path_matches_configured_load_path("s3://bucket/job/checkpoints/iter_1", "job", "bucket")
            is True
        )
        with pytest.raises(ValueError, match="skips 1 model key\\(s\\) outside"):
            dcp_module._validate_skip_keys_covered_by_filter(
                ["net.other_proj.weight", "net.q_proj_moe_gen.lora_A.weight"],
                ["other_proj"],
                ["lora_"],
            )
        # Direct EMA-to-reg skip pattern targeting net_ema.other_proj.weight must also be caught.
        with pytest.raises(ValueError, match="skips 1 model key\\(s\\) outside"):
            dcp_module._validate_skip_keys_covered_by_filter(
                ["net.other_proj.weight", "net.q_proj_moe_gen.lora_A.weight"],
                ["net_ema.other_proj.weight"],
                ["lora_"],
                read_ema_into_reg=True,
            )
        # Mapping/dict filter is rejected rather than iterating its keys.
        with pytest.raises(ValueError, match="must be a sequence of strings"):
            dcp_module._validate_model_save_key_filter({"lora_": True})
        full_kv = [
            "net.k_proj_moe_gen.weight",
            "net.k_proj_moe_gen.delta_a.weight",
            "net.k_proj_moe_gen.delta_b.weight",
            "net.k_proj_moe_gen.lora_A.weight",
        ]
        with pytest.raises(ValueError, match="only one complementary K/V factor"):
            dcp_module._validate_filtered_kv_factor_pairs(
                full_kv,
                ["net.k_proj_moe_gen.delta_a.weight", "net.k_proj_moe_gen.lora_A.weight"],
            )
        dcp_module._validate_filtered_kv_factor_pairs(full_kv, ["net.k_proj_moe_gen.lora_A.weight"])

        # 6. Rank-0 broadcast serializes non-pickleable exceptions as primitive strings (R2-1).
        import pickle
        import threading

        class _UnpickleableError(OSError):
            def __init__(self) -> None:
                super().__init__("transient s3 lock failure")
                self.lock = threading.Lock()

        sent_payloads: list[Any] = []

        def _fake_bcast(obj_list: list[Any], src: int = 0) -> None:
            sent_payloads.append(pickle.loads(pickle.dumps(obj_list)))

        monkeypatch.setattr(dcp_module.dist, "is_available", lambda: True)
        monkeypatch.setattr(dcp_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dcp_module.dist, "get_world_size", lambda: 2)
        monkeypatch.setattr(dcp_module.dist, "get_rank", lambda: 0)
        monkeypatch.setattr(dcp_module.dist, "broadcast_object_list", _fake_bcast)
        with pytest.raises(RuntimeError, match="_UnpickleableError: transient s3 lock failure"):
            dcp_module.DistributedCheckpointer._run_rank0_and_broadcast(
                lambda: (_ for _ in ()).throw(_UnpickleableError())
            )
        assert len(sent_payloads) == 1

    def test_filtered_mode_requires_complete_frozen_base_and_rejects_legacy_adapter_on_full_load(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Filtered warm start/resume requires every omitted frozen key even with strict_resume=False;
        legacy metadata-free adapter-only checkpoints are also rejected on full-model load paths
        (both warm start and drop-filter same-job resume), while ordinary permissive warm starts stay allowed."""
        # 1. Incomplete base missing net.other_proj.weight is rejected under strict_resume=False in filtered mode.
        incomplete_base = tmp_path / "incomplete_base" / "iter_000000100"
        base_model = _ToyFilteredModel(with_lora=False, with_ema=True)
        with torch.no_grad():
            for p in base_model.net.parameters():
                p.fill_(0.33)
            for p in base_model.net_ema.parameters():
                p.fill_(0.33)
        partial_sd = {
            k: v for k, v in dcp_module.ModelWrapper(base_model).state_dict().items() if "other_proj" not in k
        }
        dcp_module.dcp.save(
            partial_sd, storage_writer=dcp_module.FileSystemWriter(str(incomplete_base / "model")), no_dist=True
        )

        ckpt_filtered = _make_local_filtered_checkpointer(
            tmp_path / "filtered_run",
            load_path=str(incomplete_base),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=False,
            keys_to_skip_loading=["lora_"],
            strict_resume=False,
            monkeypatch=monkeypatch,
        )
        m_filt = _ToyFilteredModel(with_lora=True, with_ema=True)
        opt_f, sched_f, scaler_f = _dummy_training_objects(m_filt)
        with pytest.raises(ValueError, match="missing .* frozen model key"):
            ckpt_filtered.load(m_filt, opt_f, sched_f, scaler_f)

        # 2. Ordinary permissive full-model warm start (no filter, strict_resume=False) still succeeds.
        ckpt_permissive = _make_local_filtered_checkpointer(
            tmp_path / "permissive_run",
            load_path=str(incomplete_base),
            model_save_key_filter=[],
            load_ema_to_reg=False,
            keys_to_skip_loading=["lora_"],
            strict_resume=False,
            monkeypatch=monkeypatch,
        )
        m_perm = _ToyFilteredModel(with_lora=True, with_ema=True)
        with torch.no_grad():
            m_perm.net.other_proj.weight.fill_(-7.0)
        opt_p, sched_p, scaler_p = _dummy_training_objects(m_perm)
        assert ckpt_permissive.load(m_perm, opt_p, sched_p, scaler_p) == 0
        assert torch.allclose(m_perm.net.other_proj.weight, torch.full_like(m_perm.net.other_proj.weight, -7.0))

        # 3. Asymmetric EMA skip key skipping net_ema.other_proj under load_ema_to_reg=True is rejected.
        full_base = tmp_path / "full_base" / "iter_000000100"
        _save_base_dcp(full_base, reg_val=0.125, ema_val=0.125, bias_reg=1.0, bias_ema=1.0)
        ckpt_asym_skip = _make_local_filtered_checkpointer(
            tmp_path / "asym_skip_run",
            load_path=str(full_base),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_", "net_ema.other_proj"],
            strict_resume=False,
            monkeypatch=monkeypatch,
        )
        with pytest.raises(ValueError, match="outside checkpoint.model_save_key_filter"):
            ckpt_asym_skip.load(m_filt, opt_f, sched_f, scaler_f)

        # 4. Legacy metadata-free adapter-only checkpoint (no model_save_key_filter in completion marker):
        #    rejected on full-model warm start AND on drop-filter same-job resume under strict_resume=False,
        #    while resuming WITH the filter restores the frozen base cleanly.
        legacy_run = tmp_path / "legacy_run"
        ckpt_save = _make_local_filtered_checkpointer(
            legacy_run,
            load_path=str(full_base),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=False,
            keys_to_skip_loading=["lora_"],
            strict_resume=False,
            monkeypatch=monkeypatch,
        )
        m_save = _ToyFilteredModel(with_lora=True, with_ema=True)
        opt_s, sched_s, scaler_s = _dummy_training_objects(m_save)
        assert ckpt_save.load(m_save, opt_s, sched_s, scaler_s) == 0
        with torch.no_grad():
            m_save.net.q_proj_moe_gen.lora_B.weight.fill_(0.375)
        ckpt_save.save(m_save, opt_s, sched_s, scaler_s, iteration=10)
        legacy_iter = legacy_run / "checkpoints" / "iter_000000010"
        # Strip model_save_key_filter / base metadata to mimic a legacy metadata-free adapter-only checkpoint.
        (legacy_iter / dcp_module.COMPLETION_MARKER).write_text(
            json.dumps({"components": ["model", "optim", "scheduler", "trainer"], "world_size": 1})
        )

        # 4a. Full-model warm start (load_path=legacy_iter, no filter, strict_resume=False) -> rejected.
        ckpt_legacy_warm = _make_local_filtered_checkpointer(
            tmp_path / "legacy_warm_run",
            load_path=str(legacy_iter),
            model_save_key_filter=[],
            load_ema_to_reg=False,
            keys_to_skip_loading=[],
            strict_resume=False,
            monkeypatch=monkeypatch,
        )
        m_lw = _ToyFilteredModel(with_lora=True, with_ema=True)
        opt_lw, sched_lw, scaler_lw = _dummy_training_objects(m_lw)
        with pytest.raises(ValueError, match="legacy adapter-only checkpoint"):
            ckpt_legacy_warm.load(m_lw, opt_lw, sched_lw, scaler_lw)

        # 4b. Drop-filter same-job resume (no filter, strict_resume=False) -> rejected.
        ckpt_legacy_drop = _make_local_filtered_checkpointer(
            legacy_run,
            load_path=str(full_base),
            model_save_key_filter=[],
            load_ema_to_reg=False,
            keys_to_skip_loading=[],
            strict_resume=False,
            monkeypatch=monkeypatch,
        )
        with pytest.raises(ValueError, match="legacy adapter-only checkpoint"):
            ckpt_legacy_drop.load(m_lw, opt_lw, sched_lw, scaler_lw)

        # 4c. Same-job resume keeping the filter restores frozen base (0.125) + adapter (0.375).
        ckpt_legacy_keep = _make_local_filtered_checkpointer(
            legacy_run,
            load_path=str(full_base),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=False,
            keys_to_skip_loading=["lora_"],
            strict_resume=False,
            monkeypatch=monkeypatch,
        )
        m_lk = _ToyFilteredModel(with_lora=True, with_ema=True)
        with torch.no_grad():
            m_lk.net.other_proj.weight.fill_(-7.0)
        opt_lk, sched_lk, scaler_lk = _dummy_training_objects(m_lk)
        assert ckpt_legacy_keep.load(m_lk, opt_lk, sched_lk, scaler_lk) == 10
        assert torch.allclose(m_lk.net.other_proj.weight, torch.full_like(m_lk.net.other_proj.weight, 0.125))
        assert torch.allclose(
            m_lk.net.q_proj_moe_gen.lora_B.weight,
            torch.full_like(m_lk.net.q_proj_moe_gen.lora_B.weight, 0.375),
        )

    def test_filtered_warm_start_and_resume_reject_in_flight_or_in_place_replaced_base(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Filtered warm start and resume reject active saving/deleting markers on the base and detect an
        in-place replacement at the same path via the lightweight generation fingerprint (local + S3)."""
        base_dir = tmp_path / "base" / "iter_000000100"
        _save_base_dcp(base_dir, reg_val=0.125, ema_val=0.125, bias_reg=1.0, bias_ema=1.0)
        run_root = tmp_path / "run"

        # 1. Warm start rejects active saving marker on the base.
        (base_dir / dcp_module.SAVING_MARKER).write_text("{}")
        model = _ToyFilteredModel(with_lora=True, with_ema=True)
        opt, sched, scaler = _dummy_training_objects(model)
        ckpt = _make_local_filtered_checkpointer(
            run_root,
            load_path=str(base_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        with pytest.raises(RuntimeError, match=dcp_module.SAVING_MARKER):
            ckpt.load(model, opt, sched, scaler)
        (base_dir / dcp_module.SAVING_MARKER).unlink()

        # 2. Clean warm start + save records base_checkpoint_fingerprint.
        assert ckpt.load(model, opt, sched, scaler) == 0
        ckpt.save(model, opt, sched, scaler, iteration=10)
        marker = json.loads((run_root / "checkpoints" / "iter_000000010" / dcp_module.COMPLETION_MARKER).read_text())
        assert isinstance(marker["base_checkpoint_fingerprint"], str)
        assert marker["base_checkpoint_fingerprint"].startswith("sha256:")

        # 3. Resume rejects active saving / deleting markers on the base.
        resumed = _ToyFilteredModel(with_lora=True, with_ema=True)
        r_opt, r_sched, r_scaler = _dummy_training_objects(resumed)
        for bad_marker in (dcp_module.SAVING_MARKER, dcp_module.DELETING_MARKER):
            (base_dir / bad_marker).write_text("{}")
            ckpt_bad = _make_local_filtered_checkpointer(
                run_root,
                load_path=str(base_dir),
                model_save_key_filter=["lora_", "expert_bias"],
                load_ema_to_reg=True,
                keys_to_skip_loading=["lora_"],
                monkeypatch=monkeypatch,
            )
            with pytest.raises(RuntimeError, match=bad_marker):
                ckpt_bad.load(resumed, r_opt, r_sched, r_scaler)
            (base_dir / bad_marker).unlink()

        # 4. In-place base replacement at the same path (0.125 -> 0.75) is caught by fingerprint on resume.
        _save_base_dcp(base_dir, reg_val=0.75, ema_val=0.75, bias_reg=1.0, bias_ema=1.0)
        ckpt_replaced = _make_local_filtered_checkpointer(
            run_root,
            load_path=str(base_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            strict_resume=True,
            monkeypatch=monkeypatch,
        )
        with pytest.raises(ValueError, match="base_checkpoint_fingerprint"):
            ckpt_replaced.load(resumed, r_opt, r_sched, r_scaler)

        # 5. S3 lightweight fingerprinting on MSCBackend & Boto3Backend detects ETag changes and rejects remaps.
        msc_etag = {"shard": "msc-etag-1"}

        class _FakeMSCStorageClient:
            def list(self, *, path: str, include_directories: bool = False, include_url_prefix: bool = False) -> Any:
                return iter(
                    [
                        SimpleNamespace(type="file", key=f"{path}.metadata", content_length=128, etag='"m1"'),
                        SimpleNamespace(
                            type="file",
                            key=f"{path}__0_0.distcp",
                            content_length=4096,
                            etag=f'"{msc_etag["shard"]}"',
                        ),
                    ]
                )

            def info(self, *, path: str, strict: bool = True) -> Any:
                raise FileNotFoundError(path)

        with monkeypatch.context() as s3_mp:
            fake_msc = SimpleNamespace(
                _storage_client=_FakeMSCStorageClient(),
                _translate_filepath=lambda filepath: filepath.removeprefix("s3://"),
            )
            s3_mp.setattr(dcp_module.easy_io, "get_file_backend", lambda *a, **k: fake_msc)
            msc_fp1 = dcp_module.compute_dcp_checkpoint_fingerprint(
                "s3://example-bucket/run/checkpoints/iter_000000100"
            )
            msc_etag["shard"] = "msc-etag-2"
            msc_fp2 = dcp_module.compute_dcp_checkpoint_fingerprint(
                "s3://example-bucket/run/checkpoints/iter_000000100"
            )
            assert msc_fp1 != msc_fp2

            remapped_msc = SimpleNamespace(
                _storage_client=_FakeMSCStorageClient(),
                _translate_filepath=lambda filepath: filepath.replace("s3://ckpt/", "example-bucket/", 1),
            )
            s3_mp.setattr(dcp_module.easy_io, "get_file_backend", lambda *a, **k: remapped_msc)
            with pytest.raises(ValueError, match="remapped by backend path_mapping"):
                dcp_module.compute_dcp_checkpoint_fingerprint("s3://ckpt/run/checkpoints/iter_000000100")

        etag_state = {"shard": "etag-gen1"}

        class _FakeS3Client:
            def list_objects_v2(self, *, Bucket: str, Prefix: str, **kwargs: Any) -> dict[str, Any]:
                if Prefix.endswith("model/"):
                    return {
                        "Contents": [
                            {"Key": f"{Prefix}.metadata", "Size": 128, "ETag": '"meta-1"'},
                            {"Key": f"{Prefix}__0_0.distcp", "Size": 4096, "ETag": f'"{etag_state["shard"]}"'},
                        ],
                        "IsTruncated": False,
                    }
                return {"Contents": [], "IsTruncated": False}

        with monkeypatch.context() as s3_mp:
            fake_boto3 = SimpleNamespace(_client=SimpleNamespace(_client=_FakeS3Client()))
            s3_mp.setattr(dcp_module.easy_io, "get_file_backend", lambda *a, **k: fake_boto3)
            fp1 = dcp_module.compute_dcp_checkpoint_fingerprint("s3://bucket/run/checkpoints/iter_000000100")
            etag_state["shard"] = "etag-gen2"
            fp2 = dcp_module.compute_dcp_checkpoint_fingerprint("s3://bucket/run/checkpoints/iter_000000100")
            assert fp1 != fp2

        # 6. Mid-read bracketing catches a base generation change during warm start before locking fingerprint.
        bracket_base = tmp_path / "bracket_base" / "iter_000000100"
        _save_base_dcp(bracket_base, reg_val=0.25, ema_val=0.25, bias_reg=1.0, bias_ema=1.0)
        warm_fps = iter(["sha256:before-warm", "sha256:after-warm"])
        with monkeypatch.context() as fp_mp:
            fp_mp.setattr(dcp_module, "compute_dcp_checkpoint_fingerprint", lambda *a, **k: next(warm_fps))
            ckpt_mid = _make_local_filtered_checkpointer(
                tmp_path / "bracket_run",
                load_path=str(bracket_base),
                model_save_key_filter=["lora_", "expert_bias"],
                load_ema_to_reg=True,
                keys_to_skip_loading=["lora_"],
                monkeypatch=fp_mp,
            )
            m_mid = _ToyFilteredModel(with_lora=True, with_ema=True)
            o_mid, s_mid, sc_mid = _dummy_training_objects(m_mid)
            with pytest.raises(RuntimeError, match="changed during load"):
                ckpt_mid.load(m_mid, o_mid, s_mid, sc_mid)
            assert ckpt_mid._locked_base_checkpoint_fingerprint is None

        # 7. Byte-identical local backup restore (new inodes at the same path) keeps the same portable
        #    base_checkpoint_fingerprint and resumes cleanly.
        import shutil

        backup_base = tmp_path / "backup_base" / "iter_000000100"
        _save_base_dcp(backup_base, reg_val=0.25, ema_val=0.25, bias_reg=1.0, bias_ema=1.0)
        backup_run = tmp_path / "backup_run"
        ckpt_b1 = _make_local_filtered_checkpointer(
            backup_run,
            load_path=str(backup_base),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        m_b = _ToyFilteredModel(with_lora=True, with_ema=True)
        o_b, s_b, sc_b = _dummy_training_objects(m_b)
        assert ckpt_b1.load(m_b, o_b, s_b, sc_b) == 0
        ckpt_b1.save(m_b, o_b, s_b, sc_b, iteration=12)

        backup_copy = tmp_path / "backup_copy_tmp"
        shutil.copytree(backup_base, backup_copy, copy_function=shutil.copy2)
        orig_ino = (backup_base / "model" / ".metadata").stat().st_ino
        # Keep the old directory allocated while moving the copy into place so the filesystem cannot recycle orig_ino.
        backup_base.rename(tmp_path / "backup_base_old")
        backup_copy.rename(backup_base)
        assert (backup_base / "model" / ".metadata").stat().st_ino != orig_ino

        ckpt_b2 = _make_local_filtered_checkpointer(
            backup_run,
            load_path=str(backup_base),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        m_b2 = _ToyFilteredModel(with_lora=True, with_ema=True)
        o_b2, s_b2, sc_b2 = _dummy_training_objects(m_b2)
        assert ckpt_b2.load(m_b2, o_b2, s_b2, sc_b2) == 12

    def test_checkpoint_config_filter_is_fresh_per_instance_and_kw_only(self) -> None:
        """``model_save_key_filter`` must not share a mutable default list or shift positional args before ``jit``."""
        from cosmos_framework.configs.core.config import (
            CheckpointConfig,
            JITConfig,
            ObjectStoreConfig,
        )

        cfg1 = CheckpointConfig()
        cfg1.model_save_key_filter.append("lora_")
        cfg2 = CheckpointConfig()
        assert cfg2.model_save_key_filter == []

        custom_jit = JITConfig(enabled=True)
        cfg_pos = CheckpointConfig(
            None,
            None,
            False,
            None,
            64 * 1024 * 1024,
            False,
            ObjectStoreConfig(),
            999999999,
            0,
            True,
            True,
            ObjectStoreConfig(),
            "",
            False,
            False,
            [],
            custom_jit,
        )
        assert cfg_pos.jit == custom_jit
        assert cfg_pos.model_save_key_filter == []

    def test_local_warm_start_prefers_direct_model_dir_and_preserves_unfiltered_selection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Unfiltered warm starts keep base directory selection unchanged, and an explicitly usable local
        checkpoint (``<load_path>/model``) takes precedence over ``latest_checkpoint.txt`` even when filtered."""
        direct_dir = tmp_path / "direct_ckpt"
        _save_base_dcp(direct_dir, reg_val=0.25, ema_val=0.25, bias_reg=1.0, bias_ema=1.0)
        other_iter = direct_dir / "iter_000000999"
        _save_base_dcp(other_iter, reg_val=0.9, ema_val=0.9, bias_reg=1.0, bias_ema=1.0)
        (direct_dir / "latest_checkpoint.txt").write_text("iter_000000999\n")

        # 1. Both unfiltered and filtered warm starts use direct_dir when direct_dir/model exists.
        for flt in ([], ["lora_"]):
            ckpt = _make_local_filtered_checkpointer(
                tmp_path / f"run_direct_{len(flt)}",
                load_path=str(direct_dir),
                model_save_key_filter=flt,
                monkeypatch=monkeypatch,
            )
            _, source = ckpt.keys_to_resume_during_load()
            assert source is not None
            assert source.path == str(direct_dir)

        # 2. Job root without direct model/: unfiltered preserves raw path, filtered resolves latest pointer.
        job_root = tmp_path / "job_root"
        job_iter = job_root / "checkpoints" / "iter_000000100"
        _save_base_dcp(job_iter, reg_val=0.25, ema_val=0.25, bias_reg=1.0, bias_ema=1.0)
        (job_root / "checkpoints" / "latest_checkpoint.txt").write_text("iter_000000100\n")

        ckpt_unfiltered = _make_local_filtered_checkpointer(
            tmp_path / "run_root_unfiltered",
            load_path=str(job_root),
            model_save_key_filter=[],
            monkeypatch=monkeypatch,
        )
        _, src_unfiltered = ckpt_unfiltered.keys_to_resume_during_load()
        assert src_unfiltered is not None
        assert src_unfiltered.path == str(job_root)

        ckpt_filtered = _make_local_filtered_checkpointer(
            tmp_path / "run_root_filtered",
            load_path=str(job_root),
            model_save_key_filter=["lora_"],
            monkeypatch=monkeypatch,
        )
        _, src_filtered = ckpt_filtered.keys_to_resume_during_load()
        assert src_filtered is not None
        assert src_filtered.path == str(job_iter.resolve())

        # 3. Direct DCP in a directory literally named 'checkpoints' (with a pointer to another iter)
        #    round-trips warm start -> filtered save -> same-job resume consistently.
        ckpt_named_dir = tmp_path / "named_parent" / "checkpoints"
        _save_base_dcp(ckpt_named_dir, reg_val=0.3, ema_val=0.3, bias_reg=1.0, bias_ema=1.0)
        (ckpt_named_dir / "latest_checkpoint.txt").write_text("iter_000000999\n")
        named_run = tmp_path / "named_checkpoints_run"
        ckpt_n1 = _make_local_filtered_checkpointer(
            named_run,
            load_path=str(ckpt_named_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        m_n1 = _ToyFilteredModel(with_lora=True, with_ema=True)
        o_n1, s_n1, sc_n1 = _dummy_training_objects(m_n1)
        assert ckpt_n1.load(m_n1, o_n1, s_n1, sc_n1) == 0
        ckpt_n1.save(m_n1, o_n1, s_n1, sc_n1, iteration=50)

        ckpt_n2 = _make_local_filtered_checkpointer(
            named_run,
            load_path=str(ckpt_named_dir),
            model_save_key_filter=["lora_", "expert_bias"],
            load_ema_to_reg=True,
            keys_to_skip_loading=["lora_"],
            monkeypatch=monkeypatch,
        )
        m_n2 = _ToyFilteredModel(with_lora=True, with_ema=True)
        o_n2, s_n2, sc_n2 = _dummy_training_objects(m_n2)
        assert ckpt_n2.load(m_n2, o_n2, s_n2, sc_n2) == 50


def _two_rank_metadata_failure_worker(rank: int, root: str, mode: str) -> None:
    """Two-rank Gloo worker confirming rank-local metadata read errors never hang peer ranks."""
    from datetime import timedelta

    from cosmos_framework.checkpoint import lora_overlay as overlay_module
    from cosmos_framework.configs.core.config import ObjectStoreConfig

    dcp_module.dist.init_process_group(
        "gloo",
        init_method=f"file://{root}/rendezvous_{mode}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        base_dir = Path(root) / "base" / "iter_000000100"
        if mode == "filtered_warm_start_metadata_error":
            ckpt = dcp_module.DistributedCheckpointer.__new__(dcp_module.DistributedCheckpointer)
            ckpt.config_checkpoint = SimpleNamespace(load_ema_to_reg=False, kv_init=None, dcp_load_dedup=True)
            ckpt._last_warm_start_kv_conversion = None
            model = _ToyFilteredModel(with_lora=True, with_ema=False)
            source = dcp_module.CheckpointLoadSource(
                path=str(base_dir), object_store=ObjectStoreConfig(), backend_key=None, warm_start=True
            )

            class _Rank1BadMetadataReader(dcp_module.FileSystemReader):
                def read_metadata(self) -> Any:
                    if rank == 1:
                        raise RuntimeError("rank1 metadata read failure")
                    return super().read_metadata()

            reader = _Rank1BadMetadataReader(str(base_dir / "model"))
            planner = dcp_module.CustomLoadPlanner(
                allow_partial_load=True, keys_to_skip_loading=["lora_"], dedup=True, global_rank=rank
            )
            with pytest.raises(RuntimeError, match="frozen base model metadata preflight failed on at least one rank"):
                ckpt._load_model_component(
                    model,
                    source,
                    str(base_dir / "model"),
                    reader,
                    planner,
                    ["lora_"],
                    rank,
                    omitted_key_filter=["lora_", "expert_bias"],
                )
        elif mode == "lora_overlay_metadata_error":
            overlay_dir = Path(root) / "overlay"
            model = _ToyFilteredModel(with_lora=True, with_ema=False)
            orig_open = overlay_module._open_overlay_storage_reader

            def _fail_rank1_open(*args: Any, **kwargs: Any) -> Any:
                if rank == 1:
                    raise RuntimeError("rank1 overlay metadata read failure")
                return orig_open(*args, **kwargs)

            overlay_module._open_overlay_storage_reader = _fail_rank1_open
            try:
                with pytest.raises(RuntimeError, match="LoRA overlay metadata preflight failed on at least one rank"):
                    overlay_module.load_lora_dcp_overlay(
                        model,
                        overlay_module.LoRAOverlayConfig(checkpoint_path=str(overlay_dir)),
                        prefer_ema=False,
                    )
            finally:
                overlay_module._open_overlay_storage_reader = orig_open
        elif mode == "filtered_resume_adapter_read_error":
            overlay_dir = Path(root) / "overlay"
            ckpt = dcp_module.DistributedCheckpointer.__new__(dcp_module.DistributedCheckpointer)
            ckpt.config_checkpoint = SimpleNamespace(load_ema_to_reg=False, kv_init=None, dcp_load_dedup=False)
            ckpt._last_warm_start_kv_conversion = None
            model = _ToyFilteredModel(with_lora=True, with_ema=False)
            source = dcp_module.CheckpointLoadSource(
                path=str(overlay_dir), object_store=ObjectStoreConfig(), backend_key=None, warm_start=False
            )
            reader = dcp_module.FileSystemReader(str(overlay_dir / "model"))
            planner = dcp_module.CustomLoadPlanner(
                allow_partial_load=False, keys_to_skip_loading=[], dedup=False, global_rank=rank
            )
            orig_dcp_load = dcp_module.dcp.load

            def _fail_rank1_adapter_read(*args: Any, **kwargs: Any) -> Any:
                if rank == 1:
                    raise RuntimeError("rank1 adapter shard read failure")
                return orig_dcp_load(*args, **kwargs)

            dcp_module.dcp.load = _fail_rank1_adapter_read
            try:
                with pytest.raises(RuntimeError, match="frozen base model read failed on at least one rank"):
                    ckpt._load_model_component(
                        model,
                        source,
                        str(overlay_dir / "model"),
                        reader,
                        planner,
                        [],
                        rank,
                        key_filter=["lora_"],
                    )
            finally:
                dcp_module.dcp.load = orig_dcp_load
    finally:
        dcp_module.dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "mode",
    ["filtered_warm_start_metadata_error", "lora_overlay_metadata_error", "filtered_resume_adapter_read_error"],
)
def test_two_rank_gloo_metadata_read_failures_converge_without_hanging(tmp_path: Path, mode: str) -> None:
    """Rank-local metadata/read failures in filtered base, adapter replay, and LoRA overlay abort every rank."""
    import torch.multiprocessing as mp

    base_dir = tmp_path / "base" / "iter_000000100"
    _save_base_dcp(base_dir, reg_val=0.25, ema_val=0.25, bias_reg=1.0, bias_ema=1.0)
    if mode in ("lora_overlay_metadata_error", "filtered_resume_adapter_read_error"):
        overlay_dir = tmp_path / "overlay"
        model = _ToyFilteredModel(with_lora=True, with_ema=False)
        sd = {k: v for k, v in dcp_module.ModelWrapper(model).state_dict().items() if "lora_" in k}
        dcp_module.dcp.save(sd, storage_writer=dcp_module.FileSystemWriter(str(overlay_dir / "model")), no_dist=True)
    mp.spawn(_two_rank_metadata_failure_worker, args=(str(tmp_path), mode), nprocs=2, join=True)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("backend", "expected_device"), [("gloo", "cpu"), ("nccl", 2)])
@pytest.mark.parametrize(("local_failed", "peer_failed"), [(False, False), (True, False), (False, True)])
def test_save_failure_flag_uses_collective_backend(
    backend: str,
    expected_device: str | int,
    local_failed: bool,
    peer_failed: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Gloo CPU writer must not allocate a flag on its nearly-full training GPU."""
    monkeypatch.setattr(dcp_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dcp_module.dist, "get_backend", lambda: backend)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    devices: list[str | int] = []
    tensor = torch.tensor

    def current_device() -> int:
        assert backend == "nccl", "Gloo checkpoint agreement must stay on CPU"
        return 2

    def make_flag(value: int, *, device: str | int) -> torch.Tensor:
        devices.append(device)
        return tensor(value, device="cpu")

    def agree(flag: torch.Tensor, *, op: object) -> None:
        assert op == dcp_module.dist.ReduceOp.MAX
        assert flag.item() == int(local_failed)
        flag.fill_(int(local_failed or peer_failed))

    monkeypatch.setattr(torch.cuda, "current_device", current_device)
    monkeypatch.setattr(torch, "tensor", make_flag)
    monkeypatch.setattr(dcp_module.dist, "all_reduce", agree)
    error = ValueError("injected local storage error") if local_failed else None
    if local_failed or peer_failed:
        with pytest.raises(RuntimeError, match="saving marker failed") as caught:
            dcp_module.DistributedCheckpointer._raise_if_any_rank_failed(error, "saving marker")
        assert caught.value.__cause__ is error
    else:
        dcp_module.DistributedCheckpointer._raise_if_any_rank_failed(None, "saving marker")
    assert devices == [expected_device]


@pytest.mark.L0
@pytest.mark.CPU
def test_cpu_checkpoint_with_visible_gpu_never_opens_cuda_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real DCP filesystem writer must keep staged CPU tensors off the training GPU."""
    checkpointer = _resume_checkpointer(str(tmp_path))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)

    def no_cuda(*args: object, **kwargs: object) -> None:
        raise AssertionError("CPU checkpoint attempted a CUDA device or stream operation")

    for name in ("current_device", "set_device", "current_stream"):
        monkeypatch.setattr(torch.cuda, name, no_cuda)
    checkpoint = tmp_path / "iter_000000002"
    expected = torch.tensor([1.0, 2.0])
    checkpointer.save_state_dict_worker({"model": ({"weight": expected}, str(checkpoint / "model"))}, checkpoint.name)
    restored = {"weight": torch.empty(2)}
    dcp_module.dcp.load(restored, checkpoint_id=checkpoint / "model")
    torch.testing.assert_close(restored["weight"], expected, rtol=0, atol=0)
    assert (checkpoint / dcp_module.COMPLETION_MARKER).is_file()
    assert not (checkpoint / dcp_module.SAVING_MARKER).exists()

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
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch

from cosmos_framework.checkpoint import dcp as dcp_module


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

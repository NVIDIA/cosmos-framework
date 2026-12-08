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

"""The component-level checkpoint API of ``DistributedCheckpointer``: a caller that owns its own checkpoint
transaction writes and reads named components through the same DCP writers, markers and background hand-over the
trainer's ``save``/``load`` use, without the trainer's component layout.

Single process, no process group: DCP falls back to its single-rank path, which is what these tests exercise. The
background writer is covered through the queue payload (``ComponentSaveJob`` vs the trainer's tuple), not a spawned
process."""

from __future__ import annotations

import json
import queue
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.checkpoint.api import CheckpointException

from cosmos_framework.checkpoint import dcp as dcp_module


def _checkpointer(save_dirname: Path, receipts: list[dcp_module.SaveDone]) -> dcp_module.DistributedCheckpointer:
    """A synchronous local checkpointer with only what the component API reads (``__init__`` wants a job config and,
    in async mode, a live process group)."""
    checkpointer = object.__new__(dcp_module.DistributedCheckpointer)
    checkpointer.ssd_snapshot = None
    checkpointer.mapped_snapshot = None
    checkpointer.async_mode = dcp_module.AsyncMode.DISABLED
    checkpointer.callbacks = None
    checkpointer._local_dirname = str(save_dirname)
    checkpointer.save_to_object_store = False
    checkpointer.save_s3_backend_key = None
    checkpointer.config_checkpoint = SimpleNamespace(
        save_to_object_store=SimpleNamespace(bucket="", credentials=""), enable_gcs_patch_in_boto3=False
    )
    checkpointer.on_save_complete = receipts.append
    checkpointer._component_save_hints = None
    return checkpointer


def _components() -> dict[str, dict]:
    torch.manual_seed(0)
    return {
        "model": {"layer.weight": torch.randn(4, 3), "layer.bias": torch.randn(4)},
        "optim": {
            "state": {"0": {"exp_avg": torch.randn(4, 3), "step": torch.tensor(3.0)}},
            "param_groups": [{"lr": 0.1}],
        },
        "trainer": {"iteration": 3, "objective": {"name": "sft", "reduction": "token_sum"}},
        "cursor": {"rank": 0, "position": 42},
    }


@pytest.mark.L0
@pytest.mark.CPU
def test_save_components_writes_dcp_components_pickles_and_markers_without_moving_the_pointer(tmp_path: Path) -> None:
    receipts: list[dcp_module.SaveDone] = []
    checkpointer = _checkpointer(tmp_path / "checkpoints", receipts)
    location = tmp_path / "elsewhere" / "iter_000003"

    checkpointer.save_components(str(location), _components(), iteration=3, pickled_components=("cursor",))

    for name in ("model", "optim", "trainer"):
        assert (location / name / ".metadata").is_file(), name
    assert (location / "cursor" / "rank_0.pkl").is_file()
    marker = json.loads((location / dcp_module.COMPLETION_MARKER).read_text())
    assert marker["components"] == ["model", "optim", "trainer"] and marker["world_size"] == 1
    assert not (location / dcp_module.SAVING_MARKER).exists()
    # The caller owns the pointer: this checkpointer's latest_checkpoint.txt is untouched.
    assert not (tmp_path / "checkpoints" / "latest_checkpoint.txt").exists()
    assert [(r.iteration, r.succeeded) for r in receipts] == [(3, True)]
    assert checkpointer.completed_components(str(location)) == ["model", "optim", "trainer"]


@pytest.mark.L0
@pytest.mark.CPU
def test_load_component_round_trips_tensors_bitwise_and_pickles_by_rank(tmp_path: Path) -> None:
    checkpointer = _checkpointer(tmp_path / "checkpoints", [])
    location = str(tmp_path / "iter_000003")
    saved = _components()
    checkpointer.save_components(location, saved, iteration=3, pickled_components=("cursor",))

    target = {"layer.weight": torch.zeros(4, 3), "layer.bias": torch.zeros(4)}
    loaded = checkpointer.load_component(location, "model", target)
    assert loaded is target
    for key, value in saved["model"].items():
        assert torch.equal(loaded[key], value), key
    optim = checkpointer.load_component(
        location,
        "optim",
        {"state": {"0": {"exp_avg": torch.zeros(4, 3), "step": torch.tensor(0.0)}}, "param_groups": [{"lr": 0.0}]},
    )
    assert torch.equal(optim["state"]["0"]["exp_avg"], saved["optim"]["state"]["0"]["exp_avg"])
    assert float(optim["state"]["0"]["step"]) == 3.0 and optim["param_groups"][0]["lr"] == 0.1
    trainer = checkpointer.load_component(
        location, "trainer", {"iteration": 0, "objective": {"name": "", "reduction": ""}}
    )
    assert trainer == saved["trainer"]
    assert checkpointer.load_pickled_component(location, "cursor") == saved["cursor"]
    assert checkpointer.load_pickled_component(location, "cursor", rank=5) is None
    # A requested key the component lacks is a strict failure unless the caller allows a partial read. DCP raises its
    # CheckpointException, a BaseException subclass, which is what a strict caller sees.
    with pytest.raises(CheckpointException, match="Missing key"):
        checkpointer.load_component(location, "trainer", {"iteration": 0, "missing": 1})
    partial = checkpointer.load_component(location, "trainer", {"iteration": 0, "missing": 1}, allow_partial=True)
    assert partial["iteration"] == 3 and partial["missing"] == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_a_name_under_save_dirname_may_move_the_pointer_but_a_complete_location_may_not(tmp_path: Path) -> None:
    checkpointer = _checkpointer(tmp_path / "checkpoints", [])

    checkpointer.save_components("iter_000000003", {"model": _components()["model"]}, iteration=3, update_latest=True)

    assert (tmp_path / "checkpoints" / "iter_000000003" / "model" / ".metadata").is_file()
    assert (tmp_path / "checkpoints" / "latest_checkpoint.txt").read_text().strip() == "iter_000000003"
    with pytest.raises(ValueError, match="complete location"):
        checkpointer.save_components(
            str(tmp_path / "other" / "iter_000000004"),
            {"model": _components()["model"]},
            iteration=4,
            update_latest=True,
        )
    with pytest.raises(ValueError, match="at least one component"):
        checkpointer.save_components(str(tmp_path / "empty"), {}, iteration=1)


@pytest.mark.L0
@pytest.mark.CPU
def test_only_pickled_components_still_commit_a_completion_marker(tmp_path: Path) -> None:
    receipts: list[dcp_module.SaveDone] = []
    checkpointer = _checkpointer(tmp_path / "checkpoints", receipts)
    location = str(tmp_path / "iter_000000001")

    checkpointer.save_components(location, {"cursor": {"position": 1}}, iteration=1, pickled_components=("cursor",))

    assert checkpointer.completed_components(location) == []
    assert checkpointer.load_pickled_component(location, "cursor") == {"position": 1}
    assert [(r.iteration, r.succeeded) for r in receipts] == [(1, True)]


@pytest.mark.L0
@pytest.mark.CPU
def test_a_failed_pickle_write_leaves_the_saving_mark_and_commits_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pickle is rank-local; the outcome is agreed before rank 0 commits (review of 1cd37fd95c7): a failure raises,
    no completion marker is written, the saving mark stays so resume rejects the directory, and no receipt is given."""
    receipts: list[dcp_module.SaveDone] = []
    checkpointer = _checkpointer(tmp_path / "checkpoints", receipts)
    location = tmp_path / "iter_000000002"

    def fail(_obj: object, _output_dir: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(checkpointer, "_save_as_pkl", fail)
    with pytest.raises(RuntimeError, match="pickle write .* failed"):
        checkpointer.save_components(
            str(location), {"cursor": {"position": 2}}, iteration=2, pickled_components=("cursor",)
        )
    assert (location / dcp_module.SAVING_MARKER).is_file() and not (location / dcp_module.COMPLETION_MARKER).exists()
    assert checkpointer.completed_components(str(location)) is None
    assert receipts == []


@pytest.mark.L0
@pytest.mark.CPU
def test_a_failed_commit_of_a_sharded_save_raises_and_gives_no_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The writer's barrier precedes rank 0's commit (completion marker, pointer): the outcome is agreed across
    ranks afterwards, so a commit failure raises on every rank, no success receipt is given and the directory keeps
    its saving mark (resume rejects it)."""
    receipts: list[dcp_module.SaveDone] = []
    checkpointer = _checkpointer(tmp_path / "checkpoints", receipts)
    location = tmp_path / "iter_000000004"
    write_marker = checkpointer._write_checkpoint_marker

    def failing_commit(checkpoint_file: str, name: str, payload: dict) -> None:
        if name == dcp_module.COMPLETION_MARKER:
            raise OSError("object store refused the completion marker")
        write_marker(checkpoint_file, name, payload)

    monkeypatch.setattr(checkpointer, "_write_checkpoint_marker", failing_commit)
    with pytest.raises(RuntimeError, match="component save commit .* failed"):
        checkpointer.save_components(str(location), {"model": _components()["model"]}, iteration=4)
    assert (location / "model" / ".metadata").is_file(), "the shards themselves were written"
    assert (location / dcp_module.SAVING_MARKER).is_file() and not (location / dcp_module.COMPLETION_MARKER).exists()
    assert checkpointer.completed_components(str(location)) is None
    assert receipts == []


@pytest.mark.L0
@pytest.mark.CPU
def test_an_unfinished_save_reports_no_completed_components(tmp_path: Path) -> None:
    checkpointer = _checkpointer(tmp_path / "checkpoints", [])
    location = tmp_path / "iter_000000009"
    location.mkdir()
    assert checkpointer.completed_components(str(location)) is None
    (location / dcp_module.COMPLETION_MARKER).write_text(json.dumps({"components": ["model"], "world_size": 1}))
    assert checkpointer.completed_components(str(location)) == ["model"]
    (location / dcp_module.SAVING_MARKER).write_text(json.dumps({"components": ["model", "optim"]}))
    assert checkpointer.completed_components(str(location)) is None


@pytest.mark.L0
@pytest.mark.CPU
def test_background_hand_over_carries_the_component_job_only_while_hints_are_set() -> None:
    """The trainer's save keeps its bare tuple (and the writer keeps reading the iteration out of the trainer
    component); a component-level save names its iteration and pointer decision in a ComponentSaveJob."""
    checkpointer = object.__new__(dcp_module.DistributedCheckpointer)
    checkpointer.mp_queue_send = queue.Queue()
    checkpointer._component_save_hints = None

    staged = {"model": ({"w": torch.zeros(1)}, "/x/iter_000000002/model")}
    checkpointer._enqueue_save(staged, "iter_000000002")
    legacy = checkpointer.mp_queue_send.get_nowait()
    assert isinstance(legacy, tuple) and legacy[1] == "iter_000000002"

    checkpointer._component_save_hints = (7, False, ())
    checkpointer._enqueue_save(staged, "/x/iter_000000007")
    job = checkpointer.mp_queue_send.get_nowait()
    assert isinstance(job, dcp_module.ComponentSaveJob)
    assert dcp_module._resolve_save_job(job) == (staged, "/x/iter_000000007", 7, False, ())

    # The legacy tuple keeps pickling the trainer's dataloader component.
    trainer_tuple = ({"trainer": ({"iteration": 11}, "/y/iter_000000011/trainer")}, "iter_000000011")
    assert dcp_module._resolve_save_job(trainer_tuple) == (
        trainer_tuple[0],
        "iter_000000011",
        11,
        True,
        ("dataloader",),
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_a_finished_background_save_reaches_on_save_complete_after_the_callbacks() -> None:
    order: list[str] = []
    checkpointer = object.__new__(dcp_module.DistributedCheckpointer)
    checkpointer.ssd_snapshot = None
    checkpointer.mapped_snapshot = None
    checkpointer.callbacks = SimpleNamespace(
        on_save_checkpoint_success=lambda iteration, elapsed_time: order.append(f"callbacks:{iteration}")
    )
    checkpointer.on_save_complete = lambda done: order.append(f"complete:{done.iteration}:{done.succeeded}")
    checkpointer.checkpoint_in_progress = True

    assert checkpointer._report_save_result(dcp_module.SaveDone(5, 1.5, True)) is True
    assert order == ["callbacks:5", "complete:5:True"]
    assert checkpointer.checkpoint_in_progress is False
    # A failed save is reported to the receipt hook too (the callbacks only hear about successes).
    checkpointer.checkpoint_in_progress = True
    assert checkpointer._report_save_result(dcp_module.SaveDone(6, 0.1, False)) is False
    assert order[-1] == "complete:6:False"


@pytest.mark.L0
@pytest.mark.CPU
def test_pinned_staging_buffer_is_rebuilt_when_the_component_structure_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model-only cadence save followed by a full emergency save changes the staged keys; the pinned template from the
    first save must be rebuilt, not handed to PyTorch's copier, which rejects a companion with different keys."""
    import contextlib

    from torch.distributed import _state_dict_utils

    checkpoint_structure_mismatch = dcp_module.checkpoint_structure_mismatch
    assert checkpoint_structure_mismatch({"model": ({"w": 1}, "p")}, {"model": ({"w": 2}, "p")}) is None
    assert "dictionary keys differ" in str(checkpoint_structure_mismatch({"model": 1, "optim": 2}, {"model": 1}))
    assert "sequence lengths differ" in str(checkpoint_structure_mismatch({"g": [1, 2]}, {"g": [1]}))

    checkpointer = object.__new__(dcp_module.DistributedCheckpointer)
    checkpointer.async_mode = dcp_module.AsyncMode.ASYNC_WITH_PINNED_MEM
    created: list[dict] = []
    enqueued: list[tuple[dict, str]] = []
    monkeypatch.setattr(
        _state_dict_utils,
        "_create_cpu_state_dict",
        lambda sd, **kw: created.append(sd) or {k: v for k, v in sd.items()},
    )
    monkeypatch.setattr(_state_dict_utils, "_copy_state_dict", lambda sd, cpu, **kw: cpu)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda *_: contextlib.nullcontext())
    checkpointer.staging_stream = SimpleNamespace(wait_stream=lambda *_: None, synchronize=lambda: None)
    checkpointer._enqueue_save = lambda state, file: enqueued.append((state, file))
    checkpointer.cpu_offload_state_dict = None
    checkpointer.checkpoint_in_progress = False

    model_only = {"model": ({"w": torch.zeros(1)}, "a/model")}
    checkpointer._checkpoint_async_with_pinned_memory("a", model_only)
    assert len(created) == 1 and set(enqueued[-1][0]) == {"model"}
    checkpointer._checkpoint_async_with_pinned_memory("b", model_only)
    assert len(created) == 1  # same structure: the template is reused
    full = {"model": ({"w": torch.zeros(1)}, "c/model"), "optim": ({"m": torch.zeros(1)}, "c/optim")}
    checkpointer._checkpoint_async_with_pinned_memory("c", full)
    assert len(created) == 2 and set(enqueued[-1][0]) == {"model", "optim"}


@pytest.mark.L0
@pytest.mark.CPU
def test_async_save_components_hands_the_writer_a_component_job_end_to_end(tmp_path: Path) -> None:
    """`save_components` in asynchronous mode: the hints are set only around the staging call, the queue payload is a
    `ComponentSaveJob` carrying iteration, pointer decision and (no) pickled keys, and the worker side writes exactly
    that save -- including a second save with a different component set."""
    receipts: list[dcp_module.SaveDone] = []
    checkpointer = _checkpointer(tmp_path / "checkpoints", receipts)
    checkpointer.async_mode = dcp_module.AsyncMode.ASYNC_WITH_PINNED_MEM
    checkpointer.mp_queue_send = queue.Queue()
    checkpointer.checkpoint_in_progress = False
    checkpointer.deferred_save_failure = None
    checkpointer._component_save_hints = None
    checkpointer._wait_for_previous_async_checkpoint = lambda: None
    # Staging is the GPU-side pinned copy; here the staged dict is handed over as is.
    checkpointer._checkpoint_async_with_pinned_memory = lambda file, state: (
        checkpointer._enqueue_save(state, file),
        setattr(checkpointer, "checkpoint_in_progress", True),
    )

    def run_job() -> dcp_module.ComponentSaveJob:
        job = checkpointer.mp_queue_send.get_nowait()
        assert isinstance(job, dcp_module.ComponentSaveJob)
        state, file, iteration, update_latest, pickled = dcp_module._resolve_save_job(job)
        checkpointer.save_state_dict_worker(state, file, update_latest=update_latest, pickled_keys=pickled)
        return job

    first = str(tmp_path / "iter_000000002")
    checkpointer.save_components(first, {"model": {"w": torch.ones(2)}}, iteration=2)
    assert checkpointer._component_save_hints is None  # cleared after the hand-over
    job = run_job()
    assert (job.iteration, job.update_latest, job.pickled_keys) == (2, False, ())
    assert checkpointer.completed_components(first) == ["model"]

    second = str(tmp_path / "iter_000000004")
    checkpointer.save_components(
        second, {"model": {"w": torch.ones(2)}, "optim": {"m": torch.zeros(2)}}, iteration=4, pickled_components=()
    )
    job = run_job()
    assert set(job.state_dict) == {"model", "optim"} and job.iteration == 4
    assert checkpointer.completed_components(second) == ["model", "optim"]
    assert not list(tmp_path.rglob("latest_checkpoint.txt"))


@pytest.mark.L0
@pytest.mark.CPU
def test_a_component_named_dataloader_is_a_dcp_component_unless_pickling_is_requested(tmp_path: Path) -> None:
    checkpointer = _checkpointer(tmp_path / "checkpoints", [])
    location = str(tmp_path / "iter_000000003")
    checkpointer.save_components(
        location, {"dataloader": {"cursor": torch.tensor([3])}}, iteration=3, pickled_components=()
    )
    assert (Path(location) / "dataloader" / ".metadata").is_file()
    assert not list((Path(location) / "dataloader").glob("rank_*.pkl"))
    assert checkpointer.completed_components(location) == ["dataloader"]


@pytest.mark.L0
@pytest.mark.CPU
def test_a_complete_location_must_be_on_the_checkpointers_save_store(tmp_path: Path) -> None:
    """The shard writer, pickles and markers all come from the save store, so a location on another store is refused
    instead of being split across two stores."""
    local = _checkpointer(tmp_path / "checkpoints", [])
    with pytest.raises(ValueError, match="object-store location"):
        local.save_components("s3://bucket/run/iter_000000002", {"model": {"w": torch.ones(1)}}, iteration=2)
    local.save_to_object_store = True
    with pytest.raises(ValueError, match="local location"):
        local.save_components(str(tmp_path / "iter_000000002"), {"model": {"w": torch.ones(1)}}, iteration=2)
    # Reads are not bound to the save store: a complete local location resolves as given.
    local.save_to_object_store = False
    assert local.completed_components(str(tmp_path / "absent")) is None


@pytest.mark.L0
@pytest.mark.CPU
def test_a_failed_saving_mark_raises_before_any_component_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0's saving mark is agreed across ranks (the agreement is the wait for the mark), so a disk or object-store
    refusal raises on every rank instead of parking the peers in a barrier rank 0 never reaches."""
    receipts: list[dcp_module.SaveDone] = []
    checkpointer = _checkpointer(tmp_path / "checkpoints", receipts)
    location = tmp_path / "iter_000000005"

    def refuse(checkpoint_file: str, name: str, payload: dict) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(checkpointer, "_write_checkpoint_marker", refuse)
    with pytest.raises(RuntimeError, match=r"(saving marker|component save commit) .* failed"):
        checkpointer.save_components(str(location), {"model": _components()["model"]}, iteration=5)
    assert not (location / "model").exists(), "nothing was written after the mark failed"
    assert receipts == []

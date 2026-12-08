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

"""Checkpoint snapshots must observe pending updates and release saved buffers safely."""

import gc
import queue
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist

from cosmos_framework.checkpoint import dcp as dcp_module
from cosmos_framework.checkpoint.dcp import AsyncMode, DistributedCheckpointer, SaveDone
from cosmos_framework.checkpoint.ssd_staging import MappedSnapshot, SSDSnapshot, SSDStager


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.parametrize("use_default_stream", [True, False])
@pytest.mark.parametrize("mode", [AsyncMode.ASYNC_WITH_PINNED_MEM, AsyncMode.ASYNC_WITH_SSD])
def test_staging_waits_for_pending_updates(
    use_default_stream: bool, mode: AsyncMode, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    checkpointer = object.__new__(DistributedCheckpointer)
    checkpointer.async_mode = mode
    checkpointer.config_checkpoint = SimpleNamespace(dcp_staging_dir=str(tmp_path), dcp_staging_chunk_bytes=4096)
    checkpointer.ssd_stager = None
    checkpointer.ssd_snapshot = None
    checkpointer.callbacks = None
    monkeypatch.setenv("LOCAL_RANK", "0")
    # This test isolates stream ordering; distributed save/load is covered separately.
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)
    checkpointer.cpu_offload_state_dict = None
    checkpointer.staging_stream = torch.cuda.Stream()
    checkpointer.mp_queue_send = queue.Queue()
    stage = checkpointer._checkpoint_async
    weights = torch.zeros(16, device="cuda")  # [16]
    moment = torch.zeros(16, device="cuda")  # [16]
    state = {
        "model": ({"weights": weights}, "checkpoint/model"),
        "optim": ({"exp_avg": moment, "step": 0}, "checkpoint/optim"),
    }
    # Allocate and warm up the reusable pinned buffer before queueing updates.
    stage("iter_000000000", state)
    checkpointer.mp_queue_send.get_nowait()
    checkpointer._report_save_result(SaveDone(0, 0.0, True))
    torch.cuda.synchronize()
    producer = torch.cuda.default_stream() if use_default_stream else torch.cuda.Stream()
    for iteration in (1, 2):
        with torch.cuda.stream(producer):
            torch.cuda._sleep(100_000_000)
            weights.add_(1)  # [16]
            moment.add_(2)  # [16]
            state["optim"][0]["step"] = iteration
            stage(f"iter_{iteration:09}", state)
        saved_state, checkpoint_file = checkpointer.mp_queue_send.get_nowait()
        assert checkpoint_file == f"iter_{iteration:09}"
        mapped = MappedSnapshot(saved_state) if isinstance(saved_state, SSDSnapshot) else None
        if mapped is not None:
            saved_state = mapped.state
        expected_weights = torch.full((16,), float(iteration))  # [16]
        expected_moment = torch.full((16,), float(2 * iteration))  # [16]
        torch.testing.assert_close(saved_state["model"][0]["weights"], expected_weights, rtol=0, atol=0)
        torch.testing.assert_close(saved_state["optim"][0]["exp_avg"], expected_moment, rtol=0, atol=0)
        assert saved_state["optim"][0]["step"] == iteration
        if mapped is not None:
            mapped.close()
        checkpointer._report_save_result(SaveDone(iteration, 0.0, True))
    if checkpointer.ssd_stager is not None:
        checkpointer.ssd_stager.close()


@pytest.mark.L0
@pytest.mark.parametrize(
    ("use_ssd", "failure"),
    [(False, None), (False, "write"), (True, None), (True, "write"), (True, "close")],
)
def test_background_cleanup_collects_once_after_releasing_mapped_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_ssd: bool, failure: str | None
) -> None:
    # Isolate the real background loop's cleanup; distributed writes are covered by
    # the spawned DTensor round-trip tests. Keep real mmap tensors and real GC here.
    handler = SimpleNamespace(mapped_snapshot=None, ssd_snapshot=None)
    mapped_objects: list[MappedSnapshot] = []
    saved_tensors: list[weakref.ReferenceType[torch.Tensor]] = []
    collections: list[int] = []
    collect = gc.collect
    close = MappedSnapshot.close

    def write(
        state: dict[str, Any], checkpoint_path: str, *, update_latest: bool, pickled_keys: tuple[str, ...]
    ) -> None:
        # The legacy tuple job keeps its contract through `_resolve_save_job`: the pointer moves and the dataloader
        # component is the pickled one.
        assert checkpoint_path == "iter_000000001"
        assert update_latest is True and pickled_keys == ("dataloader",)
        if handler.mapped_snapshot is not None:
            mapped_objects.append(handler.mapped_snapshot)
        tensor = state["model"][0]["weight"]  # [8]
        saved_tensors.append(weakref.ref(tensor))
        # Emulate torch.save's unreachable pickler cycles retaining a mapped tensor.
        cycle: list[Any] = [tensor]
        cycle.append(cycle)
        if failure == "write":
            raise OSError("injected checkpoint write failure")

    def collect_released_state(generation: int = 2) -> int:
        if handler.mapped_snapshot is not None:
            assert not handler.mapped_snapshot.state
        collections.append(generation)
        return collect(generation)

    def fail_close(mapped: MappedSnapshot) -> None:
        close(mapped)
        raise OSError("injected snapshot close failure")

    handler.save_state_dict_worker = write
    receiver: Any = queue.Queue()
    sender: Any = queue.Queue()
    config: Any = SimpleNamespace()
    state = {
        "model": ({"weight": torch.arange(8)}, "unused/model"),  # [8]
        "trainer": ({"iteration": 1}, "unused/trainer"),
    }
    stager = SSDStager(tmp_path / "staging", 0, 4096) if use_ssd else None
    try:
        receiver.put((stager.stage(state) if stager is not None else state, "iter_000000001"))
        receiver.put(dcp_module.Terminate())
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")
        monkeypatch.setattr(torch.cuda, "set_device", lambda *_: None)
        monkeypatch.setattr(dcp_module, "build_background_store", lambda *_: None)
        monkeypatch.setattr(dist, "init_process_group", lambda **_: None)
        monkeypatch.setattr(dist, "destroy_process_group", lambda: None)
        monkeypatch.setattr(dcp_module, "DistributedCheckpointer", lambda **_: handler)
        monkeypatch.setattr(gc, "collect", collect_released_state)
        if failure == "close":
            monkeypatch.setattr(MappedSnapshot, "close", fail_close)
        dcp_module.save_checkpoint_in_background(receiver, sender, config, config, None, 0)
        result = sender.get_nowait()
        assert result.iteration == 1 and result.succeeded == (failure is None)
        assert sender.empty()
        assert collections == [2]
        assert handler.mapped_snapshot is None and handler.ssd_snapshot is None
        if use_ssd:
            assert len(mapped_objects) == 1
            assert mapped_objects[0]._mapping is None and mapped_objects[0]._file.closed
            assert saved_tensors[0]() is None
    finally:
        if stager is not None:
            stager.close()

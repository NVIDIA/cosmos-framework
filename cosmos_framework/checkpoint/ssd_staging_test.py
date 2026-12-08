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

"""SSD snapshots must preserve values, cross processes and remain standard DCP checkpoints."""

import errno
import io
import multiprocessing
import pickle
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard

from cosmos_framework.checkpoint.ssd_staging import (
    MappedSnapshot,
    SSDSnapshot,
    SSDStager,
    SSDStreamingWriter,
)


def _save_received_snapshot(snapshot: SSDSnapshot, destination: str) -> None:
    mapped = MappedSnapshot(snapshot)
    try:
        writer = SSDStreamingWriter(dcp.FileSystemWriter(destination), mapped, snapshot.directory, 4096)
        dcp.save(mapped.state, storage_writer=writer)
    finally:
        mapped.close()


@pytest.mark.L0
@pytest.mark.parametrize("start_method", ["spawn", "forkserver"])
def test_snapshot_is_immutable_across_processes(tmp_path: Path, start_method: str) -> None:
    stager = SSDStager(tmp_path / "staging", 0, 4096)
    values = torch.arange(10000).reshape(100, 100).T  # [100,100], non-contiguous
    state: dict[str, Any] = {
        "weight": values,
        "strided": torch.arange(30)[::2],  # [15]
        "step": torch.tensor(7),  # []
        "moment": torch.arange(10000, dtype=torch.bfloat16),  # [10000]
        "empty": torch.empty(0, 3),  # [0,3]
        "scheduler": {"lr": 0.125, "history": [1, 2]},
    }
    expected = pickle.loads(pickle.dumps(state))
    snapshot = stager.stage(state)
    # Queue payload grows with tensor count, not tensor bytes.
    assert len(pickle.dumps(snapshot)) < 4096
    values.fill_(-1)  # [100,100]
    state["scheduler"]["history"].append(3)
    context = multiprocessing.get_context(start_method)
    process = context.Process(target=_save_received_snapshot, args=(snapshot, str(tmp_path / "checkpoint")))
    try:
        process.start()
        process.join(timeout=90)
        assert process.exitcode == 0
        restored = {
            key: torch.empty_like(value) if isinstance(value, torch.Tensor) else {} for key, value in expected.items()
        }  # leaves: [*shape]
        restored["scheduler"] = {"lr": 0.0, "history": []}
        dcp.load(restored, checkpoint_id=tmp_path / "checkpoint")
        torch.testing.assert_close(restored, expected, rtol=0, atol=0)
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        snapshot.cleanup()
        stager.close()
    assert not snapshot.directory.exists()


def _distributed_background_save(rank: int, root: str, payload: bytes) -> None:
    path = Path(root)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{path / 'background-rendezvous'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        # Like the production queue, decode DTensor metadata after initializing the writer PG.
        snapshot = pickle.loads(payload)
        mesh = snapshot.state["experts"].spec.mesh
        assert all(value.spec.mesh is mesh for value in snapshot.state.values())
        _save_received_snapshot(snapshot, str(path / "checkpoint"))
    finally:
        dist.destroy_process_group()


def _distributed_roundtrip(rank: int, root: str) -> None:
    path = Path(root)
    dist.init_process_group(
        "gloo", init_method=f"file://{path / 'rendezvous'}", rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    stager = SSDStager(path / "staging", rank, 4096)
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("shard",))
        local = torch.arange(rank * 12000, (rank + 1) * 12000, dtype=torch.float32).reshape(
            30, 20, 20
        )  # [30,20,20], stacked expert matrices
        state = {
            "experts": DTensor.from_local(local, mesh, [Shard(0)], run_check=False),  # [60,20,20]
            "ema": DTensor.from_local(local + 1, mesh, [Shard(0)], run_check=False),  # [60,20,20]
            "moment": DTensor.from_local(local * 2, mesh, [Shard(0)], run_check=False),  # [60,20,20]
            "step": DTensor.from_local(torch.tensor(9.0), mesh, [Replicate()], run_check=False),  # []
        }
        snapshot = stager.stage(state)
        saved_mesh = snapshot.state["experts"].spec.mesh
        assert saved_mesh is not mesh
        for key, value in state.items():
            assert snapshot.state[key].spec is not value._spec
            assert snapshot.state[key].spec.mesh is saved_mesh
            assert snapshot.state[key].spec.placements == value.placements
        # Sharing is confined to one snapshot, never a cache of live metadata or older saves.
        next_snapshot = stager.stage(state)
        assert next_snapshot.state["experts"].spec.mesh is not saved_mesh
        next_snapshot.cleanup()
        context = multiprocessing.get_context("spawn")
        writer = context.Process(target=_distributed_background_save, args=(rank, root, pickle.dumps(snapshot)))
        try:
            writer.start()
            for value in state.values():
                value.to_local().zero_()  # [*local_shape]; writer must see the pre-mutation snapshot
            writer.join(timeout=90)
            assert writer.exitcode == 0
        finally:
            if writer.is_alive():
                writer.kill()
                writer.join()
        dcp.load(state, checkpoint_id=path / "checkpoint")
        expected = torch.arange(rank * 12000, (rank + 1) * 12000, dtype=torch.float32).reshape(30, 20, 20)  # [30,20,20]
        torch.testing.assert_close(state["experts"].to_local(), expected, rtol=0, atol=0)
        torch.testing.assert_close(state["ema"].to_local(), expected + 1, rtol=0, atol=0)  # [30,20,20]
        torch.testing.assert_close(state["moment"].to_local(), expected * 2, rtol=0, atol=0)  # [30,20,20]
        assert state["step"].to_local().item() == 9
    finally:
        stager.close()
        dist.destroy_process_group()


@pytest.mark.L0
def test_dtensor_shards_and_replicated_state_roundtrip(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=_distributed_roundtrip, args=(rank, str(tmp_path))) for rank in range(2)]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=90)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join()


@pytest.mark.L0
def test_bounded_upload_and_failed_upload_never_publish_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stager = SSDStager(tmp_path / "staging", 0, 4096)
    snapshot = stager.stage({"weight": torch.arange(10000)})  # [10000]
    mapped = MappedSnapshot(snapshot)
    backend = dcp.FileSystemWriter(tmp_path / "checkpoint")
    original_stream = backend.fs.create_stream
    native_save = torch.save
    writes: list[int] = []

    def assert_native_save(value: Any, destination: Any, *args: Any, **kwargs: Any) -> None:
        assert isinstance(destination, str), "Python-stream serialization creates a full tensor bytes copy"
        native_save(value, destination, *args, **kwargs)

    class FailingStream(io.BytesIO):
        def write(self, data: Any) -> int:
            writes.append(len(data))
            assert len(data) <= 4096
            if len(writes) == 3:
                raise OSError("injected upload failure")
            return super().write(data)

    @contextmanager
    def create_stream(path: Any, mode: str) -> Iterator[io.IOBase]:
        if str(path).endswith(".distcp") and mode == "wb":
            with FailingStream() as stream:
                yield stream
        else:
            with original_stream(path, mode) as stream:
                yield stream

    monkeypatch.setattr(torch, "save", assert_native_save)
    monkeypatch.setattr(backend.fs, "create_stream", create_stream)
    try:
        with pytest.raises(dcp.CheckpointException, match="injected upload failure"):
            dcp.save(mapped.state, storage_writer=SSDStreamingWriter(backend, mapped, snapshot.directory, 4096))
        assert len(writes) == 3
        assert not (tmp_path / "checkpoint" / ".metadata").exists()
        assert not (snapshot.directory / "record.pt").exists()
    finally:
        mapped.close()
        stager.close()


@pytest.mark.L0
def test_failed_staging_removes_partial_snapshot_and_live_owner_is_protected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stager = SSDStager(tmp_path, 0, 4096)
    try:
        with pytest.raises(RuntimeError, match="already in use"):
            SSDStager(tmp_path, 0, 4096)

        def fail_flush(fd: int) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr("os.fsync", fail_flush)
        with pytest.raises(OSError, match="No space left"):
            stager.stage({"weight": torch.arange(10000)})  # [10000]
        assert list(stager.directory.iterdir()) == []
    finally:
        stager.close()
        stager.close()


@pytest.mark.L0
def test_reject_ram_backed_staging() -> None:
    with tempfile.TemporaryDirectory(dir="/dev/shm") as directory:
        with pytest.raises(ValueError, match="disk-backed"):
            SSDStager(directory, 0, 4096)


@pytest.mark.L0
def test_ssd_writer_matches_standard_dcp_bitwise(tmp_path: Path) -> None:
    # Identical input for both writers. Include non-contiguous tensors and IEEE
    # patterns that numerical equality alone cannot distinguish (signed zero/NaNs).
    state = {
        "fp32": torch.arange(6000, dtype=torch.float32).reshape(100, 60).T,  # [60,100]
        "bf16": torch.arange(6000, dtype=torch.bfloat16),  # [6000]
        "fp16": torch.arange(6000, dtype=torch.float16),  # [6000]
        "bits": torch.tensor([0, -2147483648, 2143289345, 2143289346], dtype=torch.int32).view(torch.float32),  # [4]
        "scalar": torch.tensor(17),  # []
        "empty": torch.empty(0, 3),  # [0,3]
        "metadata": {"step": 17, "lr": 0.0001, "betas": (0.9, 0.95)},
    }
    dcp.save(state, checkpoint_id=tmp_path / "reference")
    stager = SSDStager(tmp_path / "staging", 0, 4096)
    snapshot = stager.stage(state)
    mapped = MappedSnapshot(snapshot)
    try:
        dcp.save(
            mapped.state,
            storage_writer=SSDStreamingWriter(dcp.FileSystemWriter(tmp_path / "ssd"), mapped, snapshot.directory, 4096),
        )
    finally:
        mapped.close()
        stager.close()
    readers = [dcp.FileSystemReader(tmp_path / mode) for mode in ("reference", "ssd")]
    schemas = [reader.read_metadata() for reader in readers]
    assert schemas[0].state_dict_metadata == schemas[1].state_dict_metadata
    assert schemas[0].planner_data == schemas[1].planner_data
    for reader in readers:
        restored = {
            key: torch.zeros_like(value)
            if isinstance(value, torch.Tensor)
            else {"step": -1, "lr": -1.0, "betas": (-1.0, -1.0)}
            for key, value in state.items()
        }  # leaves: [*shape]
        dcp.load(restored, storage_reader=reader)
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                actual = restored[key]
                assert actual.dtype == value.dtype and actual.shape == value.shape
                actual_bytes = actual.contiguous().reshape(-1).view(torch.uint8)  # [nbytes]
                expected_bytes = value.contiguous().reshape(-1).view(torch.uint8)  # [nbytes]
                assert torch.equal(actual_bytes, expected_bytes), key
            else:
                assert restored[key] == value

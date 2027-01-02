# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Context-parallel data-window tests of the trainer.

RF-056 batch 6 Q-109: the CP data-window units of ``projects/cosmos3/cosmos3/models/mot/context_parallel_test.py`` at
main ``T``, beside their subject ``cosmos_framework.trainer.trainer`` (``ContextParallelDataWindow``, ``StepBatch``,
``Trainer._fetch_data_batch`` and ``Trainer._next_step_batch``), with the declared test adaptation (MR-O Q-50) recorded
in ``task_records/RF-056-UMB-UA1.md``.
"""

import dataclasses
import gc
import weakref
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from cosmos_framework.runtime import device
from cosmos_framework.trainer.executor import Executor
from cosmos_framework.trainer.pipelines.mot.config import MoTExecutorConfig
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
from cosmos_framework.trainer.trainer import (
    ContextParallelDataWindow,
    StepBatch,
    Trainer,
    move_host_batch_out_of_shared_memory,
)


class _CountingIterator:
    def __init__(self, values: list[dict[str, Any]]) -> None:
        self._iterator = iter(values)
        self.fetch_count = 0

    def __iter__(self) -> "_CountingIterator":
        return self

    def __next__(self) -> dict[str, Any]:
        self.fetch_count += 1
        return next(self._iterator)


def _make_window_trainer(cp_size: int = 2) -> tuple[Trainer, Any]:
    trainer = object.__new__(Trainer)
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(skip_model_update=False))
    trainer._cp_data_window = ContextParallelDataWindow()
    cp_mesh = SimpleNamespace(size=lambda: cp_size, get_group=lambda: object())
    parallel_dims = SimpleNamespace(cp_enabled=True, cp_mesh=cp_mesh)
    # Mirror the model's window slot so the trainer's desync guard sees them in sync.
    model = SimpleNamespace(parallel_dims=parallel_dims, _cp_window_slot=0)
    # RF-056 Q-50 adaptation (UA1's TR-STEP-4 split): the trainer reads the window slot from its executor and the
    # parallel dims and config from the executor's pipeline; the legacy model object stands in for both.
    model.pipeline = model
    # The release-mode hooks of the base Executor: release off, no host-batch copy, nothing family-specific to restore.
    model.cp_host_batch_needs_private_copy = lambda host_batch: False
    model.restore_released_callback_inputs = lambda callback_batch, host_batch, prepared_batch: None
    model.releases_cp_raw_batch_after_preprocessing = False
    trainer.executor = model
    return trainer, model


@pytest.mark.L0
@pytest.mark.CPU
def test_context_parallel_window_fetches_once_per_cp_size(monkeypatch: pytest.MonkeyPatch) -> None:
    trainer, model = _make_window_trainer(cp_size=2)
    dataloader_iter = _CountingIterator([{"batch_id": 10}, {"batch_id": 20}])
    monkeypatch.setattr(dist, "get_backend", lambda group: dist.Backend.GLOO)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op, group: None)

    observed: list[int] = []
    for _ in range(4):
        data_batch, stop = trainer._fetch_data_batch(dataloader_iter)
        assert not stop
        observed.append(data_batch["batch_id"])
        # Emulate the model's per-step slot advance so the trainer's desync guard
        # stays satisfied across the window.
        model._cp_window_slot = (model._cp_window_slot + 1) % 2

    assert observed == [10, 10, 20, 20]
    assert dataloader_iter.fetch_count == 2


@pytest.mark.L0
@pytest.mark.CPU
def test_context_parallel_fetch_is_release_unaware(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_fetch_data_batch always returns the window batch, even in release mode.

    Release-specific routing (prepared batch selection, host retention) is
    handled by _next_step_batch; _fetch_data_batch is a pure fetch + window
    advance with no release awareness.
    """
    trainer, model = _make_window_trainer(cp_size=2)
    model.releases_cp_raw_batch_after_preprocessing = True
    raw_video = torch.zeros(1, 3, 2, 4, 4, dtype=torch.uint8)  # [B,C,T,H,W]
    host_batch = {"video": raw_video, "dataset_name": "host"}
    dataloader_iter = _CountingIterator([host_batch])
    monkeypatch.setattr(dist, "get_backend", lambda group: dist.Backend.GLOO)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op, group: None)

    first_batch, stop = trainer._fetch_data_batch(dataloader_iter)

    assert not stop
    assert first_batch is host_batch
    assert trainer._cp_data_window.batch is host_batch

    model._cp_window_slot = 1

    # Slot 1: _fetch_data_batch returns the window batch (not the prepared batch).
    second_batch, stop = trainer._fetch_data_batch(dataloader_iter)

    assert not stop
    assert second_batch is host_batch
    assert dataloader_iter.fetch_count == 1
    assert not trainer._cp_data_window.active


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("media_key", ["video", "images"])
def test_next_step_batch_routes_release_mode_batches(monkeypatch: pytest.MonkeyPatch, media_key: str) -> None:
    """StepBatch encapsulates host retention, CUDA transfer, and callback merging."""
    trainer, model = _make_window_trainer(cp_size=2)
    model.releases_cp_raw_batch_after_preprocessing = True
    raw_vision = torch.zeros(1, 3, 2, 4, 4, dtype=torch.uint8)  # [B,C,T,H,W]
    host_batch = {media_key: raw_vision, "dataset_name": "host"}
    dataloader_iter = _CountingIterator([host_batch])
    monkeypatch.setattr(dist, "get_backend", lambda group: dist.Backend.GLOO)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op, group: None)
    # Stub CUDA transfer to identity (CPU-only test).
    monkeypatch.setattr(device, "to", lambda data, **kw: data)

    # Slot 0: owner slot — StepBatch.training is the (mock-transferred) batch,
    # pre-step callback returns it directly, host_raw is captured.
    step0, stop = trainer._next_step_batch(dataloader_iter)
    assert not stop
    assert isinstance(step0, StepBatch)
    assert step0._is_fetch_slot
    assert step0._host_raw is host_batch
    assert step0.callback_pre_step is step0.training

    # Simulate the model trimming raw tensors and storing the prepared batch.
    prepared = {"packed_tokens": torch.ones(1, 4), "dataset_name": "prepared"}
    trainer._cp_data_window.store_prepared_batch(prepared)
    model._cp_window_slot = 1

    # Slot 1: non-owner — StepBatch returns the prepared batch, callbacks merge host.
    step1, stop = trainer._next_step_batch(dataloader_iter)
    assert not stop
    assert isinstance(step1, StepBatch)
    assert not step1._is_fetch_slot
    assert step1.training is prepared
    cb = step1.callback_post_step
    assert cb[media_key] is raw_vision
    assert cb["packed_tokens"] is prepared["packed_tokens"]
    assert cb["dataset_name"] == "prepared"
    assert dataloader_iter.fetch_count == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_next_step_batch_routes_executor_restore_to_callback_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Later slots build callback batches from host + prepared and let the executor restore what it released."""
    trainer, model = _make_window_trainer(cp_size=2)
    model.releases_cp_raw_batch_after_preprocessing = True
    host_batch = {"video": torch.zeros(1, 3, 2, 4, 4, dtype=torch.uint8), "sensor": [[1, 2], [3]], "name": "host"}
    calls: list[tuple[Any, Any]] = []

    def _restore(callback_batch: dict[str, Any], host: dict[str, Any], prepared: dict[str, Any]) -> None:
        calls.append((host, prepared))
        callback_batch["sensor"] = [item for group in host["sensor"] for item in group]

    model.restore_released_callback_inputs = _restore
    dataloader_iter = _CountingIterator([host_batch])
    monkeypatch.setattr(dist, "get_backend", lambda group: dist.Backend.GLOO)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op, group: None)
    monkeypatch.setattr(device, "to", lambda data, **kw: data)

    trainer._next_step_batch(dataloader_iter)
    prepared = {"num_sensor_items_per_sample": [2, 1], "name": "prepared"}
    trainer._cp_data_window.store_prepared_batch(prepared)
    model._cp_window_slot = 1

    step1, _ = trainer._next_step_batch(dataloader_iter)
    cb = step1.callback_post_step
    assert calls == [(host_batch, prepared)]
    assert cb["sensor"] == [1, 2, 3]
    assert cb["video"] is host_batch["video"] and cb["name"] == "prepared"
    # Without a restore hook the generic restore leaves family keys in the host's form.
    plain = ContextParallelDataWindow.build_callback_batch(host_batch, prepared)
    assert plain["sensor"] is host_batch["sensor"]


@pytest.mark.L0
@pytest.mark.CPU
def test_next_step_batch_non_cp_returns_step_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without CP, _next_step_batch wraps a simple fetch + CUDA transfer."""
    trainer = object.__new__(Trainer)
    trainer._cp_data_window = ContextParallelDataWindow()
    model = SimpleNamespace(parallel_dims=None)
    # RF-056 Q-50 adaptation (UA1's TR-STEP-4 split): the executor and its pipeline stand in for the model argument.
    model.pipeline = model
    trainer.executor = model
    batch = {"x": torch.tensor([1.0])}
    monkeypatch.setattr(device, "to", lambda data, **kw: data)

    step, stop = trainer._next_step_batch(iter([batch]))
    assert not stop
    assert isinstance(step, StepBatch)
    assert step._is_fetch_slot
    assert step._host_raw is None
    assert step.training is batch
    assert step.callback_pre_step is step.training
    assert step.callback_post_step is step.training


@pytest.mark.L0
@pytest.mark.CPU
def test_next_step_batch_finalize_stores_prepared_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """StepBatch.finalize() stores the prepared batch at slot 0 in release mode."""
    trainer, model = _make_window_trainer(cp_size=2)
    model.releases_cp_raw_batch_after_preprocessing = True
    host_batch = {"video": torch.zeros(1), "dataset_name": "host"}
    dataloader_iter = _CountingIterator([host_batch])
    monkeypatch.setattr(dist, "get_backend", lambda group: dist.Backend.GLOO)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op, group: None)
    monkeypatch.setattr(device, "to", lambda data, **kw: data)

    step, _ = trainer._next_step_batch(dataloader_iter)
    assert trainer._cp_data_window.prepared_batch is None
    step.finalize()
    assert trainer._cp_data_window.prepared_batch is step.training


@pytest.mark.L0
@pytest.mark.CPU
def test_context_parallel_window_synchronizes_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    trainer, model = _make_window_trainer(cp_size=2)
    dataloader_iter = _CountingIterator([])
    monkeypatch.setattr(dist, "get_backend", lambda group: dist.Backend.GLOO)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op, group: None)

    data_batch, stop = trainer._fetch_data_batch(dataloader_iter)

    assert data_batch is None
    assert stop
    assert trainer._cp_data_window.batch is None
    assert trainer._cp_data_window.offset == 0


@pytest.mark.L0
@pytest.mark.CPU
def test_context_parallel_window_stops_on_remote_exhaustion(monkeypatch: pytest.MonkeyPatch) -> None:
    # Local iterator still has data, but a remote CP rank is exhausted: the all_reduce
    # (MAX) forces the stop tensor to 1 on every rank. This exercises the symmetric
    # branch where local_stop is False but the window must still stop.
    trainer, model = _make_window_trainer(cp_size=2)
    dataloader_iter = _CountingIterator([{"batch_id": 10}, {"batch_id": 20}])
    monkeypatch.setattr(dist, "get_backend", lambda group: dist.Backend.GLOO)

    def _remote_stop(tensor: torch.Tensor, op: Any, group: Any) -> None:
        tensor.fill_(1)

    monkeypatch.setattr(dist, "all_reduce", _remote_stop)

    data_batch, stop = trainer._fetch_data_batch(dataloader_iter)

    assert data_batch is None
    assert stop
    assert trainer._cp_data_window.batch is None
    assert trainer._cp_data_window.offset == 0


@pytest.mark.L0
@pytest.mark.CPU
def test_context_parallel_window_detects_slot_desync(monkeypatch: pytest.MonkeyPatch) -> None:
    # If the model's window slot falls behind the trainer's offset (e.g. a training step
    # aborted mid-window), the next fetch must fail loudly rather than silently reusing
    # the wrong cached batch.
    trainer, model = _make_window_trainer(cp_size=2)
    dataloader_iter = _CountingIterator([{"batch_id": 10}, {"batch_id": 20}])
    monkeypatch.setattr(dist, "get_backend", lambda group: dist.Backend.GLOO)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op, group: None)

    trainer._fetch_data_batch(dataloader_iter)
    # Trainer advanced its offset to 1, but the model slot never advanced past 0.
    with pytest.raises(RuntimeError, match="CP data-window desync"):
        trainer._fetch_data_batch(dataloader_iter)


@pytest.mark.L0
@pytest.mark.CPU
def test_move_host_batch_out_of_shared_memory_keeps_values_and_structure() -> None:
    """Shared CPU tensors become private copies with the same values; containers stay the same objects."""
    video = torch.arange(2 * 3 * 4, dtype=torch.uint8).reshape(2, 3, 4).share_memory_()  # [C,T,W]
    radar_storage = torch.randn(3, 2, 4).to(torch.bfloat16).share_memory_()  # [N,T,W]
    radar = [radar_storage[0], radar_storage[1]]  # views of one shared storage, as a collated batch hands them over
    private = torch.ones(2)
    pair = (radar_storage[2], "meta")
    batch = {"video": video, "radar": [radar, []], "pair": pair, "private": private, "name": "x"}
    radar_list = batch["radar"]
    expected = {"video": video.clone(), "radar": [r.clone() for r in radar], "pair": radar_storage[2].clone()}

    out, moved = move_host_batch_out_of_shared_memory(batch)

    assert out is batch
    assert batch["radar"] is radar_list
    assert moved == video.nbytes + 3 * radar[0].nbytes
    assert not batch["video"].is_shared() and torch.equal(batch["video"], expected["video"])
    assert all(not r.is_shared() for r in batch["radar"][0])
    assert all(torch.equal(a, b) for a, b in zip(batch["radar"][0], expected["radar"], strict=True))
    assert isinstance(batch["pair"], tuple) and batch["pair"][1] == "meta"
    assert not batch["pair"][0].is_shared() and torch.equal(batch["pair"][0], expected["pair"])
    assert batch["private"] is private
    assert batch["name"] == "x"


@pytest.mark.L0
@pytest.mark.CPU
def test_move_host_batch_out_of_shared_memory_top_level_tuple_leaves_no_shared_tensors() -> None:
    """A top-level tuple batch is rebuilt, so the returned batch (not the input) holds the private copies."""
    video = torch.arange(8, dtype=torch.uint8).share_memory_()  # [W]
    radar = torch.randn(2, 3).share_memory_()  # [T,W]
    batch = (video, {"radar": [radar]}, "meta")
    expected = (video.clone(), radar.clone())

    out, moved = move_host_batch_out_of_shared_memory(batch)

    assert isinstance(out, tuple) and out[2] == "meta"
    assert moved == video.nbytes + radar.nbytes
    assert not out[0].is_shared() and torch.equal(out[0], expected[0])
    assert not out[1]["radar"][0].is_shared() and torch.equal(out[1]["radar"][0], expected[1])


@pytest.mark.L0
@pytest.mark.CPU
def test_next_step_batch_release_mode_moves_host_batch_out_of_shared_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The release window keeps a private host copy, made only after the device copy of the original has finished."""
    trainer, model = _make_window_trainer(cp_size=2)
    model.releases_cp_raw_batch_after_preprocessing = True
    video = torch.arange(16, dtype=torch.uint8).reshape(1, 1, 1, 4, 4).share_memory_()  # [B,C,T,H,W]
    host_batch = {"video": video, "radar": [[torch.ones(2, 2).share_memory_()]], "dataset_name": "host"}
    asked: list[Any] = []
    model.cp_host_batch_needs_private_copy = lambda batch: asked.append(batch) or True
    seen: list[str] = []

    def _to(data: Any, **kw: Any) -> Any:
        seen.append(f"copy shared={data['video'].is_shared()}")  # the CUDA copy reads the original shared batch
        return {k: v for k, v in data.items()}

    def _synchronize() -> None:
        seen.append(f"sync shared={host_batch['video'].is_shared()}")  # the copy finishes before the source goes

    monkeypatch.setattr(dist, "get_backend", lambda group: dist.Backend.GLOO)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op, group: None)
    monkeypatch.setattr(device, "to", _to)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(synchronize=_synchronize))

    step0, _ = trainer._next_step_batch(_CountingIterator([host_batch]))

    assert seen == ["copy shared=True", "sync shared=True"]
    assert asked == [host_batch]
    assert step0._host_raw is host_batch
    assert trainer._cp_data_window.batch is host_batch
    assert not host_batch["video"].is_shared() and torch.equal(host_batch["video"], video)
    assert not host_batch["radar"][0][0].is_shared()
    assert step0.training["video"] is video


@pytest.mark.L0
@pytest.mark.CPU
def test_next_step_batch_release_mode_keeps_shared_host_batch_unless_executor_asks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A release-mode batch the executor does not flag (camera-only) gets no stream synchronize and no host clone."""
    trainer, model = _make_window_trainer(cp_size=2)
    model.releases_cp_raw_batch_after_preprocessing = True
    video = torch.arange(16, dtype=torch.uint8).reshape(1, 1, 1, 4, 4).share_memory_()  # [B,C,T,H,W]
    host_batch = {"video": video, "dataset_name": "host"}
    synchronized: list[bool] = []

    monkeypatch.setattr(dist, "get_backend", lambda group: dist.Backend.GLOO)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op, group: None)
    monkeypatch.setattr(device, "to", lambda data, **kw: dict(data))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(synchronize=lambda: synchronized.append(True))
    )

    step0, _ = trainer._next_step_batch(_CountingIterator([host_batch]))

    assert synchronized == []
    assert step0._host_raw is host_batch and trainer._cp_data_window.batch is host_batch
    assert host_batch["video"] is video and video.is_shared()


@dataclasses.dataclass
class _PipelineConfigWithoutReleaseField:
    other: int = 0


class _ExecutorWithoutRelease(Executor):
    """A family executor (reasoner, DiT, tokenizer) whose pipeline config does not declare the release field."""

    def training_step(self, data_batch: dict[str, Any], iteration: int) -> tuple[dict[str, Any], torch.Tensor]:
        raise NotImplementedError


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("family", ["without_release_field", "mot"])
def test_next_step_batch_frees_the_cp_window_batch_without_garbage_collection(
    monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    """Routing a CP window must not keep the step's batch alive until the next cyclic garbage collection.

    The trainer used to probe ``pipeline.config.release_cp_raw_batch_after_preprocessing`` every step. On a structured
    ``DictConfig`` without the key, OmegaConf raises and catches an error whose traceback pins the calling frames, the
    batch included, until ``gc.collect()``: ~3.6 GiB per step with ``manual_gc``. Release mode is now the executor's
    answer, and neither the base executor nor the MoT executor (on its real structured config) probes a missing key.
    """
    trainer, _ = _make_window_trainer(cp_size=2)
    cp_mesh = SimpleNamespace(size=lambda: 2, get_group=lambda: object())
    pipeline = SimpleNamespace(
        parallel_dims=SimpleNamespace(cp_enabled=True, cp_mesh=cp_mesh),
        config=OmegaConf.structured(_PipelineConfigWithoutReleaseField),  # structured, without the key
    )
    executor: Executor
    if family == "mot":
        # The real MoT release hooks; its constructor (tokenizers, samplers) is not needed for routing.
        executor = object.__new__(MoTPipelineExecutor)
        executor.pipeline = pipeline
        executor.config = OmegaConf.structured(MoTExecutorConfig(), flags={"allow_objects": True})
    else:
        executor = _ExecutorWithoutRelease(pipeline, config=OmegaConf.structured(_PipelineConfigWithoutReleaseField))
    executor._cp_window_slot = 0  # type: ignore[attr-defined]
    trainer.executor = executor
    monkeypatch.setattr(dist, "get_backend", lambda group: dist.Backend.GLOO)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op, group: None)
    monkeypatch.setattr(device, "to", lambda data, **kw: data)

    gc.collect()
    gc.disable()
    try:
        video = torch.zeros(1, 3, 2, 4, 4, dtype=torch.uint8)  # [B,C,T,H,W]
        released = weakref.ref(video)
        dataloader_iter = _CountingIterator([{"video": video}])
        del video
        for slot in range(2):
            executor._cp_window_slot = slot
            step_batch, stop = trainer._next_step_batch(dataloader_iter)
            assert not stop and step_batch is not None
            assert step_batch._host_raw is None  # no release mode for this family
            del step_batch
        assert not trainer._cp_data_window.active
        del dataloader_iter
        # Freed by reference counting, without waiting for a cyclic collection.
        assert released() is None
    finally:
        gc.enable()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("pipeline_release", "executor_release"), [(False, True), (True, False)])
def test_next_step_batch_follows_the_executors_release_flag(
    monkeypatch: pytest.MonkeyPatch, pipeline_release: bool, executor_release: bool
) -> None:
    """``executor.config.release_cp_raw_batch_after_preprocessing`` may be overridden alone (see mot/config_test.py).

    The executor drops the raw inputs when its own flag is set, so the trainer must keep the host batch exactly then,
    whatever ``model.config`` says.
    """
    trainer, _ = _make_window_trainer(cp_size=2)
    cp_mesh = SimpleNamespace(size=lambda: 2, get_group=lambda: object())
    pipeline = SimpleNamespace(
        parallel_dims=SimpleNamespace(cp_enabled=True, cp_mesh=cp_mesh),
        config=SimpleNamespace(release_cp_raw_batch_after_preprocessing=pipeline_release),
    )
    # The real MoT executor's release hooks; its constructor (tokenizers, samplers) is not needed for routing.
    executor = object.__new__(MoTPipelineExecutor)
    executor.pipeline = pipeline
    executor.config = OmegaConf.structured(
        MoTExecutorConfig(release_cp_raw_batch_after_preprocessing=executor_release), flags={"allow_objects": True}
    )
    executor._cp_window_slot = 0
    trainer.executor = executor
    monkeypatch.setattr(dist, "get_backend", lambda group: dist.Backend.GLOO)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op, group: None)
    monkeypatch.setattr(device, "to", lambda data, **kw: data)
    host_batch = {"video": torch.zeros(1, 3, 2, 4, 4, dtype=torch.uint8)}  # [B,C,T,H,W]

    step0, stop = trainer._next_step_batch(_CountingIterator([host_batch]))

    assert not stop and step0 is not None
    assert executor.releases_cp_raw_batch_after_preprocessing is executor_release
    assert (step0._host_raw is host_batch) is executor_release

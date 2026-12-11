# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Callback boundaries that must work before a concrete training executor lands."""

import json
import random
import time
from datetime import timedelta
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cosmos_framework.callbacks import iter_speed, sequence_packing_padding
from cosmos_framework.callbacks.base import Callback, CallBackGroup
from cosmos_framework.callbacks.every_n import EveryN

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_dispatch_preserves_order_and_injects_the_single_trainer_owner() -> None:
    events: list[tuple[str, object, int]] = []

    class Observer(Callback):
        def __init__(self, name: str) -> None:
            self.name = name

        def on_train_start(self, model: object, iteration: int = 0) -> None:
            events.append((self.name, model, iteration))

    config = SimpleNamespace(
        trainer=SimpleNamespace(callbacks={name: {"_target_": Observer, "name": name} for name in ("second", "first")})
    )
    trainer = SimpleNamespace()
    pipeline = torch.nn.Linear(1, 1)
    callbacks = CallBackGroup(config, trainer)
    callbacks.on_train_start(pipeline, 9)
    assert events == [("second", pipeline, 9), ("first", pipeline, 9)]
    assert all(cb.trainer is trainer and cb.config is config for cb in callbacks._callbacks)


@pytest.mark.parametrize("every_n,run_at_start,expected", [(2, False, [2, 4]), (2, True, [1, 2, 4]), (0, True, [])])
def test_periodic_callback_keeps_dispatch_and_barrier_order(
    monkeypatch: pytest.MonkeyPatch, every_n: int, run_at_start: bool, expected: list[int]
) -> None:
    events: list[int | str] = []

    class Observer(EveryN):
        def every_n_impl(self, *args: Any) -> None:
            events.append(args[-1])

    monkeypatch.setattr(
        "cosmos_framework.callbacks.every_n.distributed.barrier", lambda: events.append("barrier")
    )
    observer = Observer(every_n=every_n, run_at_start=run_at_start)
    observer.trainer = SimpleNamespace()
    for iteration in range(1, 6):
        observer.on_training_step_end(None, {}, {}, torch.tensor(0.0), iteration)
    assert events == [event for iteration in expected for event in (iteration, "barrier")]


def test_iteration_timer_uses_executor_for_preparation_and_pipeline_for_encode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installed: list[tuple[object, str]] = []
    restored: list[tuple[object, str]] = []

    class Timer:
        def __init__(self, owner: object, method: str) -> None:
            self.target = (owner, method)
            installed.append(self.target)

        def reset(self) -> None:
            pass

        def restore(self) -> None:
            restored.append(self.target)

    monkeypatch.setattr(iter_speed, "MethodTimer", Timer)
    pipeline = SimpleNamespace(encode=lambda: None)
    executor = SimpleNamespace(_prepare_training_data=lambda: None)
    callback = iter_speed.IterSpeed(every_n=2)
    callback.trainer = SimpleNamespace(executor=executor)
    callback.on_train_start(pipeline)
    assert installed == [(pipeline, "encode"), (executor, "_prepare_training_data")]
    callback.on_train_start(pipeline)
    callback.on_train_end(pipeline)
    assert restored == installed
    assert not hasattr(pipeline, "_prepare_training_data")


def test_padding_observer_reads_a_fresh_snapshot_without_mutating_it(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {
        "MAX_CAUSAL_LEN_IMAGE_BATCH": 1,
        "MAX_FULL_LEN_IMAGE_BATCH": 2,
        "MAX_CAUSAL_LEN_VIDEO_BATCH": 3,
        "MAX_FULL_LEN_VIDEO_BATCH": 4,
    }
    calls: list[None] = []
    logs: list[dict[str, int]] = []

    def snapshot() -> MappingProxyType[str, int]:
        calls.append(None)
        return MappingProxyType(dict(values))

    monkeypatch.setattr(
        sequence_packing_padding, "wandb", SimpleNamespace(run=True, log=lambda data, **kwargs: logs.append(data))
    )
    callback = sequence_packing_padding.SequencePackingPadding(get_padding_stats=snapshot)
    for iteration in (1, 2):
        values["MAX_CAUSAL_LEN_IMAGE_BATCH"] = iteration
        callback.every_n_impl(None, None, {}, {}, torch.tensor(0.0), iteration)
    assert len(calls) == 2
    assert [entry["SequencePackingPadding/max_causal_len_image_batch"] for entry in logs] == [1, 2]
    assert values["MAX_CAUSAL_LEN_IMAGE_BATCH"] == 2


@pytest.mark.parametrize(
    "mode,num_frames,use_ema", [("text2image", 1, False), ("text2video", 5, True), ("image2video", 5, True)]
)
def test_vision_callback_adopts_trainer_executor_and_restores_rng(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, num_frames: int, use_ema: bool
) -> None:
    from cosmos_framework.callbacks.vision_sampling import VisionSamplingCallback

    pipeline = torch.nn.Linear(1, 1)
    pipeline.input_caption_key, pipeline.input_image_key, pipeline.input_video_key = "caption", "images", "video"
    pipeline.config = SimpleNamespace(ema=SimpleNamespace(enabled=use_ema), video_temporal_causal=False)
    calls: list[dict[str, Any]] = []

    class ExistingExecutor:
        device = torch.device("cpu")
        dtype = torch.float32
        use_system_prompt = False

        def generate(self, prompts: list[str], **options: Any) -> list[torch.Tensor]:
            calls.append({"prompts": prompts, **options})
            random.random()
            np.random.rand()
            torch.rand(3)
            return [torch.zeros(1, 3, num_frames, 8, 8)]

    executor = ExistingExecutor()
    executor.pipeline = pipeline
    trainer = SimpleNamespace(executor=executor)
    config = SimpleNamespace(
        trainer=SimpleNamespace(
            callbacks={
                "sampling": {
                    "_target_": VisionSamplingCallback,
                    "every_n": 2,
                    "output_dir": str(tmp_path),
                    "mode": mode,
                    "height": 8,
                    "width": 8,
                    "num_frames": num_frames,
                    "use_ema": use_ema,
                }
            }
        )
    )
    group = CallBackGroup(config, trainer)
    group.on_train_start(pipeline)
    callback = group._callbacks[0]
    assert callback.inferencer.executor is executor
    assert callback.inferencer.executor.pipeline is pipeline
    monkeypatch.setattr("cosmos_framework.callbacks.every_n.distributed.barrier", lambda: None)
    monkeypatch.setattr("cosmos_framework.callbacks.every_n.log.debug", lambda *args: None)

    # The callback's media writer may initialize libraries lazily. Exercise RNG
    # restoration for those side effects as well as model generation itself.
    def save(*args: Any, **kwargs: Any) -> None:
        random.random()
        np.random.rand()
        torch.rand(3)

    monkeypatch.setattr("cosmos_framework.callbacks.vision_sampling.save_img_or_video", save)
    batch = {"caption": ["A red cube."], "video": torch.zeros(1, 3, 5, 8, 8)}
    python_rng, numpy_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    group.on_training_step_end(pipeline, batch, {}, torch.tensor(0.0), iteration=1)
    assert not calls
    group.on_training_step_end(pipeline, batch, {}, torch.tensor(0.0), iteration=2)
    assert len(calls) == 1 and calls[0]["use_ema"] is use_ema
    assert random.getstate() == python_rng
    np.testing.assert_equal(np.random.get_state(), numpy_rng)
    assert torch.equal(torch.get_rng_state(), torch_rng)
    assert callback.inferencer.executor is executor and executor.pipeline is pipeline
    assert (tmp_path / "iteration_00000002" / f"{mode}-requests.json").is_file()


def test_vision_callback_writer_failure_restores_rng(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.callbacks.vision_sampling import VisionSamplingCallback

    pipeline = SimpleNamespace(input_caption_key="caption", input_image_key="images", input_video_key="video")
    executor = SimpleNamespace(
        pipeline=pipeline,
        device=torch.device("cpu"),
        generate=lambda **kwargs: [torch.zeros(1, 3, 1, 8, 8)],
    )
    # Generate is called with prompts positionally by the public Inferencer API.
    executor.generate = lambda *args, **kwargs: [torch.zeros(1, 3, 1, 8, 8)]
    trainer = SimpleNamespace(executor=executor)
    callback = VisionSamplingCallback(
        every_n=1, output_dir=str(tmp_path), mode="text2image", height=8, width=8, num_frames=1
    )
    callback.trainer = trainer

    def fail(*args: Any, **kwargs: Any) -> None:
        random.random()
        torch.rand(1)
        raise OSError("disk full")

    monkeypatch.setattr("cosmos_framework.callbacks.vision_sampling.save_img_or_video", fail)
    python_rng, torch_rng = random.getstate(), torch.get_rng_state()
    with pytest.raises(RuntimeError, match="disk full"):
        callback.every_n_impl(trainer, pipeline, {"caption": ["A cube."]}, {}, torch.tensor(0), 1)
    assert random.getstate() == python_rng
    assert torch.equal(torch.get_rng_state(), torch_rng)


def _vision_callback_failure_worker(rank: int, directory: str, failing_rank: int, failure: str) -> None:
    """Inject errors after a completed forward collective, with communication intact."""
    from cosmos_framework.callbacks.vision_sampling import VisionSamplingCallback

    root = Path(directory)
    dist.init_process_group(
        "gloo", init_method=f"file://{root / 'gloo-init'}", rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    try:
        pipeline = SimpleNamespace(input_caption_key="caption", input_image_key="images", input_video_key="video")
        generate_calls: list[list[str]] = []
        save_calls: list[int] = []

        class ExistingExecutor:
            device = torch.device("cpu")

            def generate(self, prompts: list[str], **options: Any) -> list[torch.Tensor]:
                generate_calls.append(prompts)
                # Decode may fail on one rank after all forward collectives
                # finish. This does not simulate failure inside a collective.
                completed_forward = torch.tensor(1)
                dist.all_reduce(completed_forward)
                assert completed_forward.item() == 2
                random.random()
                np.random.rand()
                torch.rand(3)
                if (rank == failing_rank or failing_rank == -2) and failure in {"oom", "runtime"}:
                    error_type = torch.OutOfMemoryError if failure == "oom" else RuntimeError
                    raise error_type(f"decode failed on rank {rank}")
                return [torch.zeros(1, 3, 1, 8, 8)]

        executor = ExistingExecutor()
        executor.pipeline = pipeline
        trainer = SimpleNamespace(executor=executor)
        config = SimpleNamespace(
            trainer=SimpleNamespace(
                callbacks={
                    "sampling": {
                        "_target_": VisionSamplingCallback,
                        "every_n": 1,
                        "output_dir": str(root / "media"),
                        "mode": "text2image",
                        "height": 8,
                        "width": 8,
                        "num_frames": 1,
                    }
                }
            )
        )
        callbacks = CallBackGroup(config, trainer)
        callbacks.on_train_start(pipeline)
        callback = callbacks._callbacks[0]

        def save(generated: list[torch.Tensor], request: dict[str, Any], iteration: int) -> None:
            save_calls.append(iteration)
            random.random()
            np.random.rand()
            torch.rand(3)
            if failure == "writer":
                raise OSError("disk full")

        callback._save = save
        random.seed(120 + rank)
        np.random.seed(120 + rank)
        torch.manual_seed(120 + rank)
        python_rng, numpy_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
        caught: Exception | None = None
        try:
            callbacks.on_training_step_end(
                pipeline, {"caption": [f"rank-{rank} caption"]}, {}, torch.tensor(0.0), iteration=1
            )
        except Exception as error:
            caught = error

        assert random.getstate() == python_rng
        np.testing.assert_equal(np.random.get_state(), numpy_rng)
        assert torch.equal(torch.get_rng_state(), torch_rng)
        assert callback.inferencer.executor is executor and executor.pipeline is pipeline
        assert generate_calls == [["rank-0 caption"]]
        if failure in {"oom", "runtime"}:
            name = "OutOfMemoryError" if failure == "oom" else "RuntimeError"
            selected_rank = 0 if failing_rank == -2 else failing_rank
            expected_error = (
                f"Sampling generation failed on rank {selected_rank}: {name}: decode failed on rank {selected_rank}"
            )
            assert type(caught) is RuntimeError
            assert str(caught) == expected_error
            assert not save_calls
        elif failure == "writer":
            expected_error = "Sampling artifact write failed on rank zero: OSError: disk full"
            assert type(caught) is RuntimeError
            assert str(caught) == expected_error
            assert save_calls == ([1] if rank == 0 else [])
        else:
            expected_error = None
            assert caught is None
            assert save_calls == ([1] if rank == 0 else [])

        errors: list[str | None] = [None, None]
        dist.all_gather_object(errors, str(caught) if caught is not None else None)
        assert errors == [expected_error, expected_error]
        dist.barrier()
        (root / f"rank-{rank}.json").write_text(
            json.dumps({"rank": rank, "error": expected_error, "save_calls": save_calls, "continued": True})
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "failing_rank,failure",
    [(0, "oom"), (1, "oom"), (0, "runtime"), (1, "runtime"), (-2, "oom"), (-1, "success"), (0, "writer")],
    ids=["oom-rank0", "oom-rank1", "runtime-rank0", "runtime-rank1", "oom-both-ranks", "success", "writer"],
)
def test_vision_callback_two_rank_generation_failure_protocol(tmp_path: Path, failing_rank: int, failure: str) -> None:
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    context = mp.spawn(
        _vision_callback_failure_worker, args=(str(tmp_path), failing_rank, failure), nprocs=2, join=False
    )
    try:
        deadline = time.monotonic() + 60
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail("Sampling callback failed to complete its two-rank error protocol within 60 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
    for rank in range(2):
        report = json.loads((tmp_path / f"rank-{rank}.json").read_text())
        assert report["rank"] == rank and report["continued"]


@pytest.mark.parametrize("error_type", [torch.OutOfMemoryError, RuntimeError])
def test_vision_callback_single_process_preserves_generation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    from cosmos_framework.callbacks.vision_sampling import VisionSamplingCallback

    pipeline = SimpleNamespace(input_caption_key="caption", input_image_key="images", input_video_key="video")
    expected_error = error_type("decode failed")
    save_calls: list[int] = []

    def generate(*args: Any, **kwargs: Any) -> list[torch.Tensor]:
        random.random()
        np.random.rand()
        torch.rand(3)
        raise expected_error

    executor = SimpleNamespace(pipeline=pipeline, device=torch.device("cpu"), generate=generate)
    trainer = SimpleNamespace(executor=executor)
    callback = VisionSamplingCallback(
        every_n=1, output_dir=str(tmp_path), mode="text2image", height=8, width=8, num_frames=1
    )
    callback.trainer = trainer
    callback.on_train_start(pipeline)
    monkeypatch.setattr(callback, "_save", lambda *args: save_calls.append(1))
    python_rng, numpy_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    with pytest.raises(error_type, match="decode failed") as caught:
        callback.every_n_impl(trainer, pipeline, {"caption": ["A cube."]}, {}, torch.tensor(0), 1)
    assert caught.value is expected_error
    assert not save_calls
    assert random.getstate() == python_rng
    np.testing.assert_equal(np.random.get_state(), numpy_rng)
    assert torch.equal(torch.get_rng_state(), torch_rng)
    assert callback.inferencer.executor is executor and executor.pipeline is pipeline


def test_vision_callback_accepts_a_distilled_training_config_and_keeps_the_default_solver(tmp_path: Path) -> None:
    """The explicit solver choice lifts the interim guard's train-start refusal: the trainer's executor samples with
    its configured default solver and the callback's own guidance (the original's training-side callbacks took
    ``self.sampler``); the inference entry's distilled choice (``distilled_sampling_options``) is for executors in
    inference mode only."""
    from cosmos_framework.callbacks.vision_sampling import VisionSamplingCallback
    from cosmos_framework.inference.preprocessing.batching import distilled_sampling_options

    pipeline = SimpleNamespace(
        config=SimpleNamespace(
            ema=SimpleNamespace(enabled=False),
            video_temporal_causal=False,
            fixed_step_sampler_config=SimpleNamespace(t_list=[1.0, 0.5], sample_type="sde"),
        )
    )
    executor = SimpleNamespace(
        pipeline=pipeline,
        device=torch.device("cpu"),
        config=SimpleNamespace(enable_inference_mode=False),
        fixed_step_sampler=object(),
        generate=lambda *args, **kwargs: None,
    )
    callback = VisionSamplingCallback(
        every_n=1, output_dir=str(tmp_path), mode="text2video", height=8, width=8, num_frames=5, use_ema=False
    )
    callback.trainer = SimpleNamespace(executor=executor)
    callback.on_train_start(pipeline)
    assert callback.inferencer is not None and callback.inferencer.executor is executor
    assert distilled_sampling_options(executor) == {}
    inference = SimpleNamespace(config=SimpleNamespace(enable_inference_mode=True), fixed_step_sampler=object())
    assert distilled_sampling_options(inference) == {"sampler": inference.fixed_step_sampler, "guidance": 1.0}


@pytest.mark.parametrize("ema_enabled,causal", [(False, False), (True, True)])
def test_vision_callback_rejects_unavailable_ema_and_autoregression(
    tmp_path: Path, ema_enabled: bool, causal: bool
) -> None:
    from cosmos_framework.callbacks.vision_sampling import VisionSamplingCallback

    pipeline = SimpleNamespace(
        config=SimpleNamespace(ema=SimpleNamespace(enabled=ema_enabled), video_temporal_causal=causal)
    )
    executor = SimpleNamespace(pipeline=pipeline, generate=lambda *args, **kwargs: None)
    callback = VisionSamplingCallback(
        every_n=1,
        output_dir=str(tmp_path),
        mode="text2video",
        height=8,
        width=8,
        num_frames=5,
        use_ema=True,
    )
    callback.trainer = SimpleNamespace(executor=executor)
    with pytest.raises(ValueError, match="noncausal" if causal else "EMA-enabled"):
        callback.on_train_start(pipeline)
    assert callback.inferencer is None

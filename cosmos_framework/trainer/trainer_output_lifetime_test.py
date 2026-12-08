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

import json
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.runtime.profiling import allocator_stats
from cosmos_framework.trainer import trainer as trainer_module
from cosmos_framework.trainer.trainer import ContextParallelDataWindow, Trainer


def _noop(*args: Any, **kwargs: Any) -> None:
    del args, kwargs


def _context(*args: Any, **kwargs: Any) -> Any:
    del args, kwargs
    return nullcontext()


class _TrainingTimer:
    def __init__(self) -> None:
        # Old samples must not be re-recorded, including optimizer work from earlier microsteps.
        self.results: dict[str, list[float]] = {
            name: [1000.0] for name in ("dataloader_train", "forward", "backward", "optimizer_step")
        }
        self._dataloader_calls: int = 0

    @contextmanager
    def __call__(self, name: str) -> Iterator[None]:
        assert name == "dataloader_train"
        try:
            yield
        finally:
            self._dataloader_calls += 1
            self.results[name].append(float(self._dataloader_calls))


@pytest.mark.L0
@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.CPU),
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    ],
)
@pytest.mark.parametrize("accumulation", [1, 2])
@pytest.mark.parametrize("cp_size", [1, 2])
@pytest.mark.parametrize("retain_in_callback", [False, True])
@pytest.mark.parametrize("skip_model_update", [False, True])
def test_outputs_live_only_as_long_as_their_consumers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    device: str,
    accumulation: int,
    cp_size: int,
    retain_in_callback: bool,
    skip_model_update: bool,
    record_property: Callable[[str, Any], None],
) -> None:
    _exercise_output_lifetime(
        monkeypatch,
        tmp_path,
        device=device,
        accumulation=accumulation,
        cp_size=cp_size,
        retain_in_callback=retain_in_callback,
        skip_model_update=skip_model_update,
        record_property=record_property,
    )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("accumulation", "skip_model_update"), [(1, False), (2, False), (2, True)])
def test_allocator_stats_preserve_output_lifetime_across_accumulation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    accumulation: int,
    skip_model_update: bool,
    record_property: Callable[[str, Any], None],
) -> None:
    _exercise_output_lifetime(
        monkeypatch,
        tmp_path,
        device="cpu",
        accumulation=accumulation,
        cp_size=2,
        retain_in_callback=False,
        skip_model_update=skip_model_update,
        record_property=record_property,
        enable_allocator_stats=True,
    )


def _exercise_output_lifetime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    device: str,
    accumulation: int,
    cp_size: int,
    retain_in_callback: bool,
    skip_model_update: bool,
    record_property: Callable[[str, Any], None],
    enable_allocator_stats: bool = False,
) -> None:
    """Exercise the real train loop while replacing model work and external services."""
    for name in [
        "maybe_enable_cpu_memory_profiling",
        "maybe_enable_profiling",
        "maybe_enable_memory_snapshot",
        "maybe_enable_nsys_profiling",
    ]:
        monkeypatch.setattr(trainer_module, name, _context)
    for name in ["one_logger_train_step_timer_start", "one_logger_train_step_timer_end"]:
        monkeypatch.setattr(trainer_module, name, _noop)
    monkeypatch.setattr(trainer_module.signal, "alarm", _noop)
    monkeypatch.setattr(trainer_module.device, "to", lambda value, **kwargs: value)
    monkeypatch.setattr(trainer_module.distributed, "barrier", _noop)
    monkeypatch.setattr(trainer_module.dist, "is_available", lambda: False)
    # CP communication is covered separately; these cases check the trainer's
    # actual raw-batch window bookkeeping without creating a process group.
    monkeypatch.setattr(trainer_module.dist, "get_backend", lambda group: "gloo")
    monkeypatch.setattr(trainer_module.dist, "all_reduce", _noop)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    monkeypatch.setenv("GROUPED_MM_SM_CARVEOUT", "0")
    if skip_model_update and device == "cpu":
        zeros = torch.zeros

        def cpu_zeros(*args: Any, **kwargs: Any) -> torch.Tensor:  # returns: [...]
            kwargs["device"] = "cpu"
            return zeros(*args, **kwargs)  # [...]

        monkeypatch.setattr(torch, "zeros", cpu_zeros)

    references: list[weakref.ReferenceType[torch.Tensor]] = []
    retained: list[tuple[dict[str, Any], torch.Tensor]] = []
    batch_ids: list[int] = []
    callbacks_seen: list[tuple[str, int]] = []
    allocated_before: list[int] = []
    if enable_allocator_stats:
        stats = {"allocated_bytes.all.current": 128, "reserved_bytes.all.current": 256, "num_device_alloc": 0}
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: stats.copy())
        monkeypatch.setattr(allocator_stats.wandb, "run", None)
        monkeypatch.setattr(trainer_module.distributed, "get_rank", lambda: 3)
        monkeypatch.setenv("SLURM_JOB_ID", "allocator-integration")

        def profile_step() -> None:
            assert all(ref() is None for ref in references)
            stats["num_device_alloc"] += 1

        monkeypatch.setattr(
            trainer_module,
            "maybe_enable_profiling",
            lambda *args, **kwargs: nullcontext(SimpleNamespace(step=profile_step)),
        )
    trainer = object.__new__(Trainer)
    trainer._cp_data_window = ContextParallelDataWindow()
    trainer.config = SimpleNamespace(
        trainer=SimpleNamespace(
            memory_format=torch.contiguous_format,
            grad_scaler_args={"enabled": False},
            distributed_parallelism="fsdp",
            run_validation=False,
            save_zero_checkpoint=False,
            max_iter=4,
            grad_accum_iter=accumulation,
            skip_model_update=skip_model_update,
            logging_iter=50,
            profiling=SimpleNamespace(
                gpu_allocator=SimpleNamespace(enabled=enable_allocator_stats, flush_interval=10),
            ),
            timeout_period=0,
            straggler_detection=SimpleNamespace(analyze_dataloading=False),
        ),
        optimizer=None,
        scheduler=None,
        executor=None,
        checkpoint=SimpleNamespace(save_iter=100),
        job=SimpleNamespace(path_local=str(tmp_path)),
    )
    # Training horizon that Trainer.__init__ derives (iteration-based).
    trainer.max_iterations = trainer.config.trainer.max_iter
    trainer.steps_per_epoch = None
    trainer.checkpointer = SimpleNamespace(load=lambda *args: 0, save=_noop, finalize=_noop)
    training_timer = _TrainingTimer()
    trainer.training_timer = training_timer
    trainer.straggler_detector = SimpleNamespace(profile_section=_context, generate_report=_noop)
    model = SimpleNamespace(
        training=True,
        config=SimpleNamespace(joint_attn_implementation="multiview"),
        _cp_window_slot=0,
        parallel_dims=SimpleNamespace(
            cp_enabled=cp_size > 1, cp_mesh=SimpleNamespace(size=lambda: cp_size, get_group=lambda: None)
        ),
        on_train_start=_noop,
        init_optimizer_scheduler=lambda *args: (None, None),
    )
    model.to = lambda *args, **kwargs: model
    model.pipeline = model
    monkeypatch.setattr(trainer_module, "instantiate", lambda executor_config, pipeline: pipeline)

    def step(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], torch.Tensor]:
        assert not skip_model_update, "Data-loading-only mode must not call training_step"
        assert all((ref() is not None) == retain_in_callback for ref in references)
        if device == "cuda":
            torch.cuda.synchronize()
            allocated_before.append(torch.cuda.memory_allocated())
        prediction = torch.zeros(1024 * 1024, device=device)  # [1048576]
        loss = prediction.mean()  # []
        references[:] = [weakref.ref(prediction), weakref.ref(loss)]
        model._cp_window_slot = (model._cp_window_slot + 1) % cp_size
        training_timer.results["forward"].append(10.0 + len(batch_ids))
        training_timer.results["backward"].append(20.0 + len(batch_ids))
        grad_accum_iter = (trainer.grad_accum_iter + 1) % accumulation
        if grad_accum_iter == 0:
            training_timer.results["optimizer_step"].append(100.0 + kwargs["iteration"])
        text_length = 3 + len(batch_ids)
        output = {
            "model_pred": prediction,
            "batch_size": 2,
            "is_image_batch": False,
            "und_token_length": text_length,
            "gen_token_length": 24,
            "split_lens": [text_length, 24],
            "attn_modes": ["causal", "full"],
            "num_vision_items_per_sample": [2, 1],
            "num_views_per_vision_item": [2, 2, 3],
        }
        trainer.grad_accum_iter = grad_accum_iter
        return output, loss

    def batch_end(model: Any, data: Any, output: dict[str, Any], loss: torch.Tensor, *, iteration: int) -> None:
        del model
        batch_ids.append(data["batch_id"])
        if skip_model_update:
            assert all((ref() is not None) == retain_in_callback for ref in references)
            assert output == {} and loss.shape == () and loss.item() == 0
            references[:] = [weakref.ref(loss)]
        else:
            assert references[0]() is output["model_pred"] and references[1]() is loss
        if retain_in_callback:
            retained.append((output, loss))
        callbacks_seen.append(("batch_end", iteration))

    def step_end(model: Any, data: Any, output: dict[str, Any], loss: torch.Tensor, *, iteration: int) -> None:
        del model, data
        assert references[-1]() is loss
        if not skip_model_update:
            assert references[0]() is output["model_pred"]
        callbacks_seen.append(("step_end", iteration))

    callbacks = SimpleNamespace(
        **{
            name: _noop
            for name in [
                "on_optimizer_init_start",
                "on_optimizer_init_end",
                "on_train_start",
                "on_before_dataloading",
                "on_after_dataloading",
                "on_training_step_start",
                "on_training_step_batch_start",
                "on_train_end",
                "on_app_end",
            ]
        }
    )
    callbacks.on_training_step_batch_end = batch_end
    callbacks.on_training_step_end = step_end
    trainer.callbacks = callbacks
    trainer.training_step = step
    trainer.train(model, [{"batch_id": index, "batch_size": 99} for index in range(4 * accumulation)], [])
    assert batch_ids == [index // cp_size for index in range(4 * accumulation)]
    assert not trainer._cp_data_window.active
    assert [iteration for name, iteration in callbacks_seen if name == "batch_end"] == [
        index // accumulation for index in range(4 * accumulation)
    ]
    assert [iteration for name, iteration in callbacks_seen if name == "step_end"] == [1, 2, 3, 4]
    assert all((ref() is not None) == retain_in_callback for ref in references)
    if device == "cuda" and not retain_in_callback and not skip_model_update:
        assert max(allocated_before) - min(allocated_before) < 1024 * 1024
    if retained:
        if skip_model_update:
            assert all(item[0] == {} for item in retained)
        else:
            assert all(item[0]["model_pred"].numel() == 1024 * 1024 for item in retained)
        retained.clear()
        assert all(ref() is None for ref in references)
    if enable_allocator_stats:
        output_path = tmp_path / "allocator_stats" / "allocator-integration" / "rank_00003.jsonl"
        records = [json.loads(line) for line in output_path.read_text().splitlines()]
        assert [record["iteration"] for record in records] == [1, 2, 3, 4]
        for index, record in enumerate(records):
            assert record["status"] == "complete" and record["rank"] == 3
            assert len(record["microbatches"]) == accumulation
            assert record["counter_delta"]["num_device_alloc"] == 1
            # End-of-step counters include profiler work after output tensors have been released.
            assert record["memory_end"]["num_device_alloc"] == index + 1
            microsteps = range(index * accumulation, (index + 1) * accumulation)
            expected_timings = {"dataloader_train": sum(1.0 + microstep for microstep in microsteps)}
            if not skip_model_update:
                expected_timings.update(
                    forward=sum(10.0 + microstep for microstep in microsteps),
                    backward=sum(20.0 + microstep for microstep in microsteps),
                    optimizer_step=100.0 + index,
                )
            assert record["timing_s"] == expected_timings
            for microstep, batch in enumerate(record["microbatches"]):
                if skip_model_update:
                    assert batch == {"attention_implementation": "multiview"}
                    continue
                text_length = 3 + index * accumulation + microstep
                assert batch["batch_size"] == 2
                assert batch["is_image_batch"] is False
                assert batch["und_token_length"] == text_length
                assert batch["gen_token_length"] == 24
                assert batch["total_tokens"] == text_length + 24
                assert batch["sequence_lengths"]["sum"] == text_length + 24
                assert batch["num_vision_items_per_sample"] == [2, 1]
                assert batch["num_views_per_vision_item"] == [2, 2, 3]
                assert batch["attention_mode_counts"] == {"causal": 1, "full": 1}
                assert batch["attention_implementation"] == "multiview"
                assert "model_pred" not in batch
        assert trainer.allocator_stats is None
    else:
        assert not (tmp_path / "allocator_stats").exists()
    record_property("device", device)
    record_property("allocated_before_microstep", allocated_before)
    record_property("cp_batch_ids", batch_ids)
    record_property("callback_ownership_preserved", retain_in_callback)
    record_property("skip_model_update", skip_model_update)

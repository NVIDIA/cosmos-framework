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

"""Tests for how the benchmark plans its sweep and what it refuses to measure.

Actual timing measurements need GPUs; what is tested here is the arithmetic that
decides which points get run, which is where a bad sweep design would come from,
plus the guard that keeps a run from carrying work its calibration denies. CPU
test doubles also check step counts and CP-window resets in the timing loop.

Run with::

    PYTHONPATH=. pytest -v projects/cosmos3/cosmos3/cost_model/benchmark_test.py
"""

from __future__ import annotations  # noqa: I001

import gc
import json
import weakref
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from cosmos_framework.data.generator.cost_model.spec import SampleSpec
from cosmos_framework.tools.cost_model.benchmark import batch_size_for_token_target, build_model
from omegaconf import DictConfig
from cosmos_framework.tools.cost_model import benchmark
from cosmos_framework.trainer.pipelines.mot.batch_transport import prepare_batch_transport
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor

TARGET = 20_000

# The clip-length ladder a sweep runs. Frames of 1 enter as an image, which is how
# the benchmark builds a still, so the ladder is the image plus the video lengths.
FRAME_LADDER = (5, 17, 33, 61, 121, 181, 241, 297)


def video_spec(frames: int, resolution: str = "480", text_tokens: int = 512) -> SampleSpec:
    return SampleSpec(modality="video", resolution=resolution, num_pixel_frames=frames, text_tokens=text_tokens)


def image_spec(resolution: str = "480", text_tokens: int = 512) -> SampleSpec:
    return SampleSpec(modality="image", resolution=resolution, num_pixel_frames=1, text_tokens=text_tokens)


def ladder(resolution: str = "480") -> list[SampleSpec]:
    return [image_spec(resolution), *(video_spec(frames, resolution) for frames in FRAME_LADDER)]


@pytest.mark.L0
@pytest.mark.CPU
class TestBatchSizeForTokenTarget:
    """Filling every timed step to the same token target.

    Two things depend on this. A step far below the target is bandwidth-bound and
    retires tokens more slowly than a full one, so it sits on a different
    efficiency curve than the long clips it is fitted alongside; and a sweep whose
    batch size never varies cannot separate ``F`` from ``c0``.
    """

    def test_a_short_shape_is_batched_up_towards_the_target(self) -> None:
        spec = image_spec("256")
        assert spec.total_tokens < TARGET

        size = batch_size_for_token_target(spec, TARGET)

        assert size * spec.total_tokens <= TARGET
        # And as close to it as whole samples allow: one more would overshoot.
        assert (size + 1) * spec.total_tokens > TARGET

    def test_a_shape_longer_than_the_target_runs_alone(self) -> None:
        spec = video_spec(297, resolution="720")
        assert spec.total_tokens > TARGET

        assert batch_size_for_token_target(spec, TARGET) == 1

    def test_only_a_shape_that_overruns_alone_puts_a_step_over(self) -> None:
        """Rounding down makes the target a ceiling, with one unavoidable exception.

        A sample longer than the whole target cannot be split, and a step of zero
        samples measures nothing, so that one row goes over by its own length.
        """
        for spec in ladder("720"):
            size = batch_size_for_token_target(spec, TARGET)

            assert size >= 1
            assert size * spec.total_tokens <= TARGET or size == 1

    def test_the_batch_size_varies_across_a_ladder(self) -> None:
        """The property that makes F identifiable, and the reason for sizing per shape.

        The count that fits falls as the sample lengthens, so the per-sample column
        moves from row to row while the intercept does not. A sweep pinned to one
        batch size leaves the two proportional and only their sum determined.
        """
        sizes = {batch_size_for_token_target(spec, TARGET) for spec in ladder()}

        assert len(sizes) > 1

    def test_a_higher_target_never_asks_for_fewer_samples(self) -> None:
        spec = video_spec(17)

        sizes = [batch_size_for_token_target(spec, target) for target in (1, TARGET, 4 * TARGET)]

        assert sizes == sorted(sizes)
        assert sizes[0] == 1


@pytest.mark.L0
@pytest.mark.CPU
class TestTheEmaCopyCannotBeAskedFor:
    """The benchmark never builds ``net_ema``, and says so rather than drifting.

    Every calibration it writes records the EMA average as untimed, so an override
    that switched the copy back on would leave that record wrong, and the fit would
    carry an EMA average in ``c0`` that nothing downstream knows about.
    """

    def test_an_override_that_touches_ema_is_refused(self) -> None:
        # Refused before the config loads, so this needs neither GPUs nor a real
        # experiment name.
        with pytest.raises(ValueError, match="never builds the EMA copy"):
            build_model("any-experiment", world_size=1, extra_overrides=["model.config.ema.enabled=True"])

    def test_disabling_it_by_hand_is_refused_too(self) -> None:
        """Even agreeing with the benchmark: the override is redundant, so it is a mistake."""
        with pytest.raises(ValueError, match="never builds the EMA copy"):
            build_model("any-experiment", world_size=1, extra_overrides=["model.config.ema.enabled=False"])


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("extra_overrides", [[], ["model.config.release_cp_raw_batch_after_preprocessing=True"]])
def test_benchmark_retains_raw_video(extra_overrides: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """An enabled recipe or CLI override must not consume the reusable synthetic video."""

    def load_test_config(config_path: str, experiment: str, overrides: list[str]) -> DictConfig:
        # Exercise override precedence without importing the full experiment registry.
        config = DictConfig(
            {
                "model": {"config": {"release_cp_raw_batch_after_preprocessing": True}},
                "trainer": {
                    "compile_config": {
                        "recompile_limit": 100,
                        "use_duck_shape": False,
                        "mix_order_reduction_non_strict_mode": True,
                    }
                },
                "optimizer": {},
                "scheduler": {},
            }
        )
        config.merge_with_dotlist([f"experiment={experiment}", *overrides])
        return config

    model = Mock()
    model.cuda.return_value = model
    model.init_optimizer_scheduler.return_value = (None, None)

    def instantiate_test_model(model_config: DictConfig) -> Mock:
        assert model_config.config.release_cp_raw_batch_after_preprocessing is False
        return model

    monkeypatch.setattr(benchmark, "load_config", load_test_config)
    monkeypatch.setattr(benchmark, "instantiate", instantiate_test_model)
    set_torch_compile_options = Mock()
    monkeypatch.setattr(benchmark.misc, "set_torch_compile_options", set_torch_compile_options)

    build_model(
        "release-enabled-experiment", world_size=32, extra_overrides=extra_overrides, context_parallel_shard_degree=32
    )
    # The benchmark compiles with the experiment's compile settings, as the trainer does.
    set_torch_compile_options.assert_called_once_with(100, False, True)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("cp_size", "steps"),
    [(1, 10), (32, 10), (64, 10), (64, 64), (64, 65)],
)
def test_timed_steps_and_fresh_cp_windows(cp_size: int, steps: int, monkeypatch: pytest.MonkeyPatch) -> None:
    model = SimpleNamespace(
        parallel_dims=SimpleNamespace(cp_size=cp_size),
        _cp_window_slot=5,
        _cp_local_training_payload={"shape": "old"},
        _cp_prepared_training_payload=prepare_batch_transport({"latent": torch.empty(2048)}),  # [N_latent]
    )
    model.reset_cp_data_window = MethodType(MoTPipelineExecutor.reset_cp_data_window, model)
    latent_refs: list[weakref.ReferenceType[torch.Tensor]] = [
        weakref.ref(model._cp_prepared_training_payload.tensors[0])
    ]
    slots: list[int] = []

    def fake_step(
        model: SimpleNamespace,
        optimizer: object,
        scheduler: object,
        batch: dict,
        iteration: int,
        step_optimizer: bool = True,
    ) -> dict:
        slots.append(model._cp_window_slot)
        if cp_size > 1:
            if model._cp_window_slot == 0:
                assert model._cp_local_training_payload is None
                assert model._cp_prepared_training_payload is None
                assert all(reference() is None for reference in latent_refs)
                model._cp_local_training_payload = batch
                # Prepared transport retains its own tensor references even after the raw cache is cleared.
                model._cp_prepared_training_payload = prepare_batch_transport(
                    {"latent": torch.empty(2048)}
                )  # [N_latent]
                latent_refs.append(weakref.ref(model._cp_prepared_training_payload.tensors[0]))
            assert model._cp_local_training_payload is batch
            model._cp_window_slot = (model._cp_window_slot + 1) % cp_size
            if model._cp_window_slot == 0:
                model.reset_cp_data_window()
        return batch

    monkeypatch.setattr(benchmark, "run_step", fake_step)
    monkeypatch.setattr(benchmark.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(benchmark.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(benchmark.time, "perf_counter", Mock(side_effect=[10.0, 30.0, 40.0, 60.0]))
    vae_timer = Mock()
    vae_timer.stop_and_read_ms.return_value = 2000.0
    profiler = MagicMock()

    for shape in ("first", "second"):
        slots.clear()
        batch = {"shape": shape}
        sec_per_step, output, vae_sec_per_step, steps_run = benchmark.time_bucket(
            model,
            None,
            None,
            batch,
            steps=steps,
            warmup=3,
            vae_timer=vae_timer,
            profiler=profiler,
        )
        assert len(slots) == 3 + steps
        assert steps_run == steps
        assert output is batch
        assert sec_per_step == pytest.approx(20.0 / steps)
        assert vae_sec_per_step == pytest.approx(2.0 / steps)
        if cp_size > 1:
            assert slots == [0, 1, 2, *(iteration % cp_size for iteration in range(steps))]
            assert model._cp_window_slot == 0
            assert model._cp_local_training_payload is None
            assert model._cp_prepared_training_payload is None
            assert all(reference() is None for reference in latent_refs)

    assert profiler.step.call_count == 2 * steps
    assert vae_timer.reset.call_count == 2


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("gc_enabled", [True, False])
def test_profiler_and_gc_boundaries(gc_enabled: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    profiler = MagicMock()
    profiler.__enter__.side_effect = lambda: events.append("enter")
    profiler.__exit__.side_effect = lambda *args: events.append("exit")
    profiler.step.side_effect = lambda: events.append("profile_step")

    def fake_step(*args: object, **kwargs: object) -> dict:
        assert not gc.isenabled()
        events.append("run_step")
        return {}

    def collect(generation: int) -> int:
        assert generation == 1
        assert not gc.isenabled()
        events.append("collect")
        return 0

    def perf_counter() -> float:
        events.append("timer")
        return 10.0 * events.count("timer")

    monkeypatch.setattr(benchmark, "run_step", fake_step)
    monkeypatch.setattr(gc, "collect", collect)
    monkeypatch.setattr(benchmark.time, "perf_counter", perf_counter)
    monkeypatch.setattr(benchmark.torch.cuda, "synchronize", lambda: events.append("synchronize"))
    monkeypatch.setattr(benchmark.dist, "is_initialized", lambda: False)
    previous_gc_state = gc.isenabled()
    try:
        gc.enable() if gc_enabled else gc.disable()
        seconds, _, _, _ = benchmark.time_bucket(
            SimpleNamespace(), None, None, {}, steps=2, warmup=2, profiler=profiler
        )
        assert seconds == 5.0
        assert gc.isenabled() == gc_enabled
    finally:
        gc.enable() if previous_gc_state else gc.disable()

    assert events == [
        "run_step",
        "run_step",
        "synchronize",
        "enter",
        "timer",
        "run_step",
        "profile_step",
        "run_step",
        "profile_step",
        "synchronize",
        "timer",
        "exit",
        "collect",
    ]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("gc_enabled", [True, False])
def test_gc_cleanup_after_oom(gc_enabled: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    model = SimpleNamespace(parallel_dims=SimpleNamespace(cp_size=2))
    model.reset_cp_data_window = MethodType(MoTPipelineExecutor.reset_cp_data_window, model)

    def fail_step(model: SimpleNamespace, *args: object, **kwargs: object) -> dict:
        assert not gc.isenabled()
        model._cp_window_slot = 1
        model._cp_local_training_payload = {"shape": "failed"}
        model._cp_prepared_training_payload = prepare_batch_transport({"latent": torch.empty(2048)})  # [N_latent]
        raise benchmark.torch.OutOfMemoryError("test OOM")

    collect = Mock(return_value=0)
    monkeypatch.setattr(benchmark, "run_step", fail_step)
    monkeypatch.setattr(gc, "collect", collect)
    monkeypatch.setattr(benchmark.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(benchmark.dist, "is_initialized", lambda: False)
    previous_gc_state = gc.isenabled()
    try:
        gc.enable() if gc_enabled else gc.disable()
        with pytest.raises(benchmark.torch.OutOfMemoryError, match="test OOM"):
            benchmark.time_bucket(model, None, None, {}, steps=2, warmup=0)
        assert model._cp_window_slot == 0
        assert model._cp_local_training_payload is model._cp_prepared_training_payload is None
        assert gc.isenabled() == gc_enabled
        collect.assert_called_once_with(1)
    finally:
        gc.enable() if previous_gc_state else gc.disable()


@pytest.mark.L0
@pytest.mark.CPU
def test_collective_debug_boundaries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    events: list[str] = []
    group = Mock()
    group._enable_collectives_timing.side_effect = lambda: events.append("enable")
    monkeypatch.setattr(benchmark.dist.distributed_c10d, "_world", SimpleNamespace(pg_map={group: None}))
    monkeypatch.setattr(benchmark.dist, "get_backend", lambda group: "nccl")
    monkeypatch.setattr(benchmark.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(benchmark.torch.cuda, "synchronize", lambda: events.append("synchronize"))
    monkeypatch.setattr(
        benchmark.torch._C._distributed_c10d,
        "_reset_fr_recording_nccl",
        lambda: events.append("reset"),
        raising=False,
    )

    def fake_step(*args: object, **kwargs: object) -> dict:
        events.append("step")
        return {}

    def perf_counter() -> float:
        events.append("timer")
        return 10.0 * events.count("timer")

    def dump(output: Path, groups: list, step_times: list[dict[str, int]], timed_end_ns: int) -> None:
        events.append("dump")
        assert output == tmp_path / "video_720_173f"
        assert groups == [group]
        assert [step["iteration"] for step in step_times] == [0, 1]
        assert all(step["cpu_start_ns"] <= step["cpu_return_ns"] <= timed_end_ns for step in step_times)

    monkeypatch.setattr(benchmark, "run_step", fake_step)
    monkeypatch.setattr(benchmark.time, "perf_counter", perf_counter)
    monkeypatch.setattr(benchmark, "dump_collective_debug", dump)
    seconds, _, _, _ = benchmark.time_bucket(
        SimpleNamespace(), None, None, {}, steps=2, warmup=1, collective_debug_output=tmp_path / "video_720_173f"
    )

    assert seconds == 5.0
    assert events == ["enable", "step", "synchronize", "reset", "timer", "step", "step", "synchronize", "timer", "dump"]


@pytest.mark.L0
@pytest.mark.CPU
def test_collective_dump_waits_for_gpu_duration_retirement(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    events: list[str] = []
    group = Mock()
    group._wait_for_pending_works.side_effect = lambda: events.append("retire")

    def dump(**kwargs: bool) -> bytes:
        assert events == ["retire"]
        assert kwargs == {"includeCollectives": True, "includeStackTraces": False, "onlyActive": False}
        return b"serialized-flight-recorder"

    monkeypatch.setattr(benchmark.torch._C._distributed_c10d, "_dump_nccl_trace", dump, raising=False)
    monkeypatch.setattr(benchmark.dist, "get_rank", lambda: 7)
    monkeypatch.setattr(benchmark.dist, "get_world_size", lambda: 128)
    monkeypatch.setenv("TORCH_FR_BUFFER_SIZE", "65536")
    output = tmp_path / "rank7" / "video_720_173f"
    step_times = [{"iteration": 0, "cpu_start_ns": 123, "cpu_return_ns": 456}]
    benchmark.dump_collective_debug(output, [group], step_times, 789)

    assert output.with_suffix(".pickle").read_bytes() == b"serialized-flight-recorder"
    metadata = json.loads(output.with_suffix(".json").read_text())
    assert (metadata["rank"], metadata["world_size"]) == (7, 128)
    assert metadata["steps"] == step_times
    assert metadata["timed_end_ns"] == 789

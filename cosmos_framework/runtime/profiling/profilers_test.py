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

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from cosmos_framework.configs.base import config
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.profiling import profilers as profiling


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("enabled", [False, True])
def test_allocator_stats_are_independent_of_trace_schedule_and_target_ranks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool
) -> None:
    training_config = config.Config(
        model=config.LazyDict({}),
        optimizer=config.LazyDict({}),
        scheduler=config.LazyDict({}),
        dataloader_train=None,
        dataloader_val=None,
    )
    settings = training_config.trainer.profiling
    settings.gpu_allocator.enabled = enabled
    settings.gpu_allocator.flush_interval = 7
    settings.torch.enabled = False
    settings.torch.target_ranks = [0]
    settings.torch.profile_freq = 15
    settings.gpu_memory.target_ranks = [0]
    settings.gpu_memory.profile_freq = 3
    training_config.trainer.logging_iter = 50
    monkeypatch.setenv("IMAGINAIRE_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(profiling.distributed, "get_rank", lambda: 127)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    factory = Mock()
    monkeypatch.setattr(profiling, "AllocatorStats", factory)

    with profiling.maybe_enable_allocator_stats(training_config) as recorder:
        assert recorder is (factory.return_value if enabled else None)
    if enabled:
        factory.assert_called_once_with(training_config.job.path_local, rank=127, flush_interval=7, wandb_interval=50)
        factory.return_value.close.assert_called_once_with()
    else:
        factory.assert_not_called()


@pytest.mark.L0
def test_default_profiling_schedule_is_valid() -> None:
    profiling_config = config.Profiling().torch

    profiling.validate_profile_schedule(
        profile_freq=profiling_config.profile_freq,
        warmup=profiling_config.profile_warmup,
        active=profiling_config.profile_active,
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_profiling_instances_and_sections_do_not_share_target_ranks() -> None:
    first = config.Profiling()
    second = config.Profiling()
    first.torch.target_ranks.append(8)

    assert second.torch.target_ranks == list(range(8))
    assert first.nsys.target_ranks == list(range(8))


@pytest.mark.L0
@pytest.mark.parametrize(
    ("target_ranks", "rank", "frequency"), [([0], 0, 64), (list(range(128)), 127, 15), ([0], 1, 8)]
)
def test_torch_profile_schedule_and_trace_ranks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, target_ranks: list[int], rank: int, frequency: int
) -> None:
    training_config = config.Config(
        model=config.LazyDict({}),
        optimizer=config.LazyDict({}),
        scheduler=config.LazyDict({}),
        dataloader_train=None,
        dataloader_val=None,
        job=config.JobConfig(project="test", group="profiling", name="torch"),
    )
    settings = training_config.trainer.profiling.torch
    settings.enabled = True
    settings.profile_freq = frequency
    settings.target_ranks = target_ranks
    settings.record_shape = True
    settings.with_stack = True
    training_config.trainer.profiling.gpu_memory.profile_freq = 2
    training_config.trainer.profiling.gpu_memory.target_ranks = [1]
    monkeypatch.setenv("IMAGINAIRE_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(profiling.distributed, "get_rank", lambda: rank)
    torch_profiler = MagicMock()
    torch_profiler.__enter__.return_value = torch_profiler
    profile_factory = Mock(return_value=torch_profiler)
    monkeypatch.setattr(profiling.torch.profiler, "profile", profile_factory)

    with profiling.maybe_enable_profiling(training_config) as profiler:
        assert profiler is torch_profiler
        schedule = profile_factory.call_args.kwargs["schedule"]
        assert profile_factory.call_args.kwargs["record_shapes"] is True
        assert profile_factory.call_args.kwargs["with_stack"] is True
        recorded_steps = [
            step + 1 for step in range(2 * frequency) if schedule(step) == torch.profiler.ProfilerAction.RECORD_AND_SAVE
        ]
        assert recorded_steps == [frequency, 2 * frequency]
        profiler.step_num = frequency
        profile_factory.call_args.kwargs["on_trace_ready"](profiler)

    if rank in target_ranks:
        torch_profiler.export_chrome_trace.assert_called_once_with(
            f"{training_config.job.path_local}/torch_trace/iteration_{frequency}/rank{rank}_trace.json.gz"
        )
    else:
        torch_profiler.export_chrome_trace.assert_not_called()


@pytest.mark.L0
@pytest.mark.parametrize(("enabled", "rank"), [(False, 0), (True, 1)])
def test_cpu_memory_profiling_skips_disabled_and_non_target_ranks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool, rank: int
) -> None:
    training_config = config.Config(
        model=config.LazyDict({}),
        optimizer=config.LazyDict({}),
        scheduler=config.LazyDict({}),
        dataloader_train=None,
        dataloader_val=None,
    )
    training_config.trainer.profiling.cpu_memory.enabled = enabled
    training_config.trainer.profiling.cpu_memory.target_ranks = [0]
    monkeypatch.setenv("IMAGINAIRE_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(profiling.distributed, "get_rank", lambda: rank)

    with profiling.maybe_enable_cpu_memory_profiling(training_config) as profiler:
        assert profiler is None

    assert not list(tmp_path.iterdir())


@pytest.mark.L0
@pytest.mark.CPU
def test_cpu_memory_uses_its_own_ranks_and_sample_interval(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    training_config = config.Config(
        model=config.LazyDict({}),
        optimizer=config.LazyDict({}),
        scheduler=config.LazyDict({}),
        dataloader_train=None,
        dataloader_val=None,
        job=config.JobConfig(project="test", group="profiling", name="cpu"),
    )
    settings = training_config.trainer.profiling
    settings.cpu_memory.enabled = True
    settings.cpu_memory.target_ranks = [3]
    settings.cpu_memory.sample_interval = 0.25
    settings.torch.target_ranks = [0]
    settings.torch.profile_freq = 15
    monkeypatch.setenv("IMAGINAIRE_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(profiling.distributed, "get_rank", lambda: 3)
    cpu_profiler = MagicMock()
    cpu_profiler.__enter__.return_value = cpu_profiler
    factory = Mock(return_value=cpu_profiler)
    monkeypatch.setattr(profiling, "profile_cpu_memory", factory)

    with profiling.maybe_enable_cpu_memory_profiling(training_config, global_step=7) as profiler:
        assert profiler is cpu_profiler

    factory.assert_called_once_with(
        f"{training_config.job.path_local}/cpu_memory", rank=3, global_step=7, sample_interval=0.25
    )


def _make_nsys_config(
    *,
    start_step: int,
    num_steps: int,
    target_ranks: list[int] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        trainer=SimpleNamespace(
            profiling=SimpleNamespace(
                nsys=config.NsysProfilerConfig(
                    enabled=True,
                    start_step=start_step,
                    num_steps=num_steps,
                    target_ranks=[0] if target_ranks is None else target_ranks,
                ),
                torch=config.TorchProfilerConfig(profile_freq=1000, target_ranks=[1]),
            )
        )
    )


@pytest.mark.L0
def test_nsys_first_step_starts_on_context_entry_and_stops_after_capture_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _make_nsys_config(start_step=1, num_steps=5)
    cudart = Mock()
    monkeypatch.setattr(profiling.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(profiling.torch.cuda, "cudart", lambda: cudart)

    with profiling.maybe_enable_nsys_profiling(config, global_step=0) as profiler:
        assert profiler is not None
        cudart.cudaProfilerStart.assert_called_once_with()
        for _ in range(4):
            profiler.step()
        cudart.cudaProfilerStop.assert_not_called()
        profiler.step()
        cudart.cudaProfilerStop.assert_called_once_with()
        for _ in range(10):
            profiler.step()

    cudart.cudaProfilerStart.assert_called_once_with()
    cudart.cudaProfilerStop.assert_called_once_with()


@pytest.mark.L0
def test_nsys_delayed_start_and_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _make_nsys_config(start_step=3, num_steps=4)
    cudart = Mock()
    monkeypatch.setattr(profiling.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(profiling.torch.cuda, "cudart", lambda: cudart)

    with profiling.maybe_enable_nsys_profiling(config, global_step=0) as profiler:
        assert profiler is not None
        cudart.cudaProfilerStart.assert_not_called()
        profiler.step()
        cudart.cudaProfilerStart.assert_not_called()
        profiler.step()
        cudart.cudaProfilerStart.assert_called_once_with()
        for _ in range(3):
            profiler.step()
        cudart.cudaProfilerStop.assert_not_called()
        profiler.step()
        cudart.cudaProfilerStop.assert_called_once_with()


@pytest.mark.L0
def test_nsys_non_target_rank_does_not_call_cuda_profiler(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _make_nsys_config(start_step=1, num_steps=5)
    cudart = Mock()
    monkeypatch.setattr(profiling.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(profiling.torch.cuda, "cudart", lambda: cudart)

    with profiling.maybe_enable_nsys_profiling(config, global_step=0) as profiler:
        assert profiler is not None
        for _ in range(6):
            profiler.step()
    cudart.cudaProfilerStart.assert_not_called()
    cudart.cudaProfilerStop.assert_not_called()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("start_step", "num_steps"), [(0, 1), (1, 0)])
def test_nsys_requires_positive_window(monkeypatch: pytest.MonkeyPatch, start_step: int, num_steps: int) -> None:
    config = _make_nsys_config(start_step=start_step, num_steps=num_steps)
    monkeypatch.setattr(profiling.distributed, "get_rank", lambda: 0)
    with pytest.raises(ValueError, match="must be positive"):
        with profiling.maybe_enable_nsys_profiling(config):
            pytest.fail("Invalid capture windows must fail before entering the context")


def _make_memory_snapshot_config(
    *,
    path_local: str,
    profile_freq: int = 100,
    target_ranks: list[int] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        trainer=SimpleNamespace(
            profiling=SimpleNamespace(
                gpu_memory=config.GpuMemoryProfilerConfig(
                    enabled=True,
                    profile_freq=profile_freq,
                    target_ranks=[0] if target_ranks is None else target_ranks,
                ),
                torch=config.TorchProfilerConfig(profile_freq=1000, target_ranks=[1]),
            )
        ),
        job=SimpleNamespace(path_local=path_local),
    )


def _stub_memory_snapshot_io(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Stub the allocator hooks and the snapshot writer so this runs on a CPU-only box.

    Returns the ``easy_io.dump`` mock, which stands in for the written pickle.
    """
    dump = Mock()
    monkeypatch.setattr(profiling.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(profiling.torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(profiling.torch.cuda.memory, "_record_memory_history", Mock())
    monkeypatch.setattr(profiling.torch.cuda.memory, "_snapshot", lambda: {"segments": []})
    # RF-056 sync 4 lane B (SYNC4-B-VTC): the framework profiler imports its storage backend inside the snapshot
    # branch (RF-030), so the stub targets the shared easy_io object instead of a module-level binding.
    monkeypatch.setattr(easy_io, "dump", dump)
    return dump


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("target_ranks", [[0], [1]])
def test_memory_snapshot_uses_its_own_cadence_and_ranks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, target_ranks: list[int]
) -> None:
    dump = _stub_memory_snapshot_io(monkeypatch)
    config = _make_memory_snapshot_config(path_local=str(tmp_path), profile_freq=3, target_ranks=target_ranks)

    with profiling.maybe_enable_memory_snapshot(config, global_step=1) as profiler:
        assert profiler is not None
        profiler.step()
        dump.assert_not_called()
        profiler.step()

    if 0 in target_ranks:
        dump.assert_called_once()
        assert dump.call_args.args[1].endswith("iteration_3/rank0_memory_snapshot.pickle")
    else:
        dump.assert_not_called()


@pytest.mark.L0
def test_memory_snapshot_dumps_on_oom_and_still_fails_the_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The exit dump is a side effect of an OOM, not a handler for it.

    The context manager wraps the whole train loop, so suppressing the OOM here would return from
    ``trainer.train()`` normally and exit the process 0 — a truncated run reported as a successful
    one, with nothing for a launcher to resubmit.
    """
    dump = _stub_memory_snapshot_io(monkeypatch)
    config = _make_memory_snapshot_config(path_local=str(tmp_path))
    oom = torch.cuda.OutOfMemoryError("CUDA out of memory")

    with pytest.raises(torch.cuda.OutOfMemoryError) as excinfo:
        with profiling.maybe_enable_memory_snapshot(config, global_step=7) as profiler:
            assert profiler is not None
            raise oom

    # The original error, not a wrapper, so the traceback still points at the failed allocation.
    assert excinfo.value is oom
    dump.assert_called_once()
    assert dump.call_args.args[1].endswith("iteration_7_exit/rank0_memory_snapshot.pickle")


@pytest.mark.L0
def test_memory_snapshot_failure_does_not_replace_the_oom(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A failed dump must not become the reported cause of death.

    Snapshotting an allocator that just ran out can OOM again, and the write can fail on its own;
    either way the process has to die of the original allocation failure.
    """
    dump = _stub_memory_snapshot_io(monkeypatch)
    dump.side_effect = OSError("No space left on device")
    config = _make_memory_snapshot_config(path_local=str(tmp_path))
    oom = torch.cuda.OutOfMemoryError("CUDA out of memory")

    with pytest.raises(torch.cuda.OutOfMemoryError) as excinfo:
        with profiling.maybe_enable_memory_snapshot(config, global_step=2):
            raise oom

    assert excinfo.value is oom
    dump.assert_called_once()


@pytest.mark.L0
def test_memory_snapshot_leaves_non_oom_failures_untouched(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dump = _stub_memory_snapshot_io(monkeypatch)
    config = _make_memory_snapshot_config(path_local=str(tmp_path))

    with pytest.raises(RuntimeError, match="unrelated"):
        with profiling.maybe_enable_memory_snapshot(config, global_step=1):
            raise RuntimeError("unrelated")

    dump.assert_not_called()

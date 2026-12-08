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

import contextlib
import os
import time
from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch

from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.profiling.allocator_stats import AllocatorStats
from cosmos_framework.runtime.profiling.cpu_memory_profiler import (
    CpuMemoryProfiler,
    profile_cpu_memory,
)

if TYPE_CHECKING:
    from cosmos_framework.configs.base.config import Config

# (qsh 2024-11-23)  credits
# https://github.com/pytorch/torchtitan/blob/main/torchtitan/profiling.py

# how much memory allocation/free ops to record in memory snapshots
MEMORY_SNAPSHOT_MAX_ENTRIES = 200_000


@contextlib.contextmanager
def maybe_enable_allocator_stats(config: "Config") -> Iterator[AllocatorStats | None]:
    """Record every training step on every rank, independently of trace schedules."""
    settings = config.trainer.profiling.gpu_allocator
    if not settings.enabled:
        yield None
        return
    if not torch.cuda.is_available():
        log.warning("Allocator statistics require CUDA; skipping recording")
        yield None
        return
    try:
        profiler = AllocatorStats(
            config.job.path_local,
            rank=distributed.get_rank(),
            flush_interval=settings.flush_interval,
            wandb_interval=config.trainer.logging_iter,
        )
    except OSError as error:
        log.warning(f"Could not open allocator statistics output: {error}", rank0_only=False)
        yield None
        return
    log.info(f"Allocator statistics will be saved at {profiler.output_path}", rank0_only=False)
    try:
        yield profiler
    finally:
        profiler.close()


def validate_profile_schedule(*, profile_freq: int, warmup: int, active: int) -> None:
    if active <= 0:
        raise ValueError("profile_active must be positive")
    if warmup < 0:
        raise ValueError("profile_warmup must be non-negative")
    if profile_freq < warmup + active:
        raise ValueError("profile_freq must be greater than or equal to profile_warmup + profile_active")


@contextlib.contextmanager
def maybe_enable_cpu_memory_profiling(config: "Config", *, global_step: int = 0) -> Iterator[CpuMemoryProfiler | None]:
    """Sample process RAM continuously, including dataloader workers created inside the context.

    This reports process memory, not allocation stacks. Model/checkpoint initialization before
    the training profiler contexts is excluded. Only ``target_ranks`` and their descendants
    are observed; a rank-zero recording does not describe the entire node.
    """
    settings = config.trainer.profiling.cpu_memory
    if not settings.enabled:
        yield None
        return
    rank = distributed.get_rank()
    if rank not in settings.target_ranks:
        yield None
        return

    with profile_cpu_memory(
        os.path.join(config.job.path_local, "cpu_memory"),
        rank=rank,
        global_step=global_step,
        sample_interval=settings.sample_interval,
    ) as profiler:
        log.info(f"CPU process memory samples will be saved at {profiler.output_path}", rank0_only=False)
        yield profiler


@contextlib.contextmanager
def maybe_enable_profiling(config, *, global_step: int = 0):
    # get user defined profiler settings
    settings = config.trainer.profiling.torch
    profile_freq = settings.profile_freq
    target_ranks = settings.target_ranks

    if settings.enabled:
        trace_dir = os.path.join(config.job.path_local, "torch_trace")
        if distributed.get_rank() == 0:
            os.makedirs(trace_dir, exist_ok=True)

        rank = distributed.get_rank()

        def trace_handler(prof):
            curr_trace_dir_name = "iteration_" + str(prof.step_num)
            curr_trace_dir = os.path.join(trace_dir, curr_trace_dir_name)
            if not os.path.exists(curr_trace_dir):
                os.makedirs(curr_trace_dir, exist_ok=True)

            log.info(f"Dumping traces at step {prof.step_num}")
            begin = time.monotonic()
            if rank in target_ranks:
                prof.export_chrome_trace(f"{curr_trace_dir}/rank{rank}_trace.json.gz")
            log.info(f"Finished dumping traces in {time.monotonic() - begin:.2f} seconds")

        log.info(f"Profiling active. Traces will be saved at {trace_dir}")

        if not os.path.exists(trace_dir):
            os.makedirs(trace_dir, exist_ok=True)

        warmup = settings.profile_warmup
        active = settings.profile_active
        validate_profile_schedule(profile_freq=profile_freq, warmup=warmup, active=active)
        wait = profile_freq - (active + warmup)

        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active),
            on_trace_ready=trace_handler,
            record_shapes=settings.record_shape,
            profile_memory=settings.profile_memory,
            with_stack=settings.with_stack,
            with_modules=settings.with_modules,
        ) as torch_profiler:
            torch_profiler.step_num = global_step
            yield torch_profiler
    else:
        torch_profiler = contextlib.nullcontext()
        yield None


@contextlib.contextmanager
def maybe_enable_memory_snapshot(config, *, global_step: int = 0):
    settings = config.trainer.profiling.gpu_memory
    if settings.enabled:
        snapshot_dir = os.path.join(config.job.path_local, "memory_snapshot")
        if distributed.get_rank() == 0:
            os.makedirs(snapshot_dir, exist_ok=True)

        rank = torch.distributed.get_rank()

        class MemoryProfiler:
            def __init__(self, step_num: int, freq: int):
                torch.cuda.memory._record_memory_history(max_entries=MEMORY_SNAPSHOT_MAX_ENTRIES)
                # when resume training, we start from the last step
                self.step_num = step_num
                self.freq = freq

            def step(self, exit_ctx: bool = False):
                self.step_num += 1
                if not exit_ctx and self.step_num % self.freq != 0:
                    return
                if not exit_ctx:
                    curr_step = self.step_num
                    dir_name = f"iteration_{curr_step}"
                else:
                    # dump as iteration_0_exit if OOM at iter 1
                    curr_step = self.step_num - 1
                    dir_name = f"iteration_{curr_step}_exit"
                curr_snapshot_dir = os.path.join(snapshot_dir, dir_name)
                if not os.path.exists(curr_snapshot_dir):
                    os.makedirs(curr_snapshot_dir, exist_ok=True)
                log.info(f"Dumping memory snapshot at step {curr_step}")
                begin = time.monotonic()

                if rank in settings.target_ranks:
                    # Storage backends are needed only when a snapshot is written.
                    from cosmos_framework.runtime.io import easy_io

                    easy_io.dump(
                        torch.cuda.memory._snapshot(),
                        f"{curr_snapshot_dir}/rank{rank}_memory_snapshot.pickle",
                    )
                log.info(f"Finished dumping memory snapshot in {time.monotonic() - begin:.2f} seconds")

        log.info(f"Memory profiler active. Snapshot will be saved at {snapshot_dir}")
        profiler = MemoryProfiler(global_step, settings.profile_freq)
        try:
            yield profiler
        except torch.cuda.OutOfMemoryError:
            # Dump what the allocator was holding when it ran out, then let the OOM keep going.
            # Swallowing it would end the train loop and return from trainer.train() normally, so
            # the process would exit 0 and a run truncated at iteration 3 would be indistinguishable
            # from one that reached max_iter — and a launcher configured to resubmit on failure
            # would see nothing to resubmit. Bare re-raise: the traceback stays pointed at the
            # allocation that failed rather than at this line.
            try:
                profiler.step(exit_ctx=True)
            except Exception:
                # The dump is best-effort, and a failed dump must not become the reported cause of
                # death: snapshotting an exhausted allocator can OOM again, and the write itself can
                # fail. Letting that surface would swap the exception callers see and point the
                # traceback at the serializer instead of the allocation. Logged on every rank, since
                # the rank that ran out of memory is usually not rank 0.
                log.exception("Failed to dump the exit memory snapshot", rank0_only=False)
            raise
    else:
        yield None


@contextlib.contextmanager
def maybe_enable_nsys_profiling(config, *, global_step: int = 0):
    """Context manager for Nsight Systems profiling via cudaProfilerStart/Stop.

    Usage: launch training with
        nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop python ...
    and set trainer.profiling.nsys.enabled=true.

    Captures ``num_steps`` consecutive training steps beginning at the one-based
    ``start_step``, on ``target_ranks``. A run resumed after ``start_step`` captures nothing.
    """
    settings = config.trainer.profiling.nsys
    if not settings.enabled:
        yield None
        return

    rank = distributed.get_rank()
    target_ranks = settings.target_ranks
    if settings.start_step <= 0 or settings.num_steps <= 0:
        raise ValueError("nsys.start_step and nsys.num_steps must be positive")

    start_iter = settings.start_step - 1
    end_iter = start_iter + settings.num_steps

    class NsysProfiler:
        def __init__(self, step_num: int):
            self.step_num = step_num
            self._profiling = False
            self._start_if_needed()

        def _start_if_needed(self) -> None:
            if rank not in target_ranks:
                return
            if self.step_num == start_iter and not self._profiling:
                log.info(
                    f"[Nsys] Starting CUDA profiler at iter {self.step_num} "
                    f"(capture steps: {settings.start_step}-{end_iter})"
                )
                torch.cuda.cudart().cudaProfilerStart()
                self._profiling = True

        def step(self) -> None:
            self.step_num += 1
            self._start_if_needed()
            if rank not in target_ranks:
                return
            if self.step_num == end_iter and self._profiling:
                torch.cuda.cudart().cudaProfilerStop()
                self._profiling = False
                log.info(f"[Nsys] Stopped CUDA profiler at iter {self.step_num}")

    log.info(f"[Nsys] Profiling enabled. Will capture steps {settings.start_step}-{end_iter} on ranks {target_ranks}")
    profiler = NsysProfiler(global_step)
    try:
        yield profiler
    finally:
        if profiler._profiling:
            torch.cuda.cudart().cudaProfilerStop()

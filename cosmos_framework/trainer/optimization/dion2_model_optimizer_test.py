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

"""Opt-in four-GPU, configuration-aligned DION2 optimizer smoke and trace harness.

The test is skipped unless ``--dion2-model-config`` is provided. It deliberately
uses synthetic gradients so a Cosmos3 model configuration can exercise every
optimizer-owned parameter without a model-specific batch builder. The supplied
configuration and overrides remain authoritative, including the optimizer type
and ``keys_to_select``.

Run from the repository root, adding model-specific overrides as needed::

    pytest cosmos_framework/trainer/optimization/dion2_model_optimizer_test.py \
        --L2 --GPU --dion2-model-config=<config.py> \
        --dion2-model-override=experiment=<experiment> \
        --dion2-model-override=optimizer.max_dion2_megabatch_width=2

    Capture the second optimizer step with both Torch Profiler and Nsight Systems::

    nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
        pytest cosmos_framework/trainer/optimization/dion2_model_optimizer_test.py \
        --L2 --GPU --dion2-model-config=<config.py> \
        --dion2-model-override=experiment=<experiment> \
        --dion2-model-override=optimizer.max_dion2_megabatch_width=2 \
        --dion2-trace-backend=both --dion2-trace-ranks=0,1,2,3

    Add source stacks, collapsed CPU/CUDA stack exports, memory events, and FLOPs::

        --dion2-trace-with-stack --dion2-trace-export-stacks=both \
        --dion2-trace-profile-memory --dion2-trace-with-flops
"""

import contextlib
import copy
import datetime
import json
import math
import os
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("transformer_engine")

from cosmos_framework.configs.base.config import load_config
from cosmos_framework.configs.core import instantiate
from cosmos_framework.parallelism.context import get_local_tensor_if_DTensor
from cosmos_framework.trainer.optimization.dion2_with_aux_adamw import Dion2WithAuxAdamW
from cosmos_framework.trainer.optimization.optimizer_factory import OptimizersContainer
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline as OmniMoTModel

WORLD_SIZE = 4


@dataclass(frozen=True)
class TorchTraceOptions:
    activities: str
    record_shapes: bool
    profile_memory: bool
    with_stack: bool
    with_flops: bool
    with_modules: bool
    export_stacks: str
    wait_steps: int
    warmup_steps: int
    active_steps: int


def _parse_trace_ranks(value: str) -> tuple[int, ...]:
    try:
        ranks = tuple(sorted({int(item.strip()) for item in value.split(",") if item.strip()}))
    except ValueError as error:
        raise pytest.UsageError(f"invalid --dion2-trace-ranks={value!r}") from error
    if not ranks or any(rank < 0 or rank >= WORLD_SIZE for rank in ranks):
        raise pytest.UsageError(f"--dion2-trace-ranks must contain ranks in [0, {WORLD_SIZE - 1}]")
    return ranks


def _set_synthetic_gradients(params: list[torch.nn.Parameter], step: int) -> None:
    with (
        torch.profiler.record_function("dion2.synthetic_gradients"),
        torch.cuda.nvtx.range("dion2.synthetic_gradients"),
    ):
        for idx, param in enumerate(params):
            value = float((idx % 17) + 1 + step) / 128.0
            param.grad = torch.full_like(param, value)  # same global/local shape and DTensor placement as param


def _install_trace_ranges(optimizer: Dion2WithAuxAdamW) -> dict[str, int]:
    phase_counts = {
        "dion2.megabatch.pre_ns": 0,
        "dion2.megabatch.forward": 0,
        "dion2.megabatch.ns": 0,
        "dion2.megabatch.reverse": 0,
        "dion2.megabatch.apply": 0,
    }

    def wrap(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def traced(*args: Any, **kwargs: Any) -> Any:
            with torch.profiler.record_function(name), torch.cuda.nvtx.range(name):
                return fn(*args, **kwargs)

        return traced

    run_dion2_phase = optimizer._run_dion2_phase

    def counted_phase(name: str, callback: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if name in phase_counts:
            phase_counts[name] += 1
        return run_dion2_phase(name, callback, *args, **kwargs)

    optimizer._step_dion2 = wrap("dion2.optimizer.dense", optimizer._step_dion2)
    optimizer._step_stacked_dion2 = wrap("dion2.optimizer.stacked", optimizer._step_stacked_dion2)
    optimizer._step_adamw = wrap("dion2.optimizer.adamw", optimizer._step_adamw)
    optimizer._run_dion2_phase = counted_phase
    return phase_counts


@contextlib.contextmanager
def _torch_trace(
    *, rank: int, enabled: bool, selected: bool, trace_dir: str, options: TorchTraceOptions
) -> Iterator[torch.profiler.profile | None]:
    if not enabled or not selected:
        yield None
        return

    output = Path(trace_dir)
    output.mkdir(parents=True, exist_ok=True)

    def export(profiler: torch.profiler.profile) -> None:
        profiler.export_chrome_trace(str(output / f"rank{rank}_trace.json.gz"))
        if options.export_stacks in {"cpu", "both"}:
            profiler.export_stacks(
                str(output / f"rank{rank}_cpu_stacks.txt"),
                metric="self_cpu_time_total",
            )
        if options.export_stacks in {"cuda", "both"}:
            profiler.export_stacks(
                str(output / f"rank{rank}_cuda_stacks.txt"),
                metric="self_cuda_time_total",
            )

    activities: list[torch.profiler.ProfilerActivity] = []
    if options.activities in {"cpu", "both"}:
        activities.append(torch.profiler.ProfilerActivity.CPU)
    if options.activities in {"cuda", "both"}:
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    with torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=options.wait_steps,
            warmup=options.warmup_steps,
            active=options.active_steps,
            repeat=1,
        ),
        on_trace_ready=export,
        record_shapes=options.record_shapes,
        profile_memory=options.profile_memory,
        with_stack=options.with_stack or options.export_stacks != "none",
        with_flops=options.with_flops,
        with_modules=options.with_modules,
    ) as profiler:
        yield profiler


def _state_tensors_are_finite(optimizer: Dion2WithAuxAdamW) -> bool:
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor):
                local = get_local_tensor_if_DTensor(value)  # same local shape as optimizer state value
                if not torch.isfinite(local).all():
                    return False
    for master in optimizer._param_to_master.values():
        local_master = get_local_tensor_if_DTensor(master)  # same local shape as master
        if not torch.isfinite(local_master).all():
            return False
    return True


def _checksum(params: list[torch.nn.Parameter]) -> torch.Tensor:  # returns [2]
    checksum = torch.zeros(2, device="cuda", dtype=torch.float64)  # [2]
    for param in params:
        local = get_local_tensor_if_DTensor(param)  # local parameter shard
        local_double = local.double()  # local parameter shard
        checksum[0].add_(local_double.sum())  # []
        checksum[1].add_(local_double.square().sum())  # []
    dist.all_reduce(checksum)
    return checksum  # [2]


def _optimizer_params(optimizer: Dion2WithAuxAdamW) -> list[torch.nn.Parameter]:
    return [param for group in optimizer.param_groups for param in group["params"]]


def _dense_group_inventory(optimizer: Dion2WithAuxAdamW) -> list[dict[str, object]]:
    groups: dict[tuple[tuple[int, ...], torch.dtype], int] = {}
    for param in optimizer.dion2_params:
        key = (tuple(param.shape), param.dtype)
        groups[key] = groups.get(key, 0) + 1
    inventory: list[dict[str, object]] = []
    for (shape, dtype), count in groups.items():
        natural_width = math.ceil(count / optimizer._world_size)
        effective_width = optimizer._dion2_group_megabatch_width(count)
        capacity = optimizer._world_size * effective_width
        inventory.append(
            {
                "shape": list(shape),
                "dtype": str(dtype),
                "parameters": count,
                "natural_megabatch_width": natural_width,
                "effective_megabatch_width": effective_width,
                "capacity": capacity,
                "rounds": math.ceil(count / capacity),
            }
        )
    return inventory


def _set_up_optimizer_test_tokenizers(model: OmniMoTModel) -> None:
    """Install config-derived tokenizer metadata without loading external artifacts.

    Tokenizers do not own any parameters optimized by this test. The network constructor
    only needs the vision tokenizer's compression factor; avoiding the real text, vision,
    and sound tokenizers keeps this optimizer smoke test independent of object-store and
    Hugging Face credentials.
    """
    text_tokenizer = SimpleNamespace(eos_token_id=0, pad_token_id=0)
    model.vlm_config = model.config.vlm_config
    model.vlm_processor = SimpleNamespace(tokenizer=text_tokenizer)
    model.vlm_tokenizer = text_tokenizer
    model.llm_special_tokens = {"eos_token_id": 0}
    model.tokenizer_vision_gen = SimpleNamespace(
        latent_ch=model.config.state_ch,
        temporal_compression_factor=model.config.tokenizer.temporal_compression_factor,
        spatial_compression_factor=model.config.tokenizer.spatial_compression_factor,
        is_causal=model.config.tokenizer.causal,
    )
    model.tokenizer_sound_gen = SimpleNamespace(latent_ch=model.config.sound_dim) if model.config.sound_gen else None


def _configured_optimizer_param_ids(model: Any, keys_to_select: tuple[str, ...]) -> set[int]:
    if not hasattr(model, "net"):
        raise AssertionError("DION2 configuration-aligned testing requires the standard model.net trainable subtree")
    return {
        id(param)
        for name, param in model.net.named_parameters()
        if param.requires_grad and (not keys_to_select or any(key in name for key in keys_to_select))
    }


def _build_model_and_optimizer(
    config_path: str, overrides: tuple[str, ...]
) -> tuple[Any, Dion2WithAuxAdamW, tuple[str, ...]]:
    config = load_config(config_path, ["--", *overrides])
    with patch.object(OmniMoTModel, "set_up_tokenizers", _set_up_optimizer_test_tokenizers):
        model = cast(Any, instantiate(config.model))
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"config.model instantiated {type(model)}, expected torch.nn.Module")
    model = model.cuda()
    keys_to_select = tuple(str(key) for key in config.optimizer.keys_to_select)
    expected_param_ids = _configured_optimizer_param_ids(model, keys_to_select)
    optimizer_container, _ = model.init_optimizer_scheduler(config.optimizer, config.scheduler)
    if not isinstance(optimizer_container, OptimizersContainer):
        raise TypeError(f"expected OptimizersContainer, got {type(optimizer_container)}")
    if len(optimizer_container.optimizers) != 1 or not isinstance(optimizer_container.optimizers[0], Dion2WithAuxAdamW):
        raise AssertionError("the supplied configuration must create exactly one Dion2WithAuxAdamW optimizer")
    optimizer = optimizer_container.optimizers[0]
    _assert_configured_ownership(model, optimizer, expected_param_ids)
    return model, optimizer, keys_to_select


def _assert_configured_ownership(
    model: Any,
    optimizer: Dion2WithAuxAdamW,
    expected_param_ids: set[int],
) -> None:
    optimizer_params = _optimizer_params(optimizer)
    actual = {id(param) for param in optimizer_params}
    assert len(actual) == len(optimizer_params), "a parameter appears in more than one optimizer group"
    assert actual == expected_param_ids, "optimizer ownership does not match the parameters selected by configuration"
    trainable_after_init = {id(param) for param in model.net.parameters() if param.requires_grad}
    assert trainable_after_init == expected_param_ids, (
        "optimizer initialization did not freeze exactly the unselected parameters"
    )

    buckets = optimizer.dion2_params + optimizer.stacked_dion2_params + optimizer.adamw_params
    bucket_ids = [id(param) for param in buckets]
    assert len(bucket_ids) == len(set(bucket_ids)), "a parameter appears in more than one DION2 update bucket"
    assert set(bucket_ids) == expected_param_ids, "DION2 update buckets do not match the configured parameter selection"


def _configured_model_worker(
    rank: int,
    world_size: int,
    rendezvous_uri: str,
    config_path: str,
    overrides: tuple[str, ...],
    steps: int,
    trace_backend: str,
    trace_ranks: tuple[int, ...],
    run_dir: str,
    torch_trace_options: TorchTraceOptions,
) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        init_method=rendezvous_uri,
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(minutes=10),
    )
    try:
        torch.manual_seed(1234)
        model, optimizer, keys_to_select = _build_model_and_optimizer(config_path, overrides)
        optimizer.dion2_profile_phases = trace_backend != "none"
        phase_counts = _install_trace_ranges(optimizer)
        params = _optimizer_params(optimizer)
        inventory = _dense_group_inventory(optimizer)
        expected_rounds = sum(int(group["rounds"]) for group in inventory)
        assert expected_rounds == len(optimizer._dion2_batches)

        output = Path(run_dir)
        if rank == 0:
            output.mkdir(parents=True, exist_ok=False)
        dist.barrier()

        counts = torch.tensor(  # [3]
            [len(optimizer.dion2_params), len(optimizer.stacked_dion2_params), len(optimizer.adamw_params)],
            device="cuda",
            dtype=torch.int64,
        )
        gathered_counts = [torch.zeros_like(counts) for _ in range(world_size)]  # [3] each
        dist.all_gather(gathered_counts, counts)
        assert all(torch.equal(counts, other) for other in gathered_counts)

        initial_checksum = _checksum(params)  # [2]
        saved_params: list[torch.Tensor] = []
        saved_state: dict[str, Any] | None = None
        uninterrupted_after_second: list[torch.Tensor] = []
        memory_metrics: dict[str, float | int] | None = None
        measured_phase_counts: dict[str, int] = {}
        torch_trace_enabled = trace_backend in {"torch", "both"}
        nsys_enabled = trace_backend in {"nsys", "both"} and rank in trace_ranks

        with _torch_trace(
            rank=rank,
            enabled=torch_trace_enabled,
            selected=rank in trace_ranks,
            trace_dir=run_dir,
            options=torch_trace_options,
        ) as profiler:
            for step in range(steps):
                if step == 1:
                    # Align the captured synthetic-gradient region across ranks.
                    # Without this barrier, profiler-step overhead can leave one
                    # rank hundreds of milliseconds behind the others, making
                    # NCCL kernels on the early ranks look artificially expensive.
                    dist.barrier()
                _set_synthetic_gradients(params, step)
                if step == 1:
                    torch.cuda.synchronize()
                    # Align entry into the measured optimizer step after every
                    # rank has finished materializing its synthetic gradients.
                    dist.barrier()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                capture_nsys = nsys_enabled and step == 1
                if capture_nsys:
                    torch.cuda.cudart().cudaProfilerStart()
                try:
                    with (
                        torch.profiler.record_function("dion2.optimizer.step"),
                        torch.cuda.nvtx.range("dion2.optimizer.step"),
                    ):
                        optimizer.step()
                finally:
                    if capture_nsys:
                        torch.cuda.cudart().cudaProfilerStop()
                if profiler is not None:
                    profiler.step()
                if step == 1:
                    torch.cuda.synchronize()
                    free_memory, reported_total = torch.cuda.mem_get_info()
                    total_memory = torch.cuda.get_device_properties(rank).total_memory
                    peak_reserved = torch.cuda.max_memory_reserved()
                    reserved_headroom = (total_memory - peak_reserved) / total_memory
                    free_headroom = free_memory / reported_total
                    memory_metrics = {
                        "rank": rank,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "peak_reserved_bytes": peak_reserved,
                        "total_memory_bytes": total_memory,
                        "post_step_free_bytes": free_memory,
                        "post_step_reported_total_bytes": reported_total,
                        "reserved_headroom": reserved_headroom,
                        "post_step_free_headroom": free_headroom,
                        "effective_headroom": min(reserved_headroom, free_headroom),
                    }
                assert _state_tensors_are_finite(optimizer)
                if step == 0:
                    saved_params = [param.detach().clone() for param in params]  # same shapes/placements as params
                    saved_state = copy.deepcopy(optimizer.state_dict())
                elif step == 1:
                    uninterrupted_after_second = [
                        param.detach().clone() for param in params
                    ]  # same shapes/placements as params

        measured_phase_counts = dict(phase_counts)
        expected_phase_calls = expected_rounds * steps
        assert all(count == expected_phase_calls for count in measured_phase_counts.values())

        final_checksum = _checksum(params)  # [2]
        assert not torch.equal(final_checksum, initial_checksum)
        assert saved_state is not None and saved_params and uninterrupted_after_second
        assert memory_metrics is not None

        with torch.no_grad():
            for param, saved_param in zip(params, saved_params):
                param.copy_(saved_param)
        optimizer.load_state_dict(copy.deepcopy(saved_state))
        _set_synthetic_gradients(params, 1)
        optimizer.step()
        for actual, expected in zip(params, uninterrupted_after_second):
            # Master weights are rebuilt from restored BF16 params rather than
            # checkpointed, so resume parity is expected at BF16 precision.
            torch.testing.assert_close(actual, expected, rtol=1.5e-2, atol=1.5e-2)
        assert _state_tensors_are_finite(optimizer)

        gathered_memory: list[dict[str, float | int] | None] = [None] * world_size
        dist.all_gather_object(gathered_memory, memory_metrics)
        assert all(item is not None and float(item["effective_headroom"]) >= 0.10 for item in gathered_memory)
        if rank == 0:
            manifest = {
                "config_path": config_path,
                "overrides": list(overrides),
                "keys_to_select": list(keys_to_select),
                "world_size": world_size,
                "max_dion2_megabatch_width": optimizer.max_dion2_megabatch_width,
                "dense_group_inventory": inventory,
                "expected_redistribution_rounds": expected_rounds,
                "measured_phase_counts": measured_phase_counts,
                "initial_checksum": initial_checksum.cpu().tolist(),
                "final_checksum": final_checksum.cpu().tolist(),
                "memory_by_rank": gathered_memory,
                "trace_files": sorted(path.name for path in output.glob("rank*")),
            }
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    finally:
        dist.destroy_process_group()


@pytest.mark.L2
@pytest.mark.GPU
def test_dion2_configured_model_optimizer_smoke(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    config_path = request.config.getoption("--dion2-model-config")
    if config_path is None:
        pytest.skip("provide --dion2-model-config to run the opt-in configuration-aligned DION2 test")
    if not torch.cuda.is_available() or torch.cuda.device_count() < WORLD_SIZE:
        pytest.skip("requires at least four CUDA devices")

    steps = int(request.config.getoption("--dion2-model-steps"))
    if steps < 2:
        raise pytest.UsageError("--dion2-model-steps must be at least 2")
    overrides = tuple(request.config.getoption("--dion2-model-override"))
    trace_backend = str(request.config.getoption("--dion2-trace-backend"))
    trace_ranks = _parse_trace_ranks(str(request.config.getoption("--dion2-trace-ranks")))
    torch_trace_options = TorchTraceOptions(
        activities=str(request.config.getoption("--dion2-trace-activities")),
        record_shapes=bool(request.config.getoption("--dion2-trace-record-shapes")),
        profile_memory=bool(request.config.getoption("--dion2-trace-profile-memory")),
        with_stack=bool(request.config.getoption("--dion2-trace-with-stack")),
        with_flops=bool(request.config.getoption("--dion2-trace-with-flops")),
        with_modules=bool(request.config.getoption("--dion2-trace-with-modules")),
        export_stacks=str(request.config.getoption("--dion2-trace-export-stacks")),
        wait_steps=int(request.config.getoption("--dion2-trace-wait-steps")),
        warmup_steps=int(request.config.getoption("--dion2-trace-warmup-steps")),
        active_steps=int(request.config.getoption("--dion2-trace-active-steps")),
    )
    schedule_steps = (
        torch_trace_options.wait_steps + torch_trace_options.warmup_steps + torch_trace_options.active_steps
    )
    if trace_backend in {"torch", "both"}:
        if min(torch_trace_options.wait_steps, torch_trace_options.warmup_steps) < 0:
            raise pytest.UsageError("DION2 Torch Profiler wait/warmup steps must be non-negative")
        if torch_trace_options.active_steps < 1:
            raise pytest.UsageError("--dion2-trace-active-steps must be at least 1")
        if schedule_steps > steps:
            raise pytest.UsageError(
                f"DION2 Torch Profiler schedule needs {schedule_steps} model steps, but --dion2-model-steps={steps}"
            )
        stack_capture = torch_trace_options.with_stack or torch_trace_options.export_stacks != "none"
        if stack_capture and torch_trace_options.activities == "cuda":
            raise pytest.UsageError("DION2 Torch Profiler stack capture requires CPU or both activities")
        if torch_trace_options.export_stacks in {"cuda", "both"} and torch_trace_options.activities == "cpu":
            raise pytest.UsageError("CUDA stack export requires CUDA or both profiler activities")
    requested_trace_dir = request.config.getoption("--dion2-trace-dir")
    trace_root = str(requested_trace_dir or tmp_path / "dion2_optimizer_traces")
    if requested_trace_dir is None and trace_backend != "none":
        # Keep a discoverable copy outside pytest's ephemeral tmp tree for manual profiling runs.
        trace_root = tempfile.mkdtemp(prefix="dion2_optimizer_traces_")

    materialized = load_config(str(config_path), ["--", *overrides])
    experiment = str(materialized.job.name)
    width = int(materialized.optimizer.max_dion2_megabatch_width)
    run_id = f"{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{os.getpid()}"
    run_dir = str(Path(trace_root) / experiment / f"max_width{width}" / run_id)
    print(f"DION2 artifacts will be written to {run_dir}")

    mp.spawn(
        _configured_model_worker,
        args=(
            WORLD_SIZE,
            (tmp_path / "model_optimizer_rendezvous").as_uri(),
            str(config_path),
            overrides,
            steps,
            trace_backend,
            trace_ranks,
            run_dir,
            torch_trace_options,
        ),
        nprocs=WORLD_SIZE,
        join=True,
    )

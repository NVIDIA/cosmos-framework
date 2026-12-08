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

"""Unit tests of ``sampling_batches`` and the batched-CFG equivalence of ``generate_latents``.

The helpers were lifted out of ``MoTPipelineExecutor.generate_latents`` (RF-031-b); their
behaviour is pinned here directly. The batched-CFG path is compared bit-exactly with the
sequential CFG path through the executor, using the per-sample fake denoiser of the
generate_latents regression module (the module-level fake couples the samples of a pack).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.generation.diffusion.solvers.fixed_step import FixedStepSampler
from cosmos_framework.runtime.manifests.mot_inference import build_mot_inference_executor
from cosmos_framework.trainer.pipelines.mot.config import FixedStepSamplerConfig
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
from cosmos_framework.trainer.pipelines.mot.generate_latents_regression_test import (
    COMMON,
    GEOMETRY,
    GEOMETRY_PROMPTS,
    GEOMETRY_SEEDS,
    T2I_REQUEST,
    _forward_count,
    _PerSampleDenoiser,
    _sample,
    _snapshot,
    _TextTokenizer,
    _VideoTokenizer,
)
from cosmos_framework.trainer.pipelines.mot.sampling_batches import (
    BatchGeometry,
    ShardGroup,
    aligned_steps_for,
    batch_geometry,
    doubled_context,
    pad_solver_calls,
    per_sample,
    split_doubled,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# Published Super 4Step distilled schedule (excluding the terminal 0.0 the solver appends).
SUPER_4STEP_T_LIST = [1.0, 0.9375, 0.8333333333333334, 0.625]
SCALAR_GEOMETRY: dict[str, Any] = dict(height=32, width=32, num_frames=5, fps=24.0)


# ---- per-sample geometry ----


def test_batch_geometry_broadcasts_scalars_and_keeps_per_prompt_lists() -> None:
    assert batch_geometry(2, **SCALAR_GEOMETRY) == BatchGeometry([32, 32], [32, 32], [5, 5], [24.0, 24.0], False)
    listed = batch_geometry(2, **GEOMETRY)
    assert listed == BatchGeometry([32, 32], [32, 48], [5, 9], [24.0, 16.0], is_image_batch=False)
    assert batch_geometry(2, **(SCALAR_GEOMETRY | {"num_frames": [1, 1]})).is_image_batch is True
    assert batch_geometry(2, **(SCALAR_GEOMETRY | {"num_frames": 1})).is_image_batch is True
    # Tuples count as per-prompt sequences; strings never do.
    assert per_sample((3, 4), "height", 2) == [3, 4] and per_sample("x", "name", 2) == ["x", "x"]
    fps = listed.fps_tensor(device=torch.device("cpu"), dtype=torch.bfloat16)
    assert torch.equal(fps, torch.tensor([24.0, 16.0], dtype=torch.bfloat16)) and fps.device.type == "cpu"


def test_batch_geometry_rejects_wrong_lengths_and_mixed_batches() -> None:
    for name in ("height", "width", "num_frames", "fps"):
        for wrong in ([32], [32, 32, 32]):
            with pytest.raises(ValueError, match=rf"^{name} must be one value or one per prompt\.$"):
                batch_geometry(2, **(SCALAR_GEOMETRY | {name: wrong}))
    with pytest.raises(ValueError, match=r"^A batch must not mix single-frame \(image\) and video samples\.$"):
        batch_geometry(2, **(SCALAR_GEOMETRY | {"num_frames": [1, 5]}))
    # A one-prompt batch accepts the one-entry list form.
    assert batch_geometry(1, height=[32], width=[32], num_frames=[1], fps=[24.0]).frame_counts == [1]


# ---- shard-group reductions ----


def test_shard_group_without_a_group_returns_the_local_values() -> None:
    local = ShardGroup.of(False, None, torch.device("cpu"))
    assert local.group is None
    assert local.any(True) is True and local.any(False) is False and local.max(4) == 4
    # A mesh without a shard dimension yields no group even inside an initialised process group.
    dims = SimpleNamespace(dp_shard_enabled=False, dp_shard_mesh=None)
    assert ShardGroup.of(True, dims, torch.device("cpu")).group is None  # type: ignore[arg-type]


def test_shard_group_reductions_are_the_original_collectives(monkeypatch: pytest.MonkeyPatch) -> None:
    """``any`` is one uint8 MAX and ``max`` one int32 MAX on the shard group, looked up once at construction."""
    sentinel = object()
    dims = SimpleNamespace(dp_shard_enabled=True, dp_shard_mesh=SimpleNamespace(get_group=lambda: sentinel))
    calls: list[tuple[str, str, Any, list[int]]] = []

    def fake_all_reduce(tensor: torch.Tensor, op: Any = None, group: Any = None, async_op: bool = False) -> None:
        label = "MAX" if op == torch.distributed.ReduceOp.MAX else str(op)
        calls.append((str(tensor.dtype), label, group, tensor.tolist()))
        tensor.fill_(7)  # a peer's larger value

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    shard_group = ShardGroup.of(True, dims, torch.device("cpu"))  # type: ignore[arg-type]
    assert shard_group.group is sentinel
    assert shard_group.any(False) is True and shard_group.max(2) == 7
    assert calls == [("torch.uint8", "MAX", sentinel, [0]), ("torch.int32", "MAX", sentinel, [2])]


# ---- batched CFG context ----


def _plan(frames: list[int]) -> SequencePlan:
    return SequencePlan(
        has_text=True, has_vision=True, condition_frame_indexes_vision=frames, share_vision_temporal_positions=False
    )


def test_doubled_context_puts_the_conditional_samples_first() -> None:
    plans = [_plan([]), _plan([0])]
    clean = [torch.zeros(1, 2, 1, 2, 2), torch.ones(1, 2, 2, 2, 3)]
    data = GenerationDataClean(
        batch_size=2, is_image_batch=False, x0_tokens_vision=clean, fps_vision=torch.tensor([24.0, 16.0])
    )
    plans_doubled, doubled = doubled_context(plans, data)
    assert [plan is source for plan, source in zip(plans_doubled, plans + plans, strict=True)] == [True] * 4
    assert doubled.batch_size == 4 and doubled.is_image_batch is False
    assert doubled.x0_tokens_vision is not None and doubled.fps_vision is not None
    assert [item is source for item, source in zip(doubled.x0_tokens_vision, clean + clean, strict=True)] == [True] * 4
    assert torch.equal(doubled.fps_vision, torch.tensor([24.0, 16.0, 24.0, 16.0]))
    assert doubled.num_vision_items_per_sample is None and doubled.num_views_per_vision_item is None
    editing = dataclasses.replace(data, num_vision_items_per_sample=[2, 1])
    assert doubled_context(plans, editing)[1].num_vision_items_per_sample == [2, 1, 2, 1]
    # The single-branch context is left untouched.
    assert data.batch_size == 2 and len(clean) == 2 and len(plans) == 2


def test_split_doubled_returns_the_conditional_then_the_unconditional_items() -> None:
    items = [torch.full((3,), float(index)) for index in range(6)]
    conditional, unconditional = split_doubled(items, 3)
    assert [item is source for item, source in zip(conditional, items[:3], strict=True)] == [True] * 3
    assert [item is source for item, source in zip(unconditional, items[3:], strict=True)] == [True] * 3


# ---- solver-call alignment ----


def test_aligned_steps_for_is_num_steps_without_a_fixed_step_schedule() -> None:
    assert aligned_steps_for(35, None) == 35 and aligned_steps_for(4, None) == 4


@pytest.mark.parametrize(
    "t_list",
    [SUPER_4STEP_T_LIST, [*SUPER_4STEP_T_LIST, 0.0], [0.8, 0.4], [0.8, 0.4, 0.0], [1.0]],
    ids=["super4_without_terminal", "super4_with_terminal", "two_without_terminal", "two_with_terminal", "one_step"],
)
def test_aligned_steps_for_counts_the_fixed_step_solver_calls(t_list: list[float]) -> None:
    """The count follows the solver's own normalised list, so a config without the terminal 0.0 counts len(t_list)."""
    config = FixedStepSamplerConfig(t_list=list(t_list), sample_type="sde")
    solver = FixedStepSampler(t_list=list(t_list))
    aligned = aligned_steps_for(35, config)
    assert aligned == len(solver.t_list) - 1 == len([value for value in t_list if value != 0.0])
    assert config.t_list == t_list  # the configured list is not modified
    calls: list[float] = []

    def velocity_fn(latent: list[torch.Tensor], timestep: torch.Tensor) -> list[torch.Tensor]:
        calls.append(float(timestep))
        return [torch.zeros_like(value) for value in latent]

    solver(velocity_fn, [torch.zeros(4)], seed=[0])
    assert len(calls) == aligned


def test_pad_solver_calls_issues_the_extra_calls_at_the_first_timestep() -> None:
    calls: list[tuple[bool, bool]] = []
    results = [torch.zeros(3)]
    first = torch.tensor([[999.0]])

    def velocity_fn(noise: list[torch.Tensor], timestep: torch.Tensor) -> list[torch.Tensor]:
        calls.append((noise is results, timestep is first))
        return noise

    pad_solver_calls(velocity_fn, results, first, 2)
    assert calls == [(True, True)] * 2
    pad_solver_calls(velocity_fn, results, None, 0)  # nothing to pad: no call, no assertion
    assert len(calls) == 2
    with pytest.raises(AssertionError):
        pad_solver_calls(velocity_fn, results, None, 1)


# ---- batched CFG equals sequential CFG through the executor (F6) ----


def _per_sample_executor(path: Path) -> MoTPipelineExecutor:
    return build_mot_inference_executor(_PerSampleDenoiser(), _VideoTokenizer(), _TextTokenizer(), _snapshot(path))


@pytest.mark.parametrize("geometry", [GEOMETRY, GEOMETRY | {"num_frames": [1, 1]}], ids=["video", "image"])
@pytest.mark.parametrize("option", ["guided", "normalize_cfg", "guidance_interval"])
def test_batched_cfg_equals_sequential_cfg_bit_exactly(tmp_path: Path, geometry: dict[str, Any], option: str) -> None:
    """``use_batched_cfg=True`` returns the bytes of the sequential two-forward CFG path for every sample."""
    executor = _per_sample_executor(tmp_path)
    steps = COMMON["num_steps"]
    options: dict[str, Any] = dict(num_steps=steps, guidance=COMMON["guidance"])
    guided_steps = steps
    if option == "normalize_cfg":
        options["normalize_cfg"] = True
    elif option == "guidance_interval":
        _sample(executor, T2I_REQUEST, guidance=1.0)  # one forward per step: the descending UniPC schedule
        timesteps = [timestep for _, timestep in executor.pipeline.net.calls]
        options["guidance_interval"] = (timesteps[2], timesteps[0] + 1.0)  # guides steps 0 and 1 only
        guided_steps = 2
    executor.pipeline.net.calls.clear()
    sequential = executor.generate_latents(GEOMETRY_PROMPTS, seed=GEOMETRY_SEEDS, **geometry, **options)
    assert _forward_count(executor) == steps + guided_steps
    executor.pipeline.net.calls.clear()
    batched = executor.generate_latents(
        GEOMETRY_PROMPTS, seed=GEOMETRY_SEEDS, **geometry, **options, use_batched_cfg=True
    )
    assert _forward_count(executor) == steps  # one doubled forward per guided step
    assert len(batched) == len(sequential) == len(GEOMETRY_PROMPTS)
    assert all(torch.equal(value, other) for value, other in zip(batched, sequential, strict=True))

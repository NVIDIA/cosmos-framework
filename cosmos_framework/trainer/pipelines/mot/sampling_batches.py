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

"""Sampling-batch helpers of ``MoTPipelineExecutor.generate_latents``.

Pure functions and small dataclasses without executor state: the per-sample
request geometry, the FSDP shard group's reductions, the doubled context of
batched CFG and the solver-call alignment across a shard group. Each helper
keeps the exact collectives, dtypes, order and messages of the executor body it
was lifted from (RF-031-b).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.trainer.pipelines.mot.action_generation import (
    doubled_action_data_fields,
    split_doubled_streams,
)
from cosmos_framework.trainer.pipelines.mot.multiview_generation import doubled_multiview_data_fields
from cosmos_framework.trainer.pipelines.mot.sound_generation import doubled_sound_data_fields

if TYPE_CHECKING:
    from cosmos_framework.parallelism.mesh import ParallelDims


@dataclasses.dataclass(frozen=True)
class BatchGeometry:
    """Per-sample request geometry of one prompt batch (all images or all videos)."""

    heights: list[int]
    widths: list[int]
    frame_counts: list[int]
    fps_values: list[float]
    is_image_batch: bool

    def fps_tensor(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """The per-sample fps as one ``[N]`` tensor (``GenerationDataClean.fps_vision``)."""
        return torch.tensor(self.fps_values, device=device, dtype=dtype)


def per_sample(value: Any, name: str, count: int) -> list[Any]:
    """Broadcast one geometry value to the batch; a sequence must hold one entry per prompt."""
    if isinstance(value, Sequence) and not isinstance(value, str):
        if len(value) != count:
            raise ValueError(f"{name} must be one value or one per prompt.")
        return list(value)
    return [value] * count


def batch_geometry(
    count: int,
    *,
    height: int | Sequence[int],
    width: int | Sequence[int],
    num_frames: int | Sequence[int],
    fps: float | Sequence[float],
) -> BatchGeometry:
    """Normalise the scalar-or-per-prompt geometry of ``count`` samples; images and videos never mix."""
    heights, widths = per_sample(height, "height", count), per_sample(width, "width", count)
    frame_counts, fps_values = per_sample(num_frames, "num_frames", count), per_sample(fps, "fps", count)
    is_image_batch = all(sample_frames == 1 for sample_frames in frame_counts)
    if not is_image_batch and any(sample_frames == 1 for sample_frames in frame_counts):
        raise ValueError("A batch must not mix single-frame (image) and video samples.")
    return BatchGeometry(heights, widths, frame_counts, fps_values, is_image_batch)


@dataclasses.dataclass(frozen=True)
class ShardGroup:
    """MAX reductions on the FSDP shard group (``dp_shard``); the local value without a group.

    The original model keeps the shard group's collective sequence aligned with two
    reductions: whether any rank's step is guided (per step) and the shard group's
    maximum solver step count (once per call).
    """

    group: torch.distributed.ProcessGroup | None
    device: torch.device

    @classmethod
    def of(cls, distributed: bool, parallel_dims: ParallelDims | None, device: torch.device) -> ShardGroup:
        """The replica's shard group when the process group is initialised and ``dp_shard > 1``."""
        group = (
            parallel_dims.dp_shard_mesh.get_group()
            if distributed and parallel_dims is not None and parallel_dims.dp_shard_enabled
            else None
        )
        return cls(group, device)

    def any(self, flag: bool) -> bool:
        """Whether ``flag`` holds on any shard rank (uint8 MAX)."""
        if self.group is None:
            return flag
        value = torch.tensor([flag], dtype=torch.uint8, device=self.device)
        torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.MAX, group=self.group)
        return bool(value.item())

    def max(self, value: int) -> int:
        """The largest ``value`` across the shard ranks (int32 MAX)."""
        if self.group is None:
            return value
        values = torch.tensor([value], dtype=torch.int32, device=self.device)
        torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.MAX, group=self.group)
        return int(values.item())


def doubled_context(
    plans: list[SequencePlan], data: GenerationDataClean
) -> tuple[list[SequencePlan], GenerationDataClean]:
    """The plans and clean data of batched CFG: both guidance branches as one forward of twice the items.

    The conditional samples come first, as in the original's fast path. The data is
    built field by field on purpose: later refactors extend it in this one place.
    """
    assert data.x0_tokens_vision is not None and data.fps_vision is not None
    clean_latents = data.x0_tokens_vision
    data_doubled = GenerationDataClean(
        batch_size=2 * data.batch_size,
        is_image_batch=data.is_image_batch,
        x0_tokens_vision=clean_latents + clean_latents,
        fps_vision=torch.cat([data.fps_vision, data.fps_vision]),
        num_vision_items_per_sample=(
            None if data.num_vision_items_per_sample is None else data.num_vision_items_per_sample * 2
        ),
        **doubled_multiview_data_fields(data),
        **doubled_action_data_fields(data),
        **doubled_sound_data_fields(data),
    )
    return plans + plans, data_doubled


def split_doubled(both: list[torch.Tensor], n_items: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Split the velocities of one doubled forward into ``(conditional, unconditional)`` item lists.

    Vision-only forwards split in the middle; an action batch's trailing per-sample action velocities split the
    same way (``action_generation.split_doubled_streams``).
    """
    return split_doubled_streams(both, n_items)


def aligned_steps_for(num_steps: int, fixed_step_config: Any | None) -> int:
    """The solver's velocity calls per sample: ``num_steps`` for UniPC, the fixed-step schedule otherwise.

    ``FixedStepSampler`` appends the terminal ``0.0`` to a configured ``t_list`` that
    omits it and walks ``len(t_list) - 1`` steps of its own list, so the configured
    list is normalised the same way before counting (the original counted the solver's list).
    """
    if fixed_step_config is None:
        return num_steps
    t_list = list(fixed_step_config.t_list)
    if not t_list or t_list[-1] != 0.0:
        t_list = t_list + [0.0]
    return len(t_list) - 1


def pad_solver_calls(
    velocity_fn: Callable[[list[torch.Tensor], torch.Tensor], list[torch.Tensor]],
    results: list[torch.Tensor],
    first_timestep: torch.Tensor | None,
    extra: int,
) -> None:
    """Issue ``extra`` discarded ``velocity_fn`` calls at the first timestep for a shard peer with more solver steps.

    The calls are fed with the solver's per-sample streams; their velocities are discarded.
    """
    for _ in range(extra):
        assert first_timestep is not None
        velocity_fn(results, first_timestep)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Sampling-batch helpers of ``MoTPipelineExecutor.generate_latents``.

Pure functions and small dataclasses without executor state: the per-sample
request geometry, the doubled context of batched CFG and the alignment of the
forward sequence across the ranks that share forward collectives
(:class:`SamplingAlignment`).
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


@dataclasses.dataclass
class SamplingAlignment:
    """Keeps the ranks that share forward collectives on one forward sequence while sampling.

    Every forward all-gathers the shard group's weights under FSDP and, under EP, exchanges tokens over the EP groups
    and gathers expert weights over the expert-FSDP groups. Ranks that share those collectives must therefore run the
    same forwards in the same order even when they hold different samples (throughput inference), or NCCL deadlocks.

    ``group`` holds every such rank: all ranks under expert FSDP (the EP rows and expert-FSDP columns of the MoE mesh
    together connect the job, and agreeing over overlapping groups one after another is not enough, e.g. dp_shard 3,
    ep 4); else the dp_shard group, which nests with the (cfgp, cp) blocks that each hold one sample (the inferencer rejects layouts where they do not nest (``shard_groups_respect_replicas``)), so a
    shard group either holds whole blocks or lies inside one; else ``None``. A (cfgp, cp) block alone needs no
    agreement: its ranks hold one request and seeds, so they make the same choices. Inference EP without expert FSDP
    stays inside one sample's CP group and adds nothing, so independent replicas stay independent.

    Three agreements keep the sequence aligned:

    1. :meth:`request`, first in every sampling call and in the same slot on every entry point: whether any rank
       refuses the request, the static choices that change the forward count (batched CFG, CFG parallelism) and the
       number of sampling calls the request still makes (a chunked Transfer request makes one per chunk), so ranks
       whose requests make different numbers of calls fail together before any forward. :meth:`all_allow` then agrees
       the text-K/V reuse.
    2. :meth:`step`, first in every velocity call: whether any rank runs the guidance forwards this call, so a rank
       whose own step is unguided still runs them (it returns its conditional velocity); it rejects mismatched
       postprocess forward counts and a step any rank refuses, which would otherwise deadlock.
    3. :meth:`pad`, after this rank's solver returns: discarded velocity calls until every rank's solver has returned,
       so a rank with fewer solver calls (fewer steps, another solver) matches the longest. A padding rank reports it
       in (2); the call in which every rank reports it is the last, and runs no forward. A padding rank repeats its
       last call, so it reports that call's guidance (CFG ranks never switch branch, and with it their text K/V
       stack, while a peer pads) and postprocess forward count: under control guidance, unequal step counts
       pass only while every rank's control-guidance branches stay matched, and otherwise (2) rejects them.
    """

    group: torch.distributed.ProcessGroup | None
    device: torch.device | str | None
    finished: bool = False
    _padding: bool = False

    @classmethod
    def of(cls, parallel_dims: ParallelDims | None, device: torch.device | str | None) -> SamplingAlignment:
        """The alignment group of ``parallel_dims`` (``None`` without an initialised process group)."""
        if parallel_dims is None or not torch.distributed.is_initialized():
            return cls(None, device)
        if parallel_dims.ep_enabled and parallel_dims.dp_enabled:
            # Expert FSDP gathers over one rank of every EP group, linking the whole job. Without it (inference with
            # dp_shard 1), each EP group lies inside one CP group, which holds one sample, so EP links no replicas.
            return cls(torch.distributed.group.WORLD, device)
        return cls(parallel_dims.dp_shard_mesh.get_group() if parallel_dims.dp_shard_enabled else None, device)

    def request(self, *flags: bool, calls: int = 1) -> tuple[bool, ...]:
        """Whether each flag holds on every rank; raises on every rank if their remaining sampling calls differ.

        One int32 MIN over ``[flags..., calls, -calls]``, which yields the fewest and the most remaining calls.
        """
        if self.group is None:
            return tuple(bool(flag) for flag in flags)
        values = torch.tensor([*(int(flag) for flag in flags), calls, -calls], dtype=torch.int32, device=self.device)
        torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.MIN, group=self.group)
        *agreed, fewest, negative_most = values.tolist()
        if fewest != -negative_most:
            raise ValueError(
                "Ranks that share forward collectives hold requests with different numbers of sampling calls "
                f"(between {fewest} and {-negative_most} remain, e.g. Transfer clips with different chunk counts). "
                "Give the ranks of each dp_shard and EP group requests with the same number of calls "
                "or place these samples in independent groups."
            )
        return tuple(bool(value) for value in agreed)

    def all_allow(self, *flags: bool) -> tuple[bool, ...]:
        """Whether each flag holds on every rank of the group (one uint8 MIN)."""
        if self.group is None:
            return tuple(bool(flag) for flag in flags)
        values = torch.tensor([int(flag) for flag in flags], dtype=torch.uint8, device=self.device)  # [F]
        torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.MIN, group=self.group)
        return tuple(bool(value) for value in values.tolist())

    def step(self, needs_guidance: bool, postprocess_forwards: int = 0, refused: bool = False) -> bool:
        """Whether this velocity call runs the guidance forwards; sets :attr:`finished` once every rank is padding.

        ``refused`` reports that this rank rejects its step before any forward: the caller raises its own error after
        this call, and every peer raises here, so no rank runs the step's forwards alone.
        """
        if self.group is None:
            return needs_guidance
        local = torch.tensor(
            [int(needs_guidance), postprocess_forwards, int(self._padding), int(refused)],
            dtype=torch.int32,
            device=self.device,
        )  # [4]
        gathered = [torch.empty_like(local) for _ in range(torch.distributed.get_world_size(self.group))]  # list[[4]]
        torch.distributed.all_gather(gathered, local, group=self.group)
        rows = [row.tolist() for row in gathered]
        refusing = [rank for rank, (_, _, _, rank_refused) in enumerate(rows) if rank_refused]
        if refusing and not refused:
            raise ValueError(
                f"Group ranks {refusing} that share this request's forward collectives refused this sampling step; "
                "refusing here too so those collectives stay aligned"
            )
        if refused:
            return needs_guidance
        if all(padding for _, _, padding, _ in rows):
            self.finished = True
            return False
        forward_counts = [count for _, count, _, _ in rows]
        if len(set(forward_counts)) != 1:
            raise ValueError(
                "Ranks that share forward collectives have different control-guidance branch schedules: "
                f"postprocess forward counts by rank are {forward_counts}. "
                "Use matching control-guidance activation schedules within each dp_shard and EP group "
                "or place these samples in independent groups."
            )
        return any(guided for guided, _, _, _ in rows)

    def pad(self, velocity_call: Callable[[], object]) -> None:
        """Repeat the discarded ``velocity_call`` until every rank's solver has returned."""
        if self.group is None:
            return
        self._padding = True
        while not self.finished:
            velocity_call()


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

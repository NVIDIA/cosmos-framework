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

"""Shared RGB and joint RGB/LiDAR multiview Transfer autoregressive backends and replay context."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING

import torch

from cosmos_framework.contracts.representation import PackedSequencePort as PackedSequence
from cosmos_framework.model.mot.causal.flex_attention import (
    _ROLE_CLEAN_TARGET,
    _ROLE_CURRENT_TARGET,
    FlexQueryMetadata,
    TeacherForcingFlexMetadata,
)
from cosmos_framework.model.mot.causal.kv_cache import JointChunkMemory, TeacherForcingMemoryState

if TYPE_CHECKING:
    from cosmos_framework.model.mot.attention.multiview_mask import SensorMaskItem


class JointARCache:
    """Handle persistent-K/V layout and attention metadata for a joint AR pipeline.

    This coordinator maps current RGB/LiDAR chunks to cache slots, restores their
    original position IDs, and builds token labels for maskless attention.
    JointChunkMemory owns the actual per-layer K/V buffers.

    Each layer's K and V buffers have shape [1,S,H_kv/CP,D], where S is the allocated
    RGB and optional LiDAR token capacity, including unwritten slots.
    Storage along S and its matching metadata are ordered as follows::

        K/V slots:      [ RGB control | RGB target | optional LiDAR control/target ]
        Metadata slots: [ RGB control | RGB target | optional LiDAR control/target ]
                              same slot index identifies the same token

        Within each RGB item:   [view 0: frames_0,frame_1..][view 1: ...]...
        Within each LiDAR item: [frames 0,1...]

    Each frame contains contiguous spatial tokens.
    Unwritten slots have padding roles and are excluded from attention groups.
    """

    reference: PackedSequence
    memory: JointChunkMemory
    metadata: dict[str, torch.Tensor] | None
    current_metadata: dict[str, torch.Tensor] | None
    item_layouts: list[tuple[int, int, int, int]]
    rgb_frames: tuple[int, ...]
    lidar_frames: tuple[int, ...]
    spans: list[tuple[int, int, int]]

    def __init__(self, reference: PackedSequence, num_layers: int) -> None:
        self.reference = reference
        assert reference.vision is not None
        views = reference.num_views_per_vision_item
        assert views is not None
        if len(reference.vision.token_shapes) != 2 or len(views) != 2:
            raise ValueError("Joint AR cache requires one RGB control and one RGB target item.")
        rgb_control_shape, rgb_target_shape = reference.vision.token_shapes
        # Cache order is RGB control, RGB target, then optional LiDAR control/target.
        # RGB items have per-item camera counts; LiDAR has no camera-view axis.
        items = [
            (rgb_control_shape, views[0]),
            (rgb_target_shape, views[1]),
        ]
        if reference.lidar is not None:
            if len(reference.lidar.token_shapes) != 2:
                raise ValueError("Joint AR cache requires one LiDAR control and one LiDAR target item when present.")
            items.extend((shape, 1) for shape in reference.lidar.token_shapes)
        self.item_layouts = []
        capacity = 0
        for (total_frames, height, width), num_views in items:
            slots = total_frames // num_views
            self.item_layouts.append((capacity, num_views, slots, height * width))
            capacity += num_views * slots * height * width
        self.memory = JointChunkMemory(num_layers, capacity)
        self.metadata = None
        self.current_metadata = None
        self.rgb_frames = ()
        self.lidar_frames = ()
        self.spans = []

    def prepare(self, pack: PackedSequence, rgb_frames: tuple[int, ...], lidar_frames: tuple[int, ...]) -> None:
        """Prepare current-chunk cache writes, positional encoding, and attention visibility.

        1. Compute spans mapping current-chunk K/V into persistent history for
           the branch's clean forward.
        2. Restore current tokens' original position IDs from the full reference
           pack before RoPE runs. Packing only a chunk can give its tokens local
           positions. Restoring the original IDs keeps current Q/K in the same
           positional coordinate system as the cached historical keys.
        3. Record original RGB/LiDAR frame IDs and attach this coordinator to the
           pack. The network hook uses those IDs and stored history labels to
           build attention visibility for current tokens and cached history in
           both noisy denoising and clean forwards.

        Position IDs preserve positional encoding; metadata preserves attention
        visibility. This method does not write K/V or enable cache writes.
        """
        self.rgb_frames, self.lidar_frames = rgb_frames, lidar_frames
        self.spans = []
        source = 0
        for modality_name, frame_ids in (("vision", rgb_frames), ("lidar", lidar_frames)):
            modality = getattr(pack, modality_name)
            original = getattr(self.reference, modality_name)
            if original is None:
                assert modality is None and not frame_ids
                continue
            assert modality is not None
            current_offset = original_offset = 0
            for local_item, (total_frames, height, width) in enumerate(original.token_shapes):
                item = local_item + (0 if modality_name == "vision" else 2)
                base, views, slots, spatial = self.item_layouts[item]
                original_frames = total_frames // views
                selected = [view * original_frames + frame for view in range(views) for frame in frame_ids]
                frame_tensor = torch.tensor(
                    selected, dtype=torch.long, device=original.sequence_indexes.device
                )  # [V*C]
                original_indexes = original.sequence_indexes[
                    original_offset : original_offset + total_frames * spatial
                ]  # [V*T*S]
                selected_indexes = original_indexes.reshape(total_frames, spatial)[frame_tensor].flatten()  # [V*C*S]
                length = len(selected) * spatial
                current_indexes = modality.sequence_indexes[current_offset : current_offset + length]  # [V*C*S]
                pack.position_ids[:, current_indexes] = self.reference.position_ids[:, selected_indexes].to(
                    pack.position_ids.device
                )  # [3,V*C*S]
                for view in range(views):
                    for frame in frame_ids:
                        destination = base + (view * slots + frame) * spatial
                        if (
                            self.spans
                            and self.spans[-1][0] + self.spans[-1][2] == source
                            and self.spans[-1][1] + self.spans[-1][2] == destination
                        ):
                            previous = self.spans[-1]
                            self.spans[-1] = (previous[0], previous[1], previous[2] + spatial)
                        else:
                            self.spans.append((source, destination, spatial))
                        source += spatial
                current_offset += length
                original_offset += total_frames * spatial
        setattr(pack, "joint_ar_cache", self)

    def populate_replay_memory(
        self,
        pack: PackedSequence,
        memory: TeacherForcingMemoryState,
        *,
        empty_num_kv_heads: int | None = None,
    ) -> None:
        """Select clean target history for a full-prefix student gradient forward.

        Prefix packing shortens each camera's frame stride. Map its selected GEN
        rows back to the full rollout's slots, preserving the CP-local head axis.
        The usual noisy replay mask excludes same/future-chunk clean targets;
        their values (including the unwritten final chunk) are never consumed.
        Controls and conditioned targets stay in the differentiable noisy pass.
        """
        selected = memory.selected_clean_gen_token_indexes  # [S_clean]
        assert selected is not None and pack.vision is not None
        assert memory.selected_clean_gen_padded_capacity == selected.numel()
        shapes = list(pack.vision.token_shapes)
        if pack.lidar is not None:
            shapes.extend(pack.lidar.token_shapes)
        cache_indexes = torch.zeros_like(selected)  # [S_clean]
        prefix_offset = 0
        for (base, views, full_frames, spatial), (frames, height, width) in zip(self.item_layouts, shapes, strict=True):
            assert height * width == spatial and frames % views == 0
            prefix_view_tokens = frames // views * spatial
            local = selected - prefix_offset  # [S_clean]
            in_item = (local >= 0) & (local < frames * spatial)  # [S_clean]
            mapped = base + (local // prefix_view_tokens) * full_frames * spatial + local % prefix_view_tokens
            # mapped: [S_clean]
            cache_indexes = torch.where(in_item, mapped, cache_indexes)  # [S_clean]
            prefix_offset += frames * spatial
        values: list[tuple[torch.Tensor, torch.Tensor]] = []
        for cached in self.memory.cache:
            if cached is None:
                # A one-chunk rollout never commits history. All selected rows
                # belong to that current chunk and are masked out during replay.
                assert self.metadata is None
                empty = pack.vision.tokens[0].new_zeros(
                    (1, selected.numel(), empty_num_kv_heads or memory.num_kv_heads, memory.head_dim)
                )  # [1,S_clean,H_kv/CP,D]
                values.append((empty, empty))
            else:
                key, value = cached  # each [1,S_full,H_kv/CP,D]
                indexes = cache_indexes.to(key.device)  # [S_clean]
                values.append((key.index_select(1, indexes), value.index_select(1, indexes)))
                # each [1,S_clean,H_kv/CP,D]
        memory.load_clean_gen_kv(values)

    def augment_metadata(
        self,
        metadata: TeacherForcingFlexMetadata,
        sensor_items: list[list[SensorMaskItem]],
        chunk_size: int,
        *,
        noisy: bool,
    ) -> TeacherForcingFlexMetadata:
        """Build attention-visibility metadata for current tokens and persistent history.

        The returned metadata describes current sensor queries and keys ordered as follows::

            Query labels: [current sensor chunk]
            Key labels:   [text | current sensor chunk | persistent history]

        The network uses this metadata to build the maskless attention plan.
        """
        names = [field.name for field in fields(FlexQueryMetadata)]
        current = {name: getattr(metadata.query, name).clone() for name in names}  # each [Q]
        if noisy:
            current["token_role_id"] = torch.where(
                current["token_role_id"] == _ROLE_CLEAN_TARGET,
                _ROLE_CURRENT_TARGET,
                current["token_role_id"],
            )  # [Q]
        offset = 0
        for item_index, item in enumerate(sensor_items[0]):
            frame_ids = self.rgb_frames if item_index < 2 else self.lidar_frames
            spatial = item.token_shape[1] * item.token_shape[2]
            logical = (
                torch.tensor(frame_ids, dtype=torch.long, device=current["frame_id"].device)
                .repeat(item.num_views)
                .repeat_interleave(spatial)
            )  # [V*C*S]
            length = logical.numel()
            current["frame_id"][offset : offset + length] = logical  # [V*C*S]
            current["timestamp"][offset : offset + length] = logical * item.seconds_per_frame  # [V*C*S]
            current["causal_step_id"][offset : offset + length] = torch.ceil(
                logical.double() * item.seconds_per_frame / (chunk_size * sensor_items[0][0].seconds_per_frame) - 1e-5
            ).long()  # [V*C*S]
            offset += length
        self.current_metadata = current
        values = {}
        for name in names:
            parts = [getattr(metadata, name)[: metadata.num_und], current[name]]  # [UND], [Q]
            if self.metadata is not None:
                parts.append(self.metadata[name])  # [M]
            values[name] = torch.cat(parts)  # [UND+Q+M]
        return replace(metadata, **values, query=FlexQueryMetadata(**current))

    def commit_metadata(self) -> None:
        """Publish occupied slots only after every layer has written its clean K/V."""
        assert self.current_metadata is not None
        # Stored targets are clean memory, never noisy keys in later chunks.
        self.current_metadata["is_noisy"] = torch.zeros_like(self.current_metadata["is_noisy"])  # [Q]
        if self.metadata is None:
            self.metadata = {
                name: torch.full(
                    (self.memory.memory_seq_len,),
                    False if value.dtype == torch.bool else -1,
                    device=value.device,
                    dtype=value.dtype,
                )
                for name, value in self.current_metadata.items()
            }  # each [M]
        for name, value in self.current_metadata.items():  # value: [Q]
            for source, destination, length in self.spans:
                self.metadata[name][destination : destination + length] = value[source : source + length]  # [L]
        self.memory.spans = None


@dataclass(frozen=True)
class JointARChunk:
    """A complete training-time causal chunk on the shared RGB/LiDAR clock."""

    step: int
    vision_frames: tuple[int, ...]
    lidar_frames: tuple[int, ...]
    vision_prefix_end: int
    lidar_prefix_end: int


def joint_ar_chunks(
    *,
    vision_frames: int,
    lidar_frames: int,
    vision_seconds_per_frame: float,
    lidar_seconds_per_frame: float,
    frames_per_chunk: int,
) -> list[JointARChunk]:
    """Match the teacher-forcing singleton-zero and shared-time chunk boundaries."""
    if min(vision_frames, lidar_frames, frames_per_chunk) < 1:
        raise ValueError("Joint AR requires positive frame counts and chunk size")
    if not all(math.isfinite(value) and value > 0 for value in (vision_seconds_per_frame, lidar_seconds_per_frame)):
        raise ValueError("Joint AR requires finite positive sensor periods")
    chunk_seconds = frames_per_chunk * vision_seconds_per_frame
    vision_steps = [math.ceil(frame / frames_per_chunk - 1e-5) for frame in range(vision_frames)]
    lidar_steps = [math.ceil(frame * lidar_seconds_per_frame / chunk_seconds - 1e-5) for frame in range(lidar_frames)]
    chunks: list[JointARChunk] = []
    for step in sorted(set(vision_steps) | set(lidar_steps)):
        chunks.append(
            JointARChunk(
                step=step,
                vision_frames=tuple(frame for frame, value in enumerate(vision_steps) if value == step),
                lidar_frames=tuple(frame for frame, value in enumerate(lidar_steps) if value == step),
                vision_prefix_end=sum(value <= step for value in vision_steps),
                lidar_prefix_end=sum(value <= step for value in lidar_steps),
            )
        )
    return chunks


def multiview_conditioned_prefix_length(
    target_condition_mask: torch.Tensor,
    num_views: int,
    *,
    frames_per_view: int | None = None,
) -> int:
    """Return a synchronized contiguous-prefix length from a camera-major mask."""
    if frames_per_view is None:
        frames_per_view = target_condition_mask.numel() // num_views if num_views > 0 else 0
    expected_frames = num_views * frames_per_view
    if num_views < 1 or frames_per_view < 1 or target_condition_mask.numel() != expected_frames:
        raise ValueError(
            "Expected one target condition value per camera-major frame; "
            f"got shape {tuple(target_condition_mask.shape)} for V={num_views}, T={frames_per_view}."
        )
    condition_grid = target_condition_mask.to(dtype=torch.bool).reshape(num_views, frames_per_view)  # [V,T]
    if not torch.equal(condition_grid, condition_grid[0:1].expand_as(condition_grid)):
        raise ValueError("Multiview transfer AR requires synchronized target conditioning across every view.")
    condition_indexes = torch.nonzero(condition_grid[0], as_tuple=False).squeeze(1)  # [T_condition]
    expected_indexes = torch.arange(condition_indexes.numel(), device=condition_indexes.device)  # [T_condition]
    if not torch.equal(condition_indexes, expected_indexes):
        raise ValueError(
            "Multiview transfer AR only supports contiguous prefix conditioning from frame 0; "
            f"got condition frame indexes {condition_indexes.tolist()}."
        )
    return condition_indexes.numel()


# Shared source AR session/replay values; instances remain owned by the creating rollout.
MultiviewTransferARKVCache = list[tuple[torch.Tensor, torch.Tensor] | None]


@dataclass
class MultiviewTransferARSession:
    """Mutable backend-owned state for one multiview Transfer AR rollout."""

    token_shapes: tuple[tuple[int, int, int], ...]
    target_condition_mask: torch.Tensor  # [V*T,1,1]
    num_views: int
    frames_per_view: int
    frames_per_chunk: int
    condition_count: int
    memory_seq_len: int
    control_frame_ranges: list[tuple[int, int]]
    target_condition_frame_ranges: list[tuple[int, int]]
    history_frame_ranges: list[tuple[int, int]]
    conditional_cache: MultiviewTransferARKVCache  # Sequential conditional or CFGP rank-local K/V: [1,M,H_kv,D]
    unconditional_cache: MultiviewTransferARKVCache | None  # K/V: [1,M,H_kv,D] or None
    cfg_active: bool
    cfgp_enabled: bool
    text_view_ids: tuple[int, ...] | None = None
    target_view_ids: torch.Tensor | None = None  # [V] physical rig IDs


@dataclass(frozen=True)
class MultiviewTransferARReplayContext:
    """Immutable layout snapshot plus shared detached cache for one replayed chunk."""

    cache: MultiviewTransferARKVCache  # K/V: [1,M,H_kv,D]
    token_shapes: tuple[tuple[int, int, int], ...]
    target_condition_mask: torch.Tensor  # [V*T,1,1]
    num_views: int
    frames_per_view: int
    frames_per_chunk: int
    condition_count: int
    history_frame_ranges: tuple[tuple[int, int], ...]
    memory_seq_len: int
    text_tokens: tuple[tuple[int, ...], ...]
    fps_vision: tuple[float, ...]
    text_view_ids: tuple[int, ...] | None = None
    target_view_ids: torch.Tensor | None = None  # [V] physical rig IDs

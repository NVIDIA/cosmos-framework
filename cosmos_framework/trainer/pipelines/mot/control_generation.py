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

"""Control conditioning of the shared MoT generation (RF-032-4 T2; transfer_plan.md sections 1, 6.1, 8).

Original = ``packages/cosmos3/cosmos3/transfer.py`` at T (f29a23915ed): ``build_transfer_batch`` (:842-925 — items
``[ctrl_1, ..., ctrl_N, target]``, the plan :911-918, ``control_weights`` / ``num_views_per_vision_item`` :903-906),
``_keep_last_items`` (:1002-1013), ``_scatter_mix_flat_ranges`` (:1035-1052), ``_build_no_control_inference_state``
(:1071-1155) and ``build_control_cfg_postprocess`` (:1157-1262), composed by the original model after the conditional
forward and before text CFG (omni_mot_model.py:4476-4499). Stateless helpers in the ``sound_generation`` pattern: every
helper is a passthrough without control requests, so the vision-only route runs the exact statements it ran before. The
items are tensors the executor encodes with its whole-item encode (hint-type and view-count agnostic, section 6.1).
"""

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan

CONTROL_REQUEST_KEYS = (
    "items",
    "weights",
    "target",
    "condition_frame_indexes",
    "share_vision_temporal_positions",
    "num_views_per_vision_item",
    "control_guidance",
    "control_guidance_interval",
)
# The request layer resolves every field below except the two optional ones (never re-defaulted here).
_OPTIONAL_REQUEST_KEYS = ("num_views_per_vision_item", "control_guidance_interval")
_REQUIRED_REQUEST_KEYS = tuple(key for key in CONTROL_REQUEST_KEYS if key not in _OPTIONAL_REQUEST_KEYS)
# transfer.py:1112-1134: the original's targets-only data names exactly these fields; every other field of the
# original's GenerationDataClean is left at its default by that constructor.
_NO_CONTROL_KEEP_LAST = (
    "x0_tokens_vision",
    "raw_state_vision",
    "temporal_positions_vision",
    "num_views_per_vision_item",
    "vision_view_ids",
)
# The LiDAR items keep their last item per sample too, counted by the plan's ``has_lidar`` (transfer.py:1105-1106).
_NO_CONTROL_KEEP_LAST_LIDAR = ("raw_state_lidar", "x0_tokens_lidar")
_NO_CONTROL_PASSTHROUGH = (
    "rotary_cape_poses_per_sample",
    "batch_size",
    "is_image_batch",
    "fps_vision",
    "fps_lidar",
    "raw_state_action",
    "x0_tokens_action",
    "action_domain_id",
    "fps_action",
    "raw_action_dim",
    "raw_state_sound",
    "x0_tokens_sound",
    "fps_sound",
)


@dataclasses.dataclass(frozen=True, eq=False)  # tensor fields: the generated __eq__ would raise
class ControlRequest:
    """One sample's control conditioning: the original's ``build_transfer_batch`` inputs for one chunk."""

    items: tuple[torch.Tensor, ...]
    """N control items ``[3,T,H,W]`` at the generation size and chunk length: floating in ``[-1, 1]`` (normalized) or uint8
    raw pixels for a consumer that normalizes per view in its own encode (RF-032-MV)."""
    weights: tuple[float, ...]
    """Normalised per-control weights (the original's :881-889; normalised by the caller, validated here)."""
    target: torch.Tensor
    """The target item ``[3,T,H,W]`` (floating or uint8, same dtype rule as the items): zeros plus the conditioning prefix and
    its last-frame fill (:2172-2195)."""
    condition_frame_indexes: tuple[int, ...]
    """The target's clean latent frames, ``range((n - 1) // tcf + 1)`` for ``n`` conditional pixel frames (:876-879)."""
    share_vision_temporal_positions: bool
    num_views_per_vision_item: tuple[int, ...]
    """One entry per item (controls, then the target); ones for single-view (:903)."""
    control_guidance: float
    control_guidance_interval: tuple[float, float] | None


def _request(entry: Mapping[str, Any]) -> ControlRequest:
    if set(entry) - set(CONTROL_REQUEST_KEYS) or not set(_REQUIRED_REQUEST_KEYS) <= set(entry):
        raise ValueError(
            f"A control request carries exact keys: required {_REQUIRED_REQUEST_KEYS}, optional {_OPTIONAL_REQUEST_KEYS}; "
            f"got {sorted(entry)}."
        )
    if not isinstance(entry["share_vision_temporal_positions"], bool):
        raise ValueError(
            f"share_vision_temporal_positions must be a bool, got {entry['share_vision_temporal_positions']!r}."
        )
    items = tuple(entry["items"])
    target = entry["target"]
    if not items:
        raise ValueError("A control request needs at least one control item.")
    for tensor in (*items, target):
        # Floating items are normalized pixels in [-1, 1] (the single-view route); uint8 items are raw pixels a consumer
        # normalizes per view inside its own encode, as the original multiview path does (pipeline.py:1173-1217,
        # omni_mot_model.py:5204) -- the shared executor's encode still requires floating pixels (encode_item).
        if tensor.dim() != 4 or tensor.shape[0] != 3 or not (tensor.is_floating_point() or tensor.dtype == torch.uint8):
            raise ValueError("Control items and the target must be floating or uint8 tensors shaped [3,T,H,W].")
    if any(tensor.shape != target.shape for tensor in items):
        raise ValueError("Control items and the target must have the same shape [3,T,H,W].")
    weights = tuple(float(w) for w in entry["weights"])
    if len(weights) != len(items):
        raise ValueError("A control request needs one weight per control item.")
    if any(w < 0 for w in weights) or abs(sum(weights) - 1.0) > 1e-6:
        raise ValueError("Control weights must be normalised (non-negative, sum 1.0).")
    views = entry.get("num_views_per_vision_item")
    views = tuple(int(v) for v in views) if views is not None else tuple([1] * (len(items) + 1))
    if len(views) != len(items) + 1:
        raise ValueError("num_views_per_vision_item needs one entry per item (controls, then the target).")
    interval = entry.get("control_guidance_interval")
    if interval is not None:
        interval = tuple(float(v) for v in interval)
        if len(interval) != 2:
            raise ValueError(f"control_guidance_interval must be [lo, hi], got {list(interval)}")
    return ControlRequest(
        items=items,
        weights=weights,
        target=target,
        condition_frame_indexes=tuple(int(i) for i in entry["condition_frame_indexes"]),
        share_vision_temporal_positions=entry["share_vision_temporal_positions"],
        num_views_per_vision_item=views,
        control_guidance=float(entry["control_guidance"]),
        control_guidance_interval=interval,
    )


def control_requests(control: Sequence[Mapping[str, Any] | None] | None, *, count: int) -> list[ControlRequest] | None:
    """One request per sample, or ``None`` for the untouched vision-only path (the original's Transfer batches are singletons)."""
    if control is None:
        return None
    entries = list(control)
    if len(entries) != count:
        raise ValueError("Prompts and control requests must have matching lengths.")
    if all(entry is None for entry in entries):
        return None
    if any(entry is None for entry in entries):
        raise ValueError("Every sample of a control batch must carry a control request (mixed batches are refused).")
    return [_request(entry) for entry in entries]


def control_items(requests: list[ControlRequest] | None, sample: int) -> list[torch.Tensor] | None:
    """The sample's vision items in packing order ``[ctrl_1, ..., ctrl_N, target]`` (transfer.py:895), or ``None``."""
    if requests is None:
        return None
    request = requests[sample]
    return [*request.items, request.target]


def control_plans(requests: list[ControlRequest] | None, plans: list[SequencePlan]) -> list[SequencePlan]:
    """The target's conditioning and the shared temporal grid come from the request (transfer.py:911-918)."""
    if requests is None:
        return plans
    return [
        dataclasses.replace(
            plan,
            condition_frame_indexes_vision=list(request.condition_frame_indexes),
            share_vision_temporal_positions=request.share_vision_temporal_positions,
        )
        for plan, request in zip(plans, requests, strict=True)
    ]


def with_control_data(data: GenerationDataClean, requests: list[ControlRequest] | None) -> GenerationDataClean:
    """Thread the per-control weights and the per-item view counts (transfer.py:903-906)."""
    if requests is None:
        return data
    return dataclasses.replace(
        data,
        control_weights=[list(request.weights) for request in requests],
        num_views_per_vision_item=[view for request in requests for view in request.num_views_per_vision_item],
    )


def target_item_indexes(items_per_sample: Sequence[int]) -> list[int]:
    """The flat index of every sample's last (generated) item."""
    indexes, offset = [], 0
    for items in items_per_sample:
        offset += int(items)
        indexes.append(offset - 1)
    return indexes


def _keep_last_items(items, counts: Sequence[int]):
    """transfer.py:1002-1013: drop leading control items; keep the last item of each sample, as with camera views."""
    if items is None:
        return None
    kept, offset = [], 0
    for count in counts:
        if count > 0:
            kept.append(items[offset + count - 1])
            offset += count
    return kept


def no_control_data(
    data: GenerationDataClean, items_per_sample: Sequence[int], plans: Sequence[SequencePlan]
) -> GenerationDataClean:
    """The targets-only data of the no-control forward (transfer.py:1071-1134): the per-item vision fields keep their
    last item (the LiDAR items too, counted by each plan's ``has_lidar`` and ``num_lidar_items_per_sample``, :1085-1096),
    the named per-sample fields pass through, every other field is the constructor default (so
    ``num_vision_items_per_sample`` and ``control_weights`` are ``None``, as the original's ``gdc_nc`` carried neither)."""
    assert data.x0_tokens_vision is not None  # transfer.py:1100
    counts = [int(items) for items in items_per_sample]
    lidar_counts = [
        0
        if not plan.has_lidar
        else (int(data.num_lidar_items_per_sample[i]) if data.num_lidar_items_per_sample is not None else 1)
        for i, plan in enumerate(plans)
    ]
    values: dict[str, Any] = {}
    for field in dataclasses.fields(data):
        if field.name in _NO_CONTROL_KEEP_LAST:
            values[field.name] = _keep_last_items(getattr(data, field.name), counts)
        elif field.name in _NO_CONTROL_KEEP_LAST_LIDAR:
            values[field.name] = _keep_last_items(getattr(data, field.name), lidar_counts)
        elif field.name in _NO_CONTROL_PASSTHROUGH:
            values[field.name] = getattr(data, field.name)
    return GenerationDataClean(**values)


def no_control_plans(plans: Sequence[SequencePlan]) -> list[SequencePlan]:
    """transfer.py:1136-1153: a fresh plan naming the original's thirteen fields; the single-item plan has no shared
    temporal grid and no position groups, and every field not named there (``text_view_ids``, the radar fields) is the
    constructor default."""
    return [
        SequencePlan(
            has_text=plan.has_text,
            has_vision=plan.has_vision,
            condition_frame_indexes_vision=plan.condition_frame_indexes_vision,
            condition_view_indexes_vision=plan.condition_view_indexes_vision,
            share_vision_temporal_positions=False,
            vision_temporal_position_groups=None,
            has_lidar=plan.has_lidar,
            condition_frame_indexes_lidar=plan.condition_frame_indexes_lidar,
            has_action=plan.has_action,
            condition_frame_indexes_action=plan.condition_frame_indexes_action,
            action_start_frame_offset=plan.action_start_frame_offset,
            has_sound=plan.has_sound,
            condition_frame_indexes_sound=plan.condition_frame_indexes_sound,
        )
        for plan in plans
    ]


@dataclasses.dataclass(frozen=True)
class ControlGuidance:
    """The control-CFG step rule of ``build_control_cfg_postprocess`` (transfer.py:1201-1231)."""

    guidance: float
    interval: tuple[float, float] | None

    def active(self, timestep: torch.Tensor) -> bool:  # timestep: [B,1]
        return self.interval is None or (self.interval[0] < timestep[0].item() < self.interval[1])

    def cfg_branches(self, timestep: torch.Tensor) -> tuple[str, ...]:
        return ("cond_no_control",) if self.active(timestep) else ()

    def effective(self, text_guidance_scale: float) -> float:
        if text_guidance_scale == 0.0:
            raise ValueError(
                "control_guidance != 1.0 cannot be composed with text guidance scale 0.0 because "
                "the text-CFG blend would discard every conditional control increment."
            )
        return 1.0 + (self.guidance - 1.0) / text_guidance_scale


def control_guidance(requests: list[ControlRequest] | None) -> ControlGuidance | None:
    """``None`` when control CFG is a no-op (``control_guidance == 1.0``, transfer.py:1178-1179) or without controls."""
    if requests is None:
        return None
    values = {(request.control_guidance, request.control_guidance_interval) for request in requests}
    if len(values) != 1:
        raise ValueError("Every sample of a control batch must share control_guidance and control_guidance_interval.")
    ((guidance, interval),) = values
    if guidance == 1.0:
        return None
    return ControlGuidance(guidance=guidance, interval=interval)


def mix_control_velocities(
    conditional: list[torch.Tensor],
    no_control: list[torch.Tensor],
    target_indexes: Sequence[int],
    effective: float,
) -> list[torch.Tensor]:
    """transfer.py:1035-1052 on the per-item form: ``nc + eff * (full - nc)`` on the target items; control items untouched."""
    mixed = list(conditional)
    for sample, index in enumerate(target_indexes):
        full, nc = conditional[index], no_control[sample]
        assert full.shape == nc.shape, f"shape mismatch in control-CFG mix: full {full.shape} vs no-control {nc.shape}"
        assert full.dtype == nc.dtype, f"dtype mismatch in control-CFG mix: full {full.dtype} vs no-control {nc.dtype}"
        mixed[index] = nc + effective * (full - nc)
    return mixed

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
"""The LiDAR side of a joint camera + LiDAR sample at prep time (RF-032-4 T4d J4, Area A; QA rulings 2026-10-30).

Legacy builds the joint sample in ``transfer.build_joint_cam_lidar_batch`` (transfer.py:3007-3110) from ``prepare_joint_batch``
(inference_simulation.py:566-620): the camera items exactly as the camera-only multiview batch, plus ``lidar = [control, target]`` --
the admitted range-view control (``[C, T_lidar, H, W]``, already cut to the horizon's ``num_lidar_sweeps`` and checked at admission:
C's ``lidar_ar_requests``), a zero target with the measured prefix sweep placed when a condition exists -- then
``num_lidar_items_per_sample = [2]`` and a plan with ``has_lidar``, ``condition_frame_indexes_lidar = range(prefix)`` and
``vision_temporal_position_groups = [0, 0]`` (the joint plan is built fresh: ``share_vision_temporal_positions`` stays False, the
groups say the two camera items share the temporal grid; the packer refuses both at once). The model then encodes the LiDAR items as
``get_data_and_condition`` does: ``_collect_lidar_stream`` lifts each ``[C,T,H,W]`` clip to ``[1,C,T,H,W]`` float32 on the device,
``_encode_lidar_items`` runs the LiDAR VAE per item AFTER the camera encode, and ``fps_lidar`` is ``config.lidar_fps`` per sample in the
model's tensor dtype (omni_mot_model.py ``get_data_and_condition``). The route's prep does the same on the ``GenerationDataClean`` and
plans the camera arm already built (``ar_inputs``), with ``lidar`` = the admission's ``LidarARInputs`` (duck-typed here: the trainer
layer imports no inference type).

Declared: this route supports baseline geometry only; it does not prepare calibrated sensor poses.
The Sim-Auto student uses ``geometry_position_encoding = "baseline"``. The LiDAR
control weight is the camera control weight (legacy passes one ``control_weight`` for both sensors): a disagreement is refused.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.model.tokenizer.lidar.prefix_contract import (
    check_prefix_tokenizer,
)

#: Legacy's LiDAR clock when the config declares none (transfer.py ``_JOINT_DEFAULT_LIDAR_FPS``, prepare_joint_batch :571).
JOINT_DEFAULT_LIDAR_FPS = 10.0


def lidar_items(pipeline: Any, lidar: Any, *, control_weight: float) -> tuple[list[torch.Tensor], list[int]]:
    """``[control, target]`` as ``_collect_lidar_stream`` hands them to the LiDAR VAE (``[1,C,T,H,W]`` float32 on the device), and
    the target's clean sweep indexes; legacy's checks in legacy's order (prepare_joint_batch :571-600, build_joint_cam_lidar_batch
    :3040-3062)."""
    control = lidar.control
    if not isinstance(control, torch.Tensor) or control.ndim != 4:
        raise ValueError(f"Expected LiDAR control [C,T,H,W], got {tuple(getattr(control, 'shape', ()))}")
    lidar_fps = float(getattr(pipeline.config, "lidar_fps", None) or JOINT_DEFAULT_LIDAR_FPS)
    if float(lidar.lidar_fps) != lidar_fps:
        raise ValueError(
            f"The admitted LiDAR clock {float(lidar.lidar_fps)} Hz differs from the model's lidar_fps {lidar_fps} Hz (RF-032-4 J4)."
        )
    sweeps = int(lidar.num_lidar_sweeps)
    if control.shape[1] != sweeps:
        raise ValueError(f"Joint LiDAR control needs {sweeps} sweeps, got {control.shape[1]}.")
    if float(lidar.control_weight) != float(control_weight):
        raise ValueError(
            "The LiDAR control weight must equal the camera control weight: legacy passes one control_weight for both sensors "
            f"(got {float(lidar.control_weight)} vs {float(control_weight)}; RF-032-4 J4)."
        )
    control = control.float()  # :3047 (the padding to num_lidar_sweeps is a no-op after the sweep check above)
    target = torch.zeros_like(control)
    indexes: list[int] = []
    condition = lidar.condition
    if condition is not None:
        check_prefix_tokenizer(getattr(pipeline, "tokenizer_lidar_gen", None))  # transfer.py :573-576
        # prepare_joint_batch :598-600: exactly one finite sweep on the control's grid; then the builder's prefix rule :3049-3056
        if condition.shape != control[:, :1].shape or not torch.isfinite(condition).all():
            raise ValueError("LiDAR prefix must be a finite sweep with the same channels and spatial shape as control.")
        if (
            condition.ndim != 4
            or condition.shape[0] != control.shape[0]
            or condition.shape[2:] != control.shape[2:]
            or not 0 < condition.shape[1] < sweeps
        ):
            raise ValueError("LiDAR condition must match control channels/grid and be a nonempty, proper prefix")
        prefix = condition.shape[1]
        target[:, :prefix] = condition.to(target)
        indexes = list(range(prefix))
    items = [item.to(**pipeline.tensor_kwargs_fp32)[None] for item in (control, target)]  # each [1,C,T,H,W] float32
    return items, indexes


def with_joint_lidar(
    pipeline: Any,
    data: GenerationDataClean,
    plans: list[SequencePlan],
    lidar: Any,
    *,
    control_weight: float,
) -> tuple[GenerationDataClean, list[SequencePlan]]:
    """The camera arm's data and plan with the LiDAR pair encoded and the joint plan flags (one sample)."""
    if getattr(pipeline.config, "geometry_position_encoding", "baseline") != "baseline":
        raise NotImplementedError(
            "A joint camera + LiDAR sample with non-baseline geometry is not supported on this route: "
            "its prep does not carry calibrated sensor poses."
        )
    if len(plans) != 1 or data.batch_size != 1:
        raise ValueError("The joint LiDAR prep takes exactly one sample.")
    items, indexes = lidar_items(pipeline, lidar, control_weight=control_weight)
    latents = pipeline._encode_lidar_items(items)  # after the camera encode, as get_data_and_condition orders them
    lidar_fps = float(getattr(pipeline.config, "lidar_fps", None) or JOINT_DEFAULT_LIDAR_FPS)
    fps_lidar = torch.full((data.batch_size,), lidar_fps, dtype=torch.float32).to(**pipeline.tensor_kwargs)
    data = dataclasses.replace(data, x0_tokens_lidar=list(latents), num_lidar_items_per_sample=[2], fps_lidar=fps_lidar)
    plan = dataclasses.replace(
        plans[0],
        has_lidar=True,
        condition_frame_indexes_lidar=indexes,
        share_vision_temporal_positions=False,
        vision_temporal_position_groups=[0, 0],
    )
    return data, [plan]

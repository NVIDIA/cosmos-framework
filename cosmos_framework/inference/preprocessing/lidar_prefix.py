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
"""LiDAR prefix conditioning on the multiview causal arm (retirement row 2, map item 3b): legacy's measured-prefix loaders over the
route's rangemap readers.

Legacy reads the prefix at load time in the causal entry: ``_load_joint_lidar_condition`` (transfer.py:557-583; ``lidar.condition_path``
with ``lidar.num_conditional_sweeps``) over ``load_lidar_condition`` (:586-634; a MADS ``lidar_rangemap.tar`` read with measured intensity
and matched to the control's source ids, or a metric ``.pt`` clip that is refused beside an id-carrying control), then the prepared-tensor
arm ``num_lidar_condition_frames=1`` + ``lidar_condition_path`` (inference_simulation.py:593-597: the control reader with
``max_frames=1``). The two tokenizer facts legacy checks first (:573-576, a temporally causal LiDAR tokenizer with temporal compression
1) are the constructed tokenizer's; the route checks the published compression here when the snapshot is at hand and both facts on the
loaded tokenizer in the prep arm (``trainer/pipelines/interactive/ar_lidar_inputs``), with legacy's texts and check from the
tokenizer's own owner (``model/tokenizer/lidar/prefix_contract``), so neither layer imports the other for them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from cosmos_framework.data.tokenizer.lidar.preprocessing import (
    list_rangemap_sweep_ids,
    load_prepared_lidar_video_3ch,
)
from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig
from cosmos_framework.inference.preprocessing.lidar_ar_requests import (
    _LIDAR_TENSOR_SUFFIXES,
    _as_lidar_control_uri,
    _lidar_control_suffix,
    conform_lidar_control_width,
    load_lidar_transfer_control,
)
from cosmos_framework.model.tokenizer.lidar.prefix_contract import (  # noqa: F401 -- re-exported texts
    CAUSAL_TOKENIZER_TEXT,
    TEMPORAL_COMPRESSION_TEXT,
)

PREFIX_COUNT_TEXT = "lidar.num_conditional_sweeps must leave at least one sweep to generate"
"""transfer.py:569."""


def load_lidar_condition(
    condition_path: str | Path,
    *,
    count: int,
    range_projection: LidarRangeProjectionConfig,
    control_frame_ids: torch.Tensor | None,
) -> torch.Tensor:
    """Load measured prefix sweeps, preserving intensity and checking control alignment (transfer.py:586-634).

    A tensor clip has no source IDs and can only be paired with a control that also has no IDs.
    """
    if count < 1:
        raise ValueError("LiDAR condition count must be positive")
    path = _as_lidar_control_uri(condition_path)
    projection = range_projection
    if _lidar_control_suffix(path) == ".tar":
        if control_frame_ids is None:
            selected_ids = list_rangemap_sweep_ids(path)[:count]
        else:
            selected_ids = control_frame_ids[:count].tolist()
        if len(selected_ids) != count:
            raise ValueError(f"LiDAR condition {path} needs {count} sweeps, got {len(selected_ids)}")
        clip, frame_ids = load_prepared_lidar_video_3ch(
            path,
            min_source_frame_id=selected_ids[0],
            max_source_frame_id=selected_ids[-1],
            prepend_first_frame=False,
            range_projection=projection,
            with_intensity=True,
        )  # clip: [3,T_prefix,H,W]
        if list(frame_ids) != selected_ids:
            raise ValueError(f"LiDAR condition source IDs {frame_ids} do not match control prefix {selected_ids}")
    elif _lidar_control_suffix(path) in _LIDAR_TENSOR_SUFFIXES:
        # A tensor clip records no source IDs, so nothing ties it to the window the control
        # covers. Where the control does carry IDs the mismatch is unprovable rather than
        # absent, and a prefix from an unrelated drive would be conditioned on in silence.
        if control_frame_ids is not None:
            raise ValueError(
                f"LiDAR condition {path} is a tensor clip, which records no source frame IDs, but the "
                "control was read from a .tar that does. Supply the condition as a .tar so its sweeps "
                "can be matched to the control prefix."
            )
        clip, _ = load_lidar_transfer_control(path, max_frames=count, range_projection=projection)  # [3,T_prefix,H,W]
    else:
        raise ValueError("lidar.condition_path must be a metric 3-channel .pt clip or a MADS lidar_rangemap .tar")
    if clip.shape[0] != 3 or clip.shape[1] != count:
        raise ValueError(f"LiDAR condition must contain [3,{count},H,W], got {tuple(clip.shape)}")
    return clip  # [3,T_prefix,H,W]; callers conform/undo model width as needed


def joint_lidar_condition(
    lidar: Any,
    *,
    num_lidar_sweeps: int,
    control_frame_ids: torch.Tensor | None,  # [T]
    range_projection: LidarRangeProjectionConfig,
    published_temporal_compression: int | None = None,
) -> torch.Tensor | None:  # [3,T_prefix,H,W_model]
    """Read measured target sweeps with training's metric projection and real intensity (transfer.py:557-583).

    ``published_temporal_compression`` is the bundled tokenizer's declared factor when the snapshot is at hand (loading/lidar.py); the
    constructed tokenizer's causality and factor are checked again in the prep arm, where the route holds the tokenizer.
    """
    if getattr(lidar, "condition_path", None) is None:
        return None
    count = int(lidar.num_conditional_sweeps)
    if not 0 < count < num_lidar_sweeps:
        raise ValueError(PREFIX_COUNT_TEXT)
    if published_temporal_compression is not None and int(published_temporal_compression) != 1:
        raise ValueError(TEMPORAL_COMPRESSION_TEXT)
    clip = load_lidar_condition(
        lidar.condition_path, count=count, range_projection=range_projection, control_frame_ids=control_frame_ids
    )
    return conform_lidar_control_width(
        clip, range_projection=range_projection, control_path=_as_lidar_control_uri(lidar.condition_path)
    )  # [3,T_prefix,H,W_model]


def prepared_lidar_condition(
    lidar_condition_path: str | Path, *, range_projection: LidarRangeProjectionConfig
) -> torch.Tensor:  # [3,1,H,W_model]
    """The prepared-tensor arm (inference_simulation.py:593-597): only the requested initial target sweep is read, through the control
    reader with ``max_frames=1``; the future ground truth stays zero even when the tensor holds a complete clip."""
    path = _as_lidar_control_uri(lidar_condition_path)
    clip, _ = load_lidar_transfer_control(path, max_frames=1, range_projection=range_projection)
    return conform_lidar_control_width(clip, range_projection=range_projection, control_path=path)

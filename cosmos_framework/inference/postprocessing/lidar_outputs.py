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

"""Original metric LiDAR artifact writer, independent of the AR/session driver.

``packages/cosmos3/cosmos3/transfer.py::save_lidar_range_view`` is retained whole;
only imports point at the already canonical preprocessing, validity and smoothing
owners. Preview/BEV rendering remains with its existing visualization owner.
"""

from pathlib import Path

import torch
from safetensors.torch import save_file

from cosmos_framework.data.tokenizer.lidar.postprocessing import (
    DEFAULT_RANGE_SMOOTHING,
    smooth_metric_range,
    validity_mask,
)
from cosmos_framework.data.tokenizer.lidar.preprocessing import undo_model_width_transform
from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig


def save_lidar_range_view(
    output_video: torch.Tensor,  # [B,3,T,H,W_model]
    output_file: Path,
    *,
    range_projection: LidarRangeProjectionConfig,
    frame_ids: torch.Tensor | None = None,  # [T]
) -> Path:
    """Save decoded range, intensity, and the source frame ID for each sweep.

    The range map is filtered by ``DEFAULT_RANGE_SMOOTHING`` before it is written,
    because everything that reads this file unprojects it, and per-ray error only
    becomes visible -- as scatter along the ray, and as frame-to-frame jitter in a
    temporal metric -- once the rays are points. Filtering here rather than in each
    reader is what keeps the evaluated geometry the same as the previewed one.
    """
    if output_video.ndim != 5 or output_video.shape[0] != 1 or output_video.shape[1] != 3:
        raise ValueError(f"Expected decoded LiDAR [1,3,T,H,W], got {tuple(output_video.shape)}")
    if frame_ids is None:
        raise ValueError("frame_ids are required for generated LiDAR artifacts")
    semantic = undo_model_width_transform(  # [3,T,H,W_semantic]
        output_video[0], range_projection=range_projection
    )
    range_m = semantic[0].detach().float()  # [T,H,W]
    intensity = semantic[1].detach().float()  # [T,H,W]
    validity = validity_mask(semantic[2].detach().float(), threshold=range_projection.validity_threshold)  # [T,H,W]
    validity &= torch.isfinite(range_m)  # [T,H,W]
    validity &= (range_m >= range_projection.min_range_m) & (range_m <= range_projection.max_range_m)  # [T,H,W]
    if DEFAULT_RANGE_SMOOTHING is not None:
        # Run on the semantic canvas, not the model width: the filter wraps in azimuth
        # and that wrap is only a sensor neighbourhood once the width transform is undone.
        range_m, validity = smooth_metric_range(range_m, validity, smoothing=DEFAULT_RANGE_SMOOTHING)
    # Smoothing can move a boundary value one float32 ULP outside the physical range;
    # clamp that numerical drift without overriding the filter's support-based validity.
    range_m = range_m.clamp(min=range_projection.min_range_m, max=range_projection.max_range_m)  # [T,H,W]
    range_m = torch.where(validity, range_m, torch.zeros_like(range_m)).cpu().contiguous()  # [T,H,W]
    intensity = torch.where(  # [T,H,W]
        validity & torch.isfinite(intensity), intensity.clamp(0.0, 1.0), torch.zeros_like(intensity)
    ).cpu()
    intensity = intensity.to(dtype=torch.float16)  # [T,H,W]
    intensity = intensity.contiguous()  # [T,H,W]
    tensors = {
        "range_m": range_m,
        "intensity": intensity,
    }
    frame_ids = frame_ids.detach().to(device="cpu", dtype=torch.int64).contiguous()  # [T]
    if frame_ids.ndim != 1 or frame_ids.shape[0] != range_m.shape[0]:
        raise ValueError(f"frame_ids must have shape [{range_m.shape[0]}], got {tuple(frame_ids.shape)}")
    if frame_ids.numel() > 1 and not bool(torch.all(frame_ids[1:] > frame_ids[:-1])):
        raise ValueError("frame_ids must be strictly increasing")
    tensors["frame_ids"] = frame_ids

    output_file.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, output_file)
    return output_file

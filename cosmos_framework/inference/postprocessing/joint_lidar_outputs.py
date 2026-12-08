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

"""Native LiDAR latent decode and metric-artifact output, independent of request admission.

The caller extracts native LiDAR target latents;
this adapter introduces no sampler or result schema. The caller has already selected
the single output owner; distributed decode partitioning remains with its existing owner.
"""

from collections.abc import Sequence
from pathlib import Path

import torch

from cosmos_framework.contracts.model import OmniCompositionPort
from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig
from cosmos_framework.inference.postprocessing.lidar_outputs import save_lidar_range_view


def save_lidar_latent_outputs(
    pipeline: OmniCompositionPort,
    latents: Sequence[torch.Tensor],
    files: Sequence[Path],
    *,
    range_projection: LidarRangeProjectionConfig,
    frame_ids: Sequence[torch.Tensor],
) -> list[Path]:
    """Decode native target latents and retain their source sweep IDs in metric artifacts."""
    if not latents or len(latents) != len(files) or len(latents) != len(frame_ids):
        raise ValueError("Provide one LiDAR latent, artifact path and source sweep ID list per sample.")
    outputs = []
    for latent, path, ids in zip(latents, files, frame_ids, strict=True):
        if latent.ndim == 4:
            latent = latent[None]
        decoded = pipeline.decode_lidar(latent).cpu()
        outputs.append(save_lidar_range_view(decoded, path, range_projection=range_projection, frame_ids=ids))
    return outputs

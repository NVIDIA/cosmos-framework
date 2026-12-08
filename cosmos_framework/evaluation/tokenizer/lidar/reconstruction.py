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

"""Encode/decode one evaluation clip and reduce its frames to clip scores.

Aggregation follows LiDARBench's convention: frame scores are averaged within a
clip, then clip scores are averaged across the corpus without weighting. Every
clip therefore counts once regardless of how many returns it holds, so a dense
urban sweep cannot outvote a sparse highway one.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cosmos_framework.data.tokenizer.lidar.preprocessing import (
    list_rangemap_sweep_ids,
    load_prepared_lidar_video_3ch,
    undo_model_width_transform,
)
from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig
from cosmos_framework.evaluation.tokenizer.lidar.metrics import (
    DEFAULT_CHAMFER_MAX_POINTS,
    FrameScores,
    score_frame,
    unproject_frame,
)
from cosmos_framework.evaluation.tokenizer.lidar.versions import TokenizerVersion
from cosmos_framework.model.tokenizer.lidar.normalization import metric_lidar_to_network
from cosmos_framework.runtime.manifests.lidar_tokenizer_v0 import LidarTokenizerV0Interface
from cosmos_framework.runtime.manifests.lidar_tokenizer_v1 import LidarTokenizerV1Interface

# The tokenizers train on 9-frame clips (8 source sweeps plus a duplicated
# frame 0), so a 9-sweep window keeps the causal 3D bottleneck in the temporal
# regime it was fitted in.
DEFAULT_FRAMES_PER_CLIP = 9

# Either published inference interface. They expose the same encode/decode
# contract, which is what lets one runner score every version.
LidarTokenizer = LidarTokenizerV0Interface | LidarTokenizerV1Interface


@dataclass(frozen=True)
class ClipScores:
    """One clip's frame-averaged scores.

    ``chamfer_m`` is ``None`` when no frame in the clip produced two nonempty
    point clouds, which keeps an unscorable clip out of the Chamfer mean
    instead of contributing a substitute value.
    """

    sample_id: str
    frames: int
    reference_rays: int
    range_mae_m: float
    range_median_ae_m: float
    depth_abs_rel: float
    chamfer_m: float | None
    validity_iou: float
    reference_points: int
    reconstructed_points: int


# Azimuth grid the real sweep is projected onto before Chamfer sees it. One
# fixed grid for every version is what keeps the Chamfer column on a single
# scale, and 1800 is V1's ray count: the reference then holds the sensor's
# nearest return in each of the bins a V1 tokenizer is asked to reproduce,
# rather than the 3600 native columns it was never given.
CHAMFER_REFERENCE_WIDTH = 1800


def chamfer_reference_projection(span: LidarRangeProjectionConfig) -> LidarRangeProjectionConfig:
    """The 128x1800 Chamfer reference contract, carrying ``span``'s metric bounds."""
    return LidarRangeProjectionConfig(
        semantic_width=CHAMFER_REFERENCE_WIDTH,
        model_width=CHAMFER_REFERENCE_WIDTH,
        min_range_m=span.min_range_m,
        max_range_m=span.max_range_m,
    )


def select_sweep_ids(
    rangemap_path: Path,
    *,
    frames: int,
    offset: int = 0,
) -> list[int]:
    """Pick a contiguous window of source-frame IDs from a clip's rangemap.

    MADS stores 10 Hz sweeps on a 30 FPS frame-ID clock, so the IDs are 0, 3,
    6, ... rather than consecutive. The window is chosen by sweep ordinal and
    converted back to an ID interval, which is what the loaders take.
    """
    if frames < 1:
        raise ValueError(f"frames must be positive, got {frames}")
    if offset < 0:
        raise ValueError(f"offset must not be negative, got {offset}")
    available = list_rangemap_sweep_ids(rangemap_path)
    if len(available) < offset + frames:
        raise ValueError(
            f"{rangemap_path.name}: needs {offset + frames} sweeps for offset={offset} "
            f"frames={frames}, but the clip holds {len(available)}"
        )
    return available[offset : offset + frames]


def load_reference_video(
    rangemap_path: Path,
    sweep_ids: list[int],
    *,
    range_projection: LidarRangeProjectionConfig,
) -> torch.Tensor:  # returns [3,T,H,W_model]
    """Load the selected sweeps as a tokenizer input clip on ``range_projection``."""
    if not sweep_ids:
        raise ValueError("sweep_ids must not be empty")
    video, selected_ids = load_prepared_lidar_video_3ch(
        rangemap_path,
        min_source_frame_id=min(sweep_ids),
        max_source_frame_id=max(sweep_ids),
        # Frame 0 is duplicated only as a training-time convention; an
        # evaluation clip scores the sweeps the sensor actually recorded.
        prepend_first_frame=False,
        range_projection=range_projection,
    )
    if selected_ids != sweep_ids:
        raise ValueError(f"{rangemap_path.name}: selected sweeps {selected_ids} do not match the requested {sweep_ids}")
    return video


def chamfer_reference_clouds(
    rangemap_path: Path,
    sweep_ids: list[int],
    *,
    span: LidarRangeProjectionConfig,
) -> list[np.ndarray]:  # returns T arrays of [N,3]
    """Unproject the selected sweeps onto the 128x1800 Chamfer reference grid.

    Shared by every tokenizer version scored on this clip, so the Chamfer
    reference is loaded once rather than once per version.
    """
    projection = chamfer_reference_projection(span)
    video = load_reference_video(rangemap_path, sweep_ids, range_projection=projection)  # [3,T,H,W]
    _, valid = metric_lidar_to_network(
        video.unsqueeze(0),
        min_range=projection.min_range_m,
        max_range=projection.max_range_m,
    )  # [1,1,T,H,W]
    range_m = video[0]  # [T,H,W]
    valid_frames = valid[0, 0]  # [T,H,W]
    return [
        unproject_frame(range_m[index], valid_frames[index], range_projection=projection)
        for index in range(range_m.shape[0])
    ]


def _reconstruct(
    tokenizer: LidarTokenizer,
    video: torch.Tensor,  # [3,T,H,W_model]
    *,
    range_projection: LidarRangeProjectionConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Round-trip one clip and return semantic-grid reference, range, validity.

    The decode is unmasked, so channel 0 holds a range prediction for every ray
    and the returned validity is the mask head's raw probability. Both the
    reference and the reconstruction are then moved onto the physical semantic
    grid, which for V0 means the same nearest resize is applied to each side and
    the per-ray comparison stays aligned.
    """
    batched = video.unsqueeze(0)  # [1,3,T,H,W_model]
    latent = tokenizer.encode(batched)  # [1,C,T,h,w]
    output, validity = tokenizer.decode(latent, return_validity=True, apply_mask=False)
    if validity is None:
        raise RuntimeError("tokenizer decode did not return a validity channel")

    _, reference_valid = metric_lidar_to_network(
        batched.to(device=output.device, dtype=output.dtype),
        min_range=range_projection.min_range_m,
        max_range=range_projection.max_range_m,
    )  # [1,1,T,H,W_model]

    reference = undo_model_width_transform(
        torch.cat((video.to(device=output.device, dtype=output.dtype), reference_valid[0]), dim=0),
        range_projection=range_projection,
    )  # [4,T,H,W_semantic]
    reconstruction = undo_model_width_transform(
        torch.cat((output[0, :1], validity[0]), dim=0),
        range_projection=range_projection,
    )  # [2,T,H,W_semantic]
    # Scoring runs on the CPU, and releasing the decode here keeps a long clip
    # from holding two copies of the range view in device memory.
    reference = reference.detach().to(device="cpu", dtype=torch.float32)
    reconstruction = reconstruction.detach().to(device="cpu", dtype=torch.float32)
    return reference[0], reference[3], reconstruction


def score_clip(
    tokenizer: LidarTokenizer,
    version: TokenizerVersion,
    *,
    sample_id: str,
    rangemap_path: Path,
    sweep_ids: list[int],
    chamfer_clouds: list[np.ndarray],
    chamfer_max_points: int = DEFAULT_CHAMFER_MAX_POINTS,
) -> ClipScores:
    """Load one clip on this version's canvas, then round-trip and score it."""
    video = load_reference_video(
        rangemap_path,
        sweep_ids,
        range_projection=version.range_projection,
    )  # [3,T,H,W_model]
    return score_prepared_clip(
        tokenizer,
        version,
        sample_id=sample_id,
        video=video,
        chamfer_clouds=chamfer_clouds,
        chamfer_max_points=chamfer_max_points,
    )


def score_prepared_clip(
    tokenizer: LidarTokenizer,
    version: TokenizerVersion,
    *,
    sample_id: str,
    video: torch.Tensor,  # [3,T,H,W_model]
    chamfer_clouds: list[np.ndarray],
    chamfer_max_points: int = DEFAULT_CHAMFER_MAX_POINTS,
) -> ClipScores:
    """Encode, decode, and score every frame of an already-prepared clip."""
    if len(chamfer_clouds) != video.shape[1]:
        raise ValueError(f"{sample_id}: {len(chamfer_clouds)} Chamfer reference clouds for {video.shape[1]} frames")
    reference_range, reference_valid, reconstruction = _reconstruct(
        tokenizer,
        video,
        range_projection=version.range_projection,
    )
    threshold = float(tokenizer.validity_threshold)
    reconstruction_range = reconstruction[0]  # [T,H,W]
    reconstruction_valid = reconstruction[1] >= threshold  # [T,H,W]

    frames: list[FrameScores] = []
    for index in range(reference_range.shape[0]):
        frames.append(
            score_frame(
                reference_range[index],
                reference_valid[index] > 0.5,
                reconstruction_range[index],
                reconstruction_valid[index],
                chamfer_reference_points=chamfer_clouds[index],
                range_projection=version.range_projection,
                chamfer_max_points=chamfer_max_points,
                # Seeded per frame rather than per run, so a clip scores the
                # same whether it is evaluated alone or inside the full corpus.
                chamfer_seed=2 * index,
            )
        )
    return reduce_frames(sample_id, frames)


def _mean(values: list[float]) -> float:
    return float(statistics.fmean(values))


def reduce_frames(sample_id: str, frames: list[FrameScores]) -> ClipScores:
    """Average a clip's frame scores, skipping frames with no Chamfer support."""
    if not frames:
        raise ValueError(f"{sample_id}: no frames were scored")
    chamfers = [frame.chamfer_m for frame in frames if frame.chamfer_m is not None]
    return ClipScores(
        sample_id=sample_id,
        frames=len(frames),
        reference_rays=int(round(_mean([float(frame.reference_rays) for frame in frames]))),
        range_mae_m=_mean([frame.range_mae_m for frame in frames]),
        range_median_ae_m=_mean([frame.range_median_ae_m for frame in frames]),
        depth_abs_rel=_mean([frame.depth_abs_rel for frame in frames]),
        chamfer_m=_mean(chamfers) if chamfers else None,
        validity_iou=_mean([frame.validity_iou for frame in frames]),
        reference_points=int(round(_mean([float(frame.reference_points) for frame in frames]))),
        reconstructed_points=int(round(_mean([float(frame.reconstructed_points) for frame in frames]))),
    )


def reduce_clips(clips: list[ClipScores]) -> dict[str, float | int | None]:
    """Average clip scores across the corpus without weighting."""
    if not clips:
        raise ValueError("no clips were scored")
    chamfers = [clip.chamfer_m for clip in clips if clip.chamfer_m is not None]
    return {
        "clips": len(clips),
        "frames": sum(clip.frames for clip in clips),
        "range_mae_m": _mean([clip.range_mae_m for clip in clips]),
        "range_median_ae_m": _mean([clip.range_median_ae_m for clip in clips]),
        "depth_abs_rel": _mean([clip.depth_abs_rel for clip in clips]),
        "chamfer_m": _mean(chamfers) if chamfers else None,
        "chamfer_clips": len(chamfers),
        "validity_iou": _mean([clip.validity_iou for clip in clips]),
        "reference_points": int(round(_mean([float(clip.reference_points) for clip in clips]))),
        "reconstructed_points": int(round(_mean([float(clip.reconstructed_points) for clip in clips]))),
    }

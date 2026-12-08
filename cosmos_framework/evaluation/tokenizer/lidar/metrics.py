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

"""Per-frame reconstruction metrics for a LiDAR tokenizer range view.

Every metric is scored on the *semantic* range grid -- the physical azimuth
canvas the projection declares -- not the tokenizer's model canvas, matching
where LiDARBench and Hyperion score their artifacts.

Two different validity conventions are deliberately used, because the range
head and the mask head answer different questions:

* ``range_mae_m``, ``range_median_ae_m`` and ``depth_abs_rel`` score the range
  head over the rays the encoder was actually given a return on. They read an
  *unmasked* decode, so a ray the mask head decided to drop still contributes
  its range error rather than silently leaving the population. Otherwise a
  tokenizer could improve its range score by predicting fewer returns.
* ``chamfer_m`` scores the point cloud a consumer actually receives, so it
  reads the *masked* decode: a dropped ray contributes no point.

``validity_iou`` reports the mask head on its own, which is what separates a
Chamfer regression caused by geometry from one caused by ray drop.

The two families also differ in what they are measured against, which is what
makes the comparison across tokenizer versions meaningful:

* the per-ray metrics need pixel correspondence, so each version is scored
  against the reference *on its own canvas* -- the sweep that version was
  handed. They isolate reconstruction fidelity from canvas choice.
* Chamfer needs no correspondence, so every version is scored against the same
  real sweep on one fixed 128x1800 grid, whatever canvas the version itself
  was handed. Holding that reference fixed is what keeps the column comparable
  across canvases. Putting it at 1800 rather than the sensor's native 3600
  means a V1 tokenizer is asked to reproduce the returns it was actually shown,
  so the number reads as round-trip geometry error; V0, whose canvas carries
  1200 rays, is still charged for the resolution it drops below the reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import KDTree

from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig
from cosmos_framework.model.tokenizer.lidar.geometry import range_map_to_xyz

# Chamfer is quadratic in the point count through its nearest-neighbor queries,
# so both sides are capped at the same budget. The cap has to be identical
# across versions for the scores to be comparable: a smaller cloud leaves its
# neighbors farther away and reads as a worse Chamfer distance.
DEFAULT_CHAMFER_MAX_POINTS = 50_000


@dataclass(frozen=True)
class FrameScores:
    """Reconstruction scores for one range-view frame.

    ``chamfer_m`` is ``None`` when either side decoded to an empty point cloud,
    because Chamfer distance is undefined there. That is reported as missing
    coverage rather than folded into the mean as a zero or a fixed penalty.
    """

    reference_rays: int
    range_mae_m: float
    range_median_ae_m: float
    depth_abs_rel: float
    chamfer_m: float | None
    validity_iou: float
    # Point counts before the Chamfer cap, so a run records the density the two
    # clouds actually had rather than the budget they were thinned to.
    reference_points: int
    reconstructed_points: int


def _as_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().to(device="cpu", dtype=torch.float64).numpy()


def range_errors(
    reference_range_m: torch.Tensor,  # [H,W]
    reconstruction_range_m: torch.Tensor,  # [H,W]
    reference_valid: torch.Tensor,  # [H,W]
) -> tuple[float, float, float]:
    """Return ``(mae, median_ae, abs_rel)`` in metres over the reference's rays.

    ``abs_rel`` is the standard depth relative error, ``mean(|pred - gt| / gt)``,
    which is well defined here because a reference ray inside the sensor's
    metric band is at least ``min_range_m`` away and therefore never zero.
    """
    if reference_range_m.shape != reconstruction_range_m.shape:
        raise ValueError(
            f"reference and reconstruction must share one shape, got "
            f"{tuple(reference_range_m.shape)} and {tuple(reconstruction_range_m.shape)}"
        )
    if reference_valid.shape != reference_range_m.shape:
        raise ValueError(
            f"reference_valid must match the range shape {tuple(reference_range_m.shape)}, "
            f"got {tuple(reference_valid.shape)}"
        )
    valid = reference_valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        raise ValueError("range_errors requires at least one valid reference ray")
    reference = reference_range_m.to(dtype=torch.float64)[valid]  # [N]
    reconstruction = reconstruction_range_m.to(dtype=torch.float64)[valid]  # [N]
    if bool((reference <= 0).any()):
        raise ValueError("valid reference rays must carry a positive metric range")
    absolute_error = (reconstruction - reference).abs()  # [N]
    return (
        float(absolute_error.mean()),
        # ``quantile`` rather than ``median``, which on an even ray count returns
        # the lower of the two central values instead of their midpoint.
        float(absolute_error.quantile(0.5)),
        float((absolute_error / reference).mean()),
    )


def validity_iou(
    reference_valid: torch.Tensor,  # [H,W]
    reconstruction_valid: torch.Tensor,  # [H,W]
) -> float:
    """Intersection over union of the two ray-validity masks.

    A frame in which neither side keeps a single ray scores 1.0: the two masks
    agree exactly, and calling that undefined would drop the frame over an
    agreement rather than a disagreement.
    """
    if reference_valid.shape != reconstruction_valid.shape:
        raise ValueError(
            f"validity masks must share one shape, got "
            f"{tuple(reference_valid.shape)} and {tuple(reconstruction_valid.shape)}"
        )
    reference = reference_valid.to(dtype=torch.bool)
    reconstruction = reconstruction_valid.to(dtype=torch.bool)
    union = int((reference | reconstruction).sum())
    if union == 0:
        return 1.0
    return float(int((reference & reconstruction).sum()) / union)


def _subsample(points: np.ndarray, *, max_points: int, seed: int) -> np.ndarray:
    """Cap a ``[N,3]`` cloud deterministically for the given seed."""
    if points.shape[0] <= max_points:
        return points
    generator = np.random.default_rng(seed)
    selected = generator.choice(points.shape[0], size=max_points, replace=False)  # [max_points]
    return points[selected]


def symmetric_chamfer_distance(
    first_points: np.ndarray,  # [N,3]
    second_points: np.ndarray,  # [M,3]
) -> float:
    """Exact symmetric Chamfer distance in the coordinate units of the inputs.

    Averages the two one-sided mean nearest-neighbor distances and halves the
    result, which is the same definition Vehicle CTC uses in LiDARBench so a
    number here can be read on the same scale.
    """
    for name, points in (("first_points", first_points), ("second_points", second_points)):
        if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
            raise ValueError(f"{name} must have nonempty shape [N,3], got {points.shape}")
        if not np.isfinite(points).all():
            raise ValueError(f"{name} must contain only finite coordinates")
    first_tree = KDTree(first_points)
    second_tree = KDTree(second_points)
    first_to_second = second_tree.query(first_points, k=1, p=2, eps=0.0, workers=-1)[0]  # [N]
    second_to_first = first_tree.query(second_points, k=1, p=2, eps=0.0, workers=-1)[0]  # [M]
    return float(0.5 * (first_to_second.mean() + second_to_first.mean()))


def unproject_frame(
    range_m: torch.Tensor,  # [H,W]
    valid: torch.Tensor,  # [H,W]
    *,
    range_projection: LidarRangeProjectionConfig,
) -> np.ndarray:  # returns [N,3]
    """Unproject one semantic-grid frame to sensor-frame XYZ in metres."""
    xyz, _ = range_map_to_xyz(
        _as_numpy(range_m).astype(np.float32),
        _as_numpy(valid).astype(bool),
        range_projection=range_projection,
    )  # [N,3], [N]
    return xyz


def score_frame(
    reference_range_m: torch.Tensor,  # [H,W]
    reference_valid: torch.Tensor,  # [H,W]
    reconstruction_range_m: torch.Tensor,  # [H,W]
    reconstruction_valid: torch.Tensor,  # [H,W]
    *,
    chamfer_reference_points: np.ndarray,  # [N,3]
    range_projection: LidarRangeProjectionConfig,
    chamfer_max_points: int = DEFAULT_CHAMFER_MAX_POINTS,
    chamfer_seed: int = 0,
) -> FrameScores:
    """Score one frame's range view against its reference.

    ``reference_range_m`` and ``reference_valid`` are on this version's own
    canvas and drive the per-ray metrics. ``chamfer_reference_points`` is the
    real sweep unprojected on the fixed 128x1800 reference grid and is what
    Chamfer compares against, so the Chamfer column is on one common scale for
    every version.

    ``reconstruction_range_m`` is the unmasked decode, so every ray carries a
    range prediction; ``reconstruction_valid`` is the mask head's decision at
    the configured validity threshold and selects the points Chamfer sees.
    """
    if chamfer_max_points <= 0:
        raise ValueError(f"chamfer_max_points must be positive, got {chamfer_max_points}")
    if chamfer_reference_points.ndim != 2 or chamfer_reference_points.shape[1] != 3:
        raise ValueError(f"chamfer_reference_points must have shape [N,3], got {chamfer_reference_points.shape}")
    mae, median_ae, abs_rel = range_errors(
        reference_range_m,
        reconstruction_range_m,
        reference_valid,
    )
    reconstructed_points = unproject_frame(
        reconstruction_range_m,
        reconstruction_valid,
        range_projection=range_projection,
    )  # [M,3]
    chamfer: float | None = None
    if chamfer_reference_points.shape[0] and reconstructed_points.shape[0]:
        # Distinct seeds per side so the two clouds are thinned independently,
        # and both derived from the frame's seed so a rerun reproduces them.
        chamfer = symmetric_chamfer_distance(
            _subsample(chamfer_reference_points, max_points=chamfer_max_points, seed=chamfer_seed),
            _subsample(reconstructed_points, max_points=chamfer_max_points, seed=chamfer_seed + 1),
        )
    return FrameScores(
        reference_rays=int(reference_valid.to(dtype=torch.bool).sum()),
        range_mae_m=mae,
        range_median_ae_m=median_ae,
        depth_abs_rel=abs_rel,
        chamfer_m=chamfer,
        validity_iou=validity_iou(reference_valid, reconstruction_valid),
        reference_points=int(chamfer_reference_points.shape[0]),
        reconstructed_points=int(reconstructed_points.shape[0]),
    )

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

"""Task-space RGB codecs shared by benchmark data generation and evaluation.

These are the Cosmos-Vision production codecs (VisionBanana conventions,
arXiv:2604.20329). Evaluation and the S3 benchmark bundle were produced with
exactly these mappings; do not change constants or anchor orders, or scores
stop being comparable with the published reference table.

Depth codec: metric depth ``d`` -> Barron power transform
``t = 1 - (1 + d/c)^-lam`` in [0, 1) -> CONTINUOUS interpolation of ``t`` along
a piecewise-linear color path (the edges of the RGB cube for "rainbow8") ->
8-bit RGB. Decode projects each pixel onto the nearest path segment and inverts
the interpolation, then the Barron transform. The mapping is continuous; the
only quantization is 8-bit RGB storage (~11 bits of effective depth precision
for rainbow8, not 256 levels).

Normal codec: camera-space unit normals (+x right, +y up, +z toward camera),
``RGB = (n + 1) / 2 * 255``; decode inverts and renormalizes. Invalid pixels
are written as black, a deliberate out-of-gamut sentinel.

Segmentation palette: class id 0 is black (ignore/background); ids 1..N get
visually distinct colors, seeded with a fixed 40-color named palette and
extended by farthest-point sampling over the RGB grid.
"""

from __future__ import annotations

import numpy as np

# Barron-family far-field compressor t = 1 - (1 + d/c)^(-LAM). Matches
# VisionBanana's curve exactly: VB writes f(d, lambda, c) = 1-(1-d/(lambda c))^(lambda+1)
# with lambda=-3, c=10/3, algebraically identical to LAM=2, C=10 in this form.
DEPTH_LAM = 2.0
DEPTH_C = 10.0
DEPTH_DMAX = 80.0  # evaluation depth cap in meters; t(DMAX) ~= 0.988

# rainbow8 = the 8 RGB-cube corners on a black->white Hamiltonian path along cube
# edges (each consecutive pair flips exactly one channel 0<->255). The corner
# sequence is a fixed project choice; training and evaluation share it, so metric
# scores are unaffected by the specific (valid) order.
_RAINBOW8 = np.array(
    [
        [0, 0, 0],
        [255, 0, 0],
        [255, 255, 0],
        [0, 255, 0],
        [0, 255, 255],
        [0, 0, 255],
        [255, 0, 255],
        [255, 255, 255],
    ],
    dtype=np.float64,
)


def barron_forward(depth: np.ndarray, lam: float = DEPTH_LAM, c: float = DEPTH_C) -> np.ndarray:
    """Metric depth (meters) -> compressed path parameter t in [0, 1)."""
    depth = np.maximum(np.asarray(depth, np.float64), 0.0)
    return 1.0 - (1.0 + depth / c) ** (-lam)


def barron_inverse(t: np.ndarray, lam: float = DEPTH_LAM, c: float = DEPTH_C) -> np.ndarray:
    """Compressed path parameter t -> metric depth (meters)."""
    t = np.clip(np.asarray(t, np.float64), 0.0, 1.0 - 1e-9)
    return c * ((1.0 - t) ** (-1.0 / lam) - 1.0)


def colormap_anchors(name: str) -> np.ndarray:
    """(K, 3) float anchor polyline shared by encode (interpolate) and decode (project)."""
    if name in ("rainbow8", "rainbow"):
        return _RAINBOW8.copy()
    if name in ("gray", "grayscale"):
        return np.array([[0.0, 0.0, 0.0], [255.0, 255.0, 255.0]])
    raise ValueError(f"unknown evaluation colormap: {name!r} (evaluation uses 'rainbow8')")


def encode_depth(
    depth: np.ndarray,
    colormap: str = "rainbow8",
    lam: float = DEPTH_LAM,
    c: float = DEPTH_C,
    dmax: float = DEPTH_DMAX,
) -> np.ndarray:
    """Metric depth (H, W) -> RGB (H, W, 3) uint8 along the continuous color path.

    Depth is clamped to [0, dmax] (NaN -> 0, +inf -> dmax) before encoding so every
    target stays in the bijective in-spec range; out-of-range depths (sky/horizon)
    collapse to the single dmax color instead of an out-of-gamut band.
    """
    d = np.nan_to_num(np.asarray(depth, np.float64), nan=0.0, posinf=dmax, neginf=0.0)
    d = np.clip(d, 0.0, dmax)
    t = np.clip(barron_forward(d, lam, c), 0.0, 1.0)
    anchors = colormap_anchors(colormap)
    num_segments = len(anchors) - 1
    s = t * num_segments  # position along the polyline
    lo = np.clip(np.floor(s).astype(int), 0, num_segments - 1)
    frac = (s - lo)[..., None]
    rgb = anchors[lo] * (1.0 - frac) + anchors[lo + 1] * frac  # linear interp, no LUT snap
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def decode_depth(
    rgb: np.ndarray,
    colormap: str = "rainbow8",
    lam: float = DEPTH_LAM,
    c: float = DEPTH_C,
    chunk: int = 200000,
) -> np.ndarray:
    """RGB (H, W, 3) -> metric depth (H, W).

    Projects each pixel onto the nearest segment of the color path (clamped
    orthogonal projection, L2 in linear 0-255 RGB), recovers the continuous path
    parameter t, then inverts the Barron transform.
    """
    anchors = colormap_anchors(colormap).astype(np.float64)  # (K, 3)
    seg_start = anchors[:-1]  # (nseg, 3)
    seg_vec = anchors[1:] - anchors[:-1]  # (nseg, 3)
    seg_len2 = (seg_vec * seg_vec).sum(1)  # (nseg,)
    seg_len2 = np.where(seg_len2 <= 0.0, 1.0, seg_len2)
    num_segments = len(seg_start)
    flat = np.asarray(rgb).reshape(-1, 3).astype(np.float64)
    t_out = np.empty(len(flat), np.float64)
    # Bound memory by pixel-chunk size scaled to segment count (m * nseg * 3 floats).
    step = max(2000, min(chunk, 2_000_000 // max(num_segments, 1)))
    for start in range(0, len(flat), step):
        pixels = flat[start : start + step]  # (m, 3)
        u = ((pixels[:, None, :] - seg_start[None]) * seg_vec[None]).sum(2) / seg_len2[None]  # (m, nseg)
        u = np.clip(u, 0.0, 1.0)
        projection = seg_start[None] + u[..., None] * seg_vec[None]  # (m, nseg, 3)
        dist2 = ((pixels[:, None, :] - projection) ** 2).sum(2)  # (m, nseg)
        nearest = dist2.argmin(1)  # (m,)
        rows = np.arange(len(pixels))
        t_out[start : start + step] = (nearest + u[rows, nearest]) / num_segments
    return barron_inverse(t_out, lam, c).reshape(np.asarray(rgb).shape[:2])


def encode_normal(normal: np.ndarray) -> np.ndarray:
    """Unit normal (H, W, 3), VisionBanana camera frame -> RGB uint8 (H, W, 3)."""
    n = np.asarray(normal, np.float32)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.clip(norm, 1e-8, None)
    return np.clip((n * 0.5 + 0.5) * 255.0, 0, 255).round().astype(np.uint8)


def decode_normal(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 (H, W, 3) -> unit normal (H, W, 3) in the VisionBanana camera frame."""
    n = np.asarray(rgb, np.float32) / 255.0 * 2.0 - 1.0
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.clip(norm, 1e-8, None)


# The 40 named colors that seed the segmentation palette (production annotation
# palette; hex values are authoritative and must not change).
_NAMED_PALETTE_HEX = [
    "#E6194B",
    "#3CB44B",
    "#FFE119",
    "#4363D8",
    "#F58231",
    "#911EB4",
    "#42D4F4",
    "#F032E6",
    "#BFEF45",
    "#FABED4",
    "#469990",
    "#DCBEFF",
    "#9A6324",
    "#FFFAC8",
    "#800000",
    "#AAFFC3",
    "#808000",
    "#FFD8B1",
    "#000075",
    "#A9A9A9",
    "#DC143C",
    "#FFD700",
    "#40E0D0",
    "#EE82EE",
    "#FF7F50",
    "#4B0082",
    "#FA8072",
    "#F0E68C",
    "#DDA0DD",
    "#DA70D6",
    "#D2B48C",
    "#87CEEB",
    "#FF6347",
    "#6A5ACD",
    "#2E8B57",
    "#FF69B4",
    "#D2691E",
    "#4682B4",
    "#228B22",
    "#FF8C00",
]

NAMED_PALETTE_RGBS = [[int(h[i : i + 2], 16) for i in (1, 3, 5)] for h in _NAMED_PALETTE_HEX]


def distinct_palette(n: int) -> list[list[int]]:
    """n visually distinct RGB colors (deterministic), maximally separated.

    Seeds with the 40 named colors, then greedily adds colors by farthest-point
    sampling from a dense RGB grid: each new color is the grid point whose nearest
    already-chosen color is the furthest away. This maximizes the minimum pairwise
    distance so a noisy nearest-color decode is as robust as possible.
    """
    chosen = [list(c) for c in NAMED_PALETTE_RGBS[:n]]
    if len(chosen) >= n:
        return chosen[:n]
    grid = np.array(np.meshgrid(*[range(0, 256, 17)] * 3)).reshape(3, -1).T.astype(np.float64)
    grid = grid[grid.sum(1) > 24]  # drop near-black (background sentinel)
    chosen_arr = np.array(chosen, np.float64)
    dmin = np.min(((grid[:, None, :] - chosen_arr[None]) ** 2).sum(2), axis=1)
    while len(chosen) < n:
        idx = int(dmin.argmax())
        color = grid[idx]
        chosen.append([int(color[0]), int(color[1]), int(color[2])])
        dmin = np.minimum(dmin, ((grid - color) ** 2).sum(1))
    return chosen


def seg_palette(num_classes: int) -> list[list[int]]:
    """Class id -> RGB. id 0 = black (ignore/background); 1..N = distinct colors."""
    return [[0, 0, 0]] + distinct_palette(num_classes)

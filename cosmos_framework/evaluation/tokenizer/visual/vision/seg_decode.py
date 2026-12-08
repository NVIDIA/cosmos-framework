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

"""Palette-based semantic segmentation decode (Cosmos-Vision production codec).

A segmentation target is a black canvas with each class painted a distinct
palette color; decoding is per-pixel nearest-color matching against the exact
vocabulary the image was encoded with. ``decode_semantic_palette`` is the
production connectivity-guarded variant that removes boundary color blends
without cutting thin structures; the benchmark scores tokenizer reconstructions
with the same decode the model is scored with, so the numbers are directly
comparable.
"""

from __future__ import annotations

import numpy as np

SEMANTIC_SEED_RADIUS = 30.0
# 64 native pixels at the 960x480 output used to select this default. Scaling by
# image area keeps the topology rule resolution-safe.
SEMANTIC_KEEP_AREA_FRAC = 64.0 / (960.0 * 480.0)


def decode_labels(rgb: np.ndarray, palette_rgbs: np.ndarray) -> np.ndarray:
    """RGB (H, W, 3) -> index map (H, W) of the nearest palette entry.

    Uses exact chunked squared-distance argmin via BLAS (float32 is bit-exact for
    integer RGB < 2^24), with deterministic lowest-index ties.
    """
    lut = np.ascontiguousarray(palette_rgbs, np.float32)  # (K, 3)
    flat = np.ascontiguousarray(np.asarray(rgb).reshape(-1, 3), np.float32)
    lut_norm2 = (lut**2).sum(1)  # (K,)
    idx = np.empty(len(flat), np.int64)
    for start in range(0, len(flat), 65536):
        dist = lut_norm2[None] - 2.0 * flat[start : start + 65536].dot(lut.T)
        idx[start : start + 65536] = dist.argmin(1)
    return idx.reshape(np.asarray(rgb).shape[:2])


def decode_palette_ids(rgb: np.ndarray, palette_rgbs: np.ndarray, class_ids: list[int]) -> np.ndarray:
    """Decode RGB to GLOBAL class ids using an explicit candidate vocabulary.

    ``palette_rgbs`` is indexed by global class id. ``class_ids`` is the exact set
    of ids in the decode vocabulary (plus any explicit background/void sentinel).
    """
    ids = np.asarray(class_ids, dtype=np.int32)
    if ids.ndim != 1 or len(ids) == 0:
        raise ValueError("class_ids must be a non-empty 1-D sequence")
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"class_ids contains duplicates: {ids.tolist()}")
    palette = np.asarray(palette_rgbs)
    if ids.min() < 0 or ids.max() >= len(palette):
        raise ValueError(f"class_ids outside palette [0, {len(palette) - 1}]: {ids.tolist()}")
    return ids[decode_labels(rgb, palette[ids])]


def decode_semantic_palette(
    rgb: np.ndarray,
    palette_rgbs: np.ndarray,
    class_ids: list[int],
    seed_radius: float = SEMANTIC_SEED_RADIUS,
    keep_area_frac: float = SEMANTIC_KEEP_AREA_FRAC,
) -> np.ndarray:
    """Connectivity-guarded semantic palette decode (the default semantic codec).

    Generative/tokenizer outputs blend palette colors at object boundaries. A plain
    nearest-RGB decode can map those intermediate colors to a third, phantom class.
    We first decode normally, then spatially fill low-confidence pixels from the
    nearest exact-color seed. Raw 8-connected class components are restored
    wholesale if they contain any confident seed, or if they are large enough to be
    a coherent region; this removes unsupported speckles without cutting thin
    classes such as poles. The operation is GT-free and runs on the native grid.
    """
    from scipy import ndimage

    src = np.asarray(rgb)
    if src.ndim != 3 or src.shape[2] < 3:
        raise ValueError(f"semantic RGB must have shape (H, W, 3), got {src.shape}")
    ids = np.asarray(class_ids, dtype=np.int32)
    raw = decode_palette_ids(src[..., :3], palette_rgbs, ids)
    palette = np.asarray(palette_rgbs, np.float32)
    chosen = palette[raw]
    distance = np.sqrt(((src[..., :3].astype(np.float32) - chosen) ** 2).sum(-1))
    confident = distance <= float(seed_radius)
    if not confident.any():
        return raw

    nearest = ndimage.distance_transform_edt(~confident, return_distances=False, return_indices=True)
    clean = raw[tuple(nearest)]

    h, w = raw.shape
    keep_area = max(1, int(np.ceil(float(keep_area_frac) * h * w)))
    protected = np.zeros(raw.shape, bool)
    structure8 = np.ones((3, 3), np.uint8)
    for class_id in ids:
        class_id = int(class_id)
        if class_id == 0:
            continue
        components, num_components = ndimage.label(raw == class_id, structure=structure8)
        if not num_components:
            continue
        index = np.arange(1, num_components + 1)
        min_distance = ndimage.minimum(distance, components, index=index)
        sizes = np.bincount(components.ravel(), minlength=num_components + 1)[1:]
        keep_ids = index[(min_distance <= seed_radius) | (sizes >= keep_area)]
        if len(keep_ids):
            protected |= np.isin(components, keep_ids)
    clean[protected] = raw[protected]
    return clean.astype(np.int32, copy=False)


def resize_labels_nearest(labels: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Nearest resize for an integer class-id map without RGB/uint8 assumptions."""
    from PIL import Image

    h, w = hw
    arr = np.asarray(labels)
    if arr.shape[:2] == (h, w):
        return arr
    return np.array(Image.fromarray(arr.astype(np.int32), mode="I").resize((w, h), Image.NEAREST))

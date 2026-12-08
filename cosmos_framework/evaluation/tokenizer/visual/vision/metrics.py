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

"""Task metrics for the vision reconstruction quality benchmark.

Depth follows the standard monocular metric-depth protocol (BTS / Depth Anything
/ VisionBanana): per-image scores on valid GT pixels after the benchmark's crop
and depth cap, absolute (no alignment), averaged with equal weight per image.
Normal reports the per-image mean angular error in degrees, averaged with equal
weight per image (matching the reference table). Segmentation accumulates one
dataset-level confusion matrix and reports mIoU / pixel accuracy over classes
present in GT.
"""

from __future__ import annotations

import numpy as np


def eigen_crop(h: int, w: int) -> np.ndarray:
    """NYUv2 Eigen crop mask. Exact BTS pixels [45:471, 41:601] at 480x640, else scaled."""
    mask = np.zeros((h, w), bool)
    if (h, w) == (480, 640):
        mask[45:471, 41:601] = True
    else:
        mask[int(0.09375 * h) : int(0.98125 * h), int(0.0640625 * w) : int(0.9390625 * w)] = True
    return mask


def garg_crop(h: int, w: int) -> np.ndarray:
    """KITTI Garg crop mask for an (h, w) frame."""
    mask = np.zeros((h, w), bool)
    top, bottom = int(0.40810811 * h), int(0.99189189 * h)
    left, right = int(0.03594771 * w), int(0.96405229 * w)
    mask[top:bottom, left:right] = True
    return mask


DEPTH_CROPS = {"eigen": eigen_crop, "garg": garg_crop, "none": None}


def depth_valid_mask(
    gt: np.ndarray,
    min_depth: float,
    max_depth: float,
    crop: str = "none",
    native: np.ndarray | None = None,
) -> np.ndarray:
    """Bool mask of pixels used for scoring (depth band + crop + dataset's own mask)."""
    mask = np.isfinite(gt) & (gt > min_depth) & (gt < max_depth)
    if native is not None:
        mask &= native
    crop_fn = DEPTH_CROPS.get(crop)
    if crop_fn is not None:
        mask &= crop_fn(*gt.shape)
    return mask


def compute_depth(
    pred: np.ndarray,
    gt: np.ndarray,
    min_depth: float,
    max_depth: float,
    crop: str = "none",
    native: np.ndarray | None = None,
) -> dict | None:
    """Standard absolute metric-depth scores for one image (None if no valid pixels).

    pred, gt: (H, W) metric depth in meters, same shape. native: optional dataset
    valid mask (DIODE / iBims / ETH3D), ANDed into the scoring mask.
    """
    mask = depth_valid_mask(gt, min_depth, max_depth, crop, native)
    n = int(mask.sum())
    if n == 0:
        return None
    p = np.clip(pred[mask], min_depth, max_depth)
    g = gt[mask]

    rel = np.abs(p - g) / g
    ratio = np.maximum(p / g, g / p)
    return {
        "n": n,
        "abs_rel": float(rel.mean()),
        "rmse": float(np.sqrt(((p - g) ** 2).mean())),
        "d1": float((ratio < 1.25).mean()),
        "d2": float((ratio < 1.25**2).mean()),
        "d3": float((ratio < 1.25**3).mean()),
    }


NORMAL_THRESHOLDS = (11.25, 22.5, 30.0)


def normal_angular_error(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-valid-pixel angular errors in degrees for unit normals in the same frame."""
    valid = mask & np.isfinite(pred).all(-1) & np.isfinite(gt).all(-1)
    if not valid.any():
        return np.empty(0)
    cos = np.clip((pred[valid] * gt[valid]).sum(-1), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def seg_confusion(pred: np.ndarray, gt: np.ndarray, num_classes: int, ignore: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(n, n) confusion over classes 1..n on pixels where gt != ignore.

    pred/gt are class-id maps in 0..n (0 excluded from scoring). Pixels predicted
    as background count as false negatives of their GT class via ``fn_bg``.
    """
    scored = gt != ignore
    g = gt[scored] - 1  # 0..n-1
    p = np.clip(pred[scored] - 1, -1, num_classes - 1)  # pred 0 (bg) -> -1 (never matches)
    valid = p >= 0
    cm = np.zeros((num_classes, num_classes), np.int64)
    if valid.any():
        idx = g[valid] * num_classes + p[valid]
        cm += np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    fn_bg = np.bincount(g[~valid], minlength=num_classes) if (~valid).any() else np.zeros(num_classes, np.int64)
    return cm, fn_bg


def seg_aggregate(cms: list[tuple[np.ndarray, np.ndarray]], num_classes: int) -> dict:
    """Aggregate (cm, fn_bg) pairs -> mIoU, pixel accuracy, per-class IoU."""
    total_cm = np.zeros((num_classes, num_classes), np.int64)
    total_fn = np.zeros(num_classes, np.int64)
    for cm, fn in cms:
        total_cm += cm
        total_fn += fn
    tp = np.diag(total_cm).astype(np.float64)
    gt_total = total_cm.sum(1) + total_fn  # all GT pixels per class
    pred_total = total_cm.sum(0)
    union = gt_total + pred_total - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
    present = gt_total > 0
    return {
        "classes_present": int(present.sum()),
        "mIoU": float(np.nanmean(iou[present])) * 100.0,
        "pixel_acc": float(tp.sum() / max(gt_total.sum(), 1)) * 100.0,
        "iou_per_class": iou.tolist(),
    }

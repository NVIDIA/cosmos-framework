# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""Canonical unified-v1 Action metrics, using the camera evaluation protocol.

Camera-slot rows are projected only for scoring. The model's camera-major representation is unchanged.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from cosmos_framework.datasets.generator.action.utils.unified_action_schema import (
    EGO_POSE,
    LEFT_FINGERTIPS,
    LEFT_OPENNESS,
    LEFT_WRIST_POSE,
    RIGHT_FINGERTIPS,
    RIGHT_OPENNESS,
    RIGHT_WRIST_POSE,
    UNIFIED_ACTION_DIM,
)
from cosmos_framework.datasets.generator.multiview.camera_pose_actions import (
    CameraSlotActionCodec,
    CompactCameraSlotActionCodec,
)
from cosmos_framework.evaluation.action.metrics import compute_pose_metrics


def project_camera_actions(action: torch.Tensor, record: Any, num_views: int | None) -> torch.Tensor:
    """Collapse disjoint camera slots to time-major actions, refusing ambiguous ownership."""
    if record is None or not isinstance(record.action_codec, (CameraSlotActionCodec, CompactCameraSlotActionCodec)):
        return action
    codec = record.action_codec
    compact = isinstance(codec, CompactCameraSlotActionCodec)
    unified_codec = codec.unified_codec if compact else codec
    if num_views is None or num_views < 1:
        raise ValueError("Camera-slot scoring requires explicit sample_n_views")
    mask = unified_codec.row_valid_mask.to(device=action.device, dtype=torch.bool)  # [V*T,59]
    if mask.ndim != 2 or tuple(action.shape) != tuple(mask.shape) or mask.shape[0] % num_views:
        raise ValueError("Camera-slot action, view count and row mask shapes disagree")
    steps = mask.shape[0] // num_views
    if steps < 1:
        raise ValueError("Camera-slot scoring has no timesteps")
    view_mask = mask.reshape(num_views, steps, UNIFIED_ACTION_DIM)
    slots = view_mask[:, 0]
    if not torch.equal(view_mask, slots[:, None].expand_as(view_mask)):
        raise ValueError("Camera-slot ownership changes across time")
    if bool((slots.sum(0) > 1).any()):
        raise ValueError("Multiple camera views own the same unified slot")
    record_mask = (
        mask.any(0) if compact else record.action_valid_mask.to(device=action.device, dtype=torch.bool)
    )  # [59]
    if not torch.equal(slots.any(0), record_mask):
        raise ValueError("Camera-slot row and processing-record masks disagree")
    if bool(torch.count_nonzero(action[~mask])):
        raise ValueError("Camera-slot invalid rows must be zero-filled")
    return action.reshape(num_views, steps, UNIFIED_ACTION_DIM).sum(0)


def _rotation(rot6d: np.ndarray) -> np.ndarray:
    """Symmetric SVD projection used by the benchmark's rot6d metric reader."""
    first, second = rot6d[..., :3], rot6d[..., 3:]
    matrix = np.stack((first, second, np.cross(first, second)), axis=-1)
    u, _, vh = np.linalg.svd(matrix)
    sign = np.linalg.det(u @ vh)
    u[..., :, -1] *= np.where(sign < 0, -1.0, 1.0)[..., None]
    return (u @ vh).astype(np.float32)


def canonical_action_metrics(
    prediction: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor
) -> dict[str, float]:
    """Score valid canonical slots in physical units, including wrist and ego trajectories."""
    pred = prediction.detach().cpu().float().numpy()
    gt = target.detach().cpu().float().numpy()
    mask = valid_mask.detach().cpu().numpy()
    if pred.shape != gt.shape or pred.ndim != 2 or pred.shape[-1] != UNIFIED_ACTION_DIM:
        raise ValueError("Canonical actions require matching [T,59] tensors")
    if mask.shape != (UNIFIED_ACTION_DIM,) or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("Canonical action_valid_mask must be a nonempty bool [59] tensor")
    if not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise ValueError("Canonical actions must contain only finite values")
    if np.any(pred[..., ~mask] != 0) or np.any(gt[..., ~mask] != 0):
        raise ValueError("Canonical actions must zero-fill invalid slots")
    for component in (EGO_POSE, RIGHT_WRIST_POSE, LEFT_WRIST_POSE, RIGHT_FINGERTIPS, LEFT_FINGERTIPS):
        if mask[component].any() and not mask[component].all():
            raise ValueError("Canonical action_valid_mask partially enables a semantic component")
    result = {"action_mse": float(np.mean((pred[..., mask] - gt[..., mask]) ** 2))}
    wrists = [slot for slot in (RIGHT_WRIST_POSE, LEFT_WRIST_POSE) if mask[slot].all()]
    for slots, prefix in ((wrists, ""), ([EGO_POSE] if mask[EGO_POSE].all() else [], "ego_")):
        errors: list[tuple[float, float, float]] = []
        rotations = []
        for slot in slots:
            poses = []
            for values in (pred[:, slot], gt[:, slot]):
                pose = np.tile(np.eye(4, dtype=np.float32), (len(values), 1, 1))
                pose[:, :3, :3] = _rotation(values[:, 3:9])
                pose[:, :3, 3] = values[:, :3]
                poses.append(pose)
            if pred.shape[0] >= 2:
                rre, rte, _ = compute_pose_metrics(poses[0], poses[1])
                errors.append(
                    (
                        float(rre.mean()),
                        float(rte.mean()),
                        float(
                            np.linalg.norm(
                                poses[1][:, :3, 3].astype(np.float64) - poses[0][:, :3, 3].astype(np.float64), axis=-1
                            ).mean()
                        ),
                    )
                )
            relative = np.swapaxes(poses[1][:, :3, :3], -1, -2) @ poses[0][:, :3, :3]
            rotations.append(
                float(np.degrees(np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1))).mean())
            )
        if errors:
            for index, name in enumerate(("rre", "rte", "ate")):
                result[prefix + name] = float(np.mean([error[index] for error in errors]))
        if slots and not prefix:
            result["unified_translation_mse"] = float(
                np.mean(
                    np.stack(
                        [
                            (pred[:, slot.start : slot.start + 3] - gt[:, slot.start : slot.start + 3]) ** 2
                            for slot in slots
                        ]
                    )
                )
            )
            result["unified_rotation_error_deg"] = float(np.mean(rotations))
    fingertips = [slot for slot in (RIGHT_FINGERTIPS, LEFT_FINGERTIPS) if mask[slot].all()]
    if fingertips:
        result["unified_fingertip_mse"] = float(
            np.mean(np.concatenate([(pred[:, slot] - gt[:, slot]) ** 2 for slot in fingertips], axis=-1))
        )
    openness = [slot for slot in (RIGHT_OPENNESS, LEFT_OPENNESS) if mask[slot]]
    if openness:
        result["unified_openness_mse"] = float(np.mean((pred[:, openness] - gt[:, openness]) ** 2))
    if len(result) == 1 and not ((wrists or mask[EGO_POSE].all()) and len(pred) < 2):
        raise ValueError("Canonical validity mask enables no supported semantic component")
    return result

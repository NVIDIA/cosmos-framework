# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.datasets.generator.action.utils.unified_action_schema import RIGHT_WRIST_POSE
from cosmos_framework.datasets.generator.multiview.camera_pose_actions import CameraSlotActionCodec
from cosmos_framework.evaluation.action.canonical_metrics import (
    canonical_action_metrics,
    project_camera_actions,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _actions() -> tuple[torch.Tensor, torch.Tensor]:
    action = torch.zeros(16, 59)
    mask = torch.ones(59, dtype=torch.bool)
    for start in (0, 9, 34):
        action[:, start + 3] = 1
        action[:, start + 7] = 1
    return action, mask


def test_canonical_metric_identity_and_physical_errors() -> None:
    gt, mask = _actions()
    pred = gt.clone()
    pred[:, 9] += torch.arange(16)
    pred[:, 33] = 0.5
    result = canonical_action_metrics(pred, gt, mask)
    assert set(result) == {
        "action_mse",
        "unified_translation_mse",
        "unified_rotation_error_deg",
        "rre",
        "rte",
        "ate",
        "ego_rre",
        "ego_rte",
        "ego_ate",
        "unified_fingertip_mse",
        "unified_openness_mse",
    }
    assert result["rte"] == pytest.approx(0.5)
    assert result["ate"] == pytest.approx(3.75)
    assert result["unified_openness_mse"] == pytest.approx(0.125)
    assert result["unified_translation_mse"] == pytest.approx(float(torch.arange(16).float().square().mean()) / 6)
    assert all(value == pytest.approx(0) for key, value in canonical_action_metrics(gt, gt, mask).items())


@pytest.mark.parametrize("failure", ["partial", "empty", "nonfinite", "invalid"])
def test_canonical_metrics_refuse_ambiguous_masks_and_invalid_values(failure: str) -> None:
    gt, mask = _actions()
    pred = gt.clone()
    if failure == "partial":
        mask[9] = False
        pred[:, 9] = gt[:, 9] = 0
    elif failure == "empty":
        mask[:] = False
    elif failure == "nonfinite":
        pred[0, 9] = float("nan")
    else:
        mask[RIGHT_WRIST_POSE] = False
    with pytest.raises(ValueError):
        canonical_action_metrics(pred, gt, mask)


def test_camera_slots_project_at_scoring_and_refuse_duplicate_ownership() -> None:
    # Codec construction carries dataset-specific calibration; this pure projection consumes only its validated row mask.
    codec = object.__new__(CameraSlotActionCodec)
    row_mask = torch.zeros(32, 59, dtype=torch.bool)
    row_mask[:16, 9:18] = True
    row_mask[16:, 34:43] = True
    object.__setattr__(codec, "row_valid_mask", row_mask)
    record = SimpleNamespace(action_codec=codec, action_valid_mask=row_mask.any(0))
    action = row_mask.float()
    projected = project_camera_actions(action, record, 2)
    assert projected.shape == (16, 59)
    assert torch.equal(projected, action.reshape(2, 16, 59).sum(0))
    row_mask[16:, 9:18] = True
    with pytest.raises(ValueError, match="Multiple camera views"):
        project_camera_actions(row_mask.float(), record, 2)


def test_single_step_wrist_metrics_do_not_require_a_trajectory() -> None:
    gt = torch.zeros(1, 59)  # [1,59]
    mask = torch.zeros(59, dtype=torch.bool)  # [59]
    mask[RIGHT_WRIST_POSE] = True  # [59]
    gt[:, 12] = gt[:, 16] = 1  # [1,59]
    pred = gt.clone()  # [1,59]
    pred[:, 9] = 3  # [1,59]
    pred[:, 12:18] = torch.tensor([0, 1, 0, -1, 0, 0])  # [1,6]
    result = canonical_action_metrics(pred, gt, mask)
    assert result["unified_translation_mse"] == pytest.approx(3)
    assert result["unified_rotation_error_deg"] == pytest.approx(90)
    assert not {"rre", "rte", "ate"}.intersection(result)

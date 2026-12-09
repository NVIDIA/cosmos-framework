# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

import pytest
import torch

from cosmos_framework.datasets.generator.action.utils.unified_action_schema import (
    EGO_POSE,
    RIGHT_OPENNESS,
    RIGHT_WRIST_POSE,
    UNIFIED_ACTION_DIM,
)
from cosmos_framework.trainer.pipelines.mot.losses import (
    ActionSlotLossStats,
    compute_action_row_mse,
    compute_flow_matching_loss,
)


class _UnitWeightFlow:
    def train_time_weight(self, timesteps, tensor_kwargs):
        return torch.ones_like(timesteps, **tensor_kwargs)


@pytest.mark.L0
def test_action_valid_mask_excludes_slots_and_denominator() -> None:
    pred = [torch.tensor([[1.0, 100.0, 3.0], [1.0, 100.0, 3.0]])]
    target = [torch.zeros(2, 3)]
    condition_mask = [torch.zeros(2, 1)]
    valid_mask = [torch.tensor([True, False, True])]

    weighted, per_instance = compute_flow_matching_loss(
        pred=pred,
        target=target,
        condition_mask=condition_mask,
        timesteps=torch.zeros(1, 1),
        has_valid_tokens=True,
        rectified_flow=_UnitWeightFlow(),
        tensor_kwargs_fp32={"dtype": torch.float32},
        action_valid_mask=valid_mask,
    )

    # Only errors 1^2 and 3^2 are valid, for each of two frames: 20 / 4 = 5.
    torch.testing.assert_close(per_instance, torch.tensor([5.0]))
    torch.testing.assert_close(weighted, torch.tensor(5.0))


@pytest.mark.L0
def test_action_valid_mask_validates_width() -> None:
    with pytest.raises(ValueError, match="action_valid_mask width"):
        compute_flow_matching_loss(
            pred=[torch.zeros(2, 3)],
            target=[torch.zeros(2, 3)],
            condition_mask=[torch.zeros(2, 1)],
            timesteps=torch.zeros(1, 1),
            has_valid_tokens=True,
            rectified_flow=_UnitWeightFlow(),
            tensor_kwargs_fp32={"dtype": torch.float32},
            action_valid_mask=[torch.ones(2, dtype=torch.bool)],
        )


@pytest.mark.L0
def test_padded_action_valid_mask_is_cropped_with_raw_action_dim() -> None:
    weighted, _ = compute_flow_matching_loss(
        pred=[torch.tensor([[1.0, 100.0, 3.0, 1000.0]])],
        target=[torch.zeros(1, 4)],
        condition_mask=[torch.zeros(1, 1)],
        timesteps=torch.zeros(1, 1),
        has_valid_tokens=True,
        rectified_flow=_UnitWeightFlow(),
        tensor_kwargs_fp32={"dtype": torch.float32},
        raw_action_dim=[torch.tensor(3)],
        action_valid_mask=[torch.tensor([True, False, True, False])],
    )
    torch.testing.assert_close(weighted, torch.tensor(5.0))


@pytest.mark.L0
def test_action_slot_losses_share_original_computation_with_padded_model_width() -> None:
    max_action_dim = UNIFIED_ACTION_DIM + 5
    pred = torch.full((1, max_action_dim), 100.0, requires_grad=True)
    with torch.no_grad():
        pred[:, EGO_POSE] = 2.0
        pred[:, RIGHT_WRIST_POSE] = 3.0
        pred[:, RIGHT_OPENNESS] = 4.0
    valid_mask = torch.zeros(max_action_dim, dtype=torch.bool)
    valid_mask[EGO_POSE] = True
    valid_mask[RIGHT_WRIST_POSE] = True
    valid_mask[RIGHT_OPENNESS] = True

    slot_stats = ActionSlotLossStats(sample_loss=torch.zeros(1, 7), sample_count=torch.zeros(1, 7))
    weighted, per_instance = compute_flow_matching_loss(
        pred=[pred],
        target=[torch.zeros_like(pred)],
        condition_mask=[torch.zeros(1, 1)],
        timesteps=torch.zeros(1, 1),
        has_valid_tokens=True,
        rectified_flow=_UnitWeightFlow(),
        tensor_kwargs_fp32={"dtype": torch.float32},
        raw_action_dim=[torch.tensor(UNIFIED_ACTION_DIM)],
        action_valid_mask=[valid_mask],
        action_slot_stats=slot_stats,
    )

    torch.testing.assert_close(weighted, torch.tensor(7.0))
    torch.testing.assert_close(per_instance, torch.tensor([7.0]))
    torch.testing.assert_close(
        slot_stats.sample_loss,
        torch.tensor([[4.0, 9.0, 0.0, 16.0, 0.0, 0.0, 0.0]]),
    )
    torch.testing.assert_close(slot_stats.sample_count, torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]]))
    assert weighted.requires_grad
    assert not slot_stats.sample_loss.requires_grad


@pytest.mark.L0
def test_conditioned_frames_remain_in_default_denominator_with_slot_mask() -> None:
    pred = [torch.tensor([[1.0, 100.0, 3.0], [1.0, 100.0, 3.0]])]
    target = [torch.zeros(2, 3)]
    condition_mask = [torch.tensor([[1.0], [0.0]])]
    valid_mask = [torch.tensor([True, False, True])]
    common_kwargs = dict(
        pred=pred,
        target=target,
        condition_mask=condition_mask,
        timesteps=torch.zeros(1, 1),
        has_valid_tokens=True,
        rectified_flow=_UnitWeightFlow(),
        tensor_kwargs_fp32={"dtype": torch.float32},
        action_valid_mask=valid_mask,
    )

    default_weighted, default_per_instance = compute_flow_matching_loss(**common_kwargs)
    active_weighted, active_per_instance = compute_flow_matching_loss(
        **common_kwargs,
        normalize_by_active=True,
    )

    # One noisy frame contributes 1^2 + 3^2 = 10. Default parity with
    # ``.mean()`` divides by 2 timesteps * 2 valid channels; active mode divides
    # only by 1 noisy timestep * 2 valid channels.
    torch.testing.assert_close(default_per_instance, torch.tensor([2.5]))
    torch.testing.assert_close(default_weighted, torch.tensor(2.5))
    torch.testing.assert_close(active_per_instance, torch.tensor([5.0]))
    torch.testing.assert_close(active_weighted, torch.tensor(5.0))


@pytest.mark.L0
@pytest.mark.parametrize("normalize_by_active", [False, True])
def test_fully_conditioned_control_can_be_excluded_from_scalar_mean(normalize_by_active: bool) -> None:
    control_pred = torch.full((1, 2, 1, 1), 100.0)  # [C,T,H,W]
    target_pred = torch.tensor([[[[100.0]], [[2.0]]]])  # [C,T,H,W]
    pred = [control_pred, target_pred]
    target = [torch.zeros_like(control_pred), torch.zeros_like(target_pred)]  # list of [C,T,H,W]
    condition_mask = [
        torch.ones(2, 1, 1),  # [T,1,1]
        torch.tensor([[[1.0]], [[0.0]]]),  # [T,1,1]
    ]
    common_kwargs = dict(
        pred=pred,
        target=target,
        condition_mask=condition_mask,
        timesteps=torch.zeros(2, 1),  # [B_items,1]
        has_valid_tokens=True,
        rectified_flow=_UnitWeightFlow(),
        tensor_kwargs_fp32={"dtype": torch.float32},
        normalize_by_active=normalize_by_active,
    )

    legacy_weighted, legacy_per_instance = compute_flow_matching_loss(**common_kwargs)  # [], [B_items]
    filtered_weighted, filtered_per_instance = compute_flow_matching_loss(
        **common_kwargs,
        exclude_fully_conditioned_items=True,
    )  # [], [B_items]

    expected_target_loss = 4.0 if normalize_by_active else 2.0
    expected_per_instance = torch.tensor([0.0, expected_target_loss])  # [B_items]
    torch.testing.assert_close(legacy_per_instance, expected_per_instance)
    torch.testing.assert_close(filtered_per_instance, expected_per_instance)
    torch.testing.assert_close(legacy_weighted, torch.tensor(expected_target_loss / 2.0))
    torch.testing.assert_close(filtered_weighted, torch.tensor(expected_target_loss))


@pytest.mark.L0
def test_excluding_all_fully_conditioned_items_returns_differentiable_zero() -> None:
    pred_item = torch.ones(1, 2, 1, 1, requires_grad=True)  # [C,T,H,W]
    weighted, per_instance = compute_flow_matching_loss(
        pred=[pred_item],
        target=[torch.zeros_like(pred_item)],
        condition_mask=[torch.ones(2, 1, 1)],  # [T,1,1]
        timesteps=torch.zeros(1, 1),  # [B_items,1]
        has_valid_tokens=True,
        rectified_flow=_UnitWeightFlow(),
        tensor_kwargs_fp32={"dtype": torch.float32},
        exclude_fully_conditioned_items=True,
    )  # [], [B_items]

    torch.testing.assert_close(weighted, torch.tensor(0.0))
    torch.testing.assert_close(per_instance, torch.tensor([0.0]))
    weighted.backward()
    torch.testing.assert_close(pred_item.grad, torch.zeros_like(pred_item))


@pytest.mark.L0
def test_row_weights_scale_only_the_selected_row() -> None:
    """Frame-0 initial-state row upweighting: row 0 x w, denominators unchanged, None = no-op."""
    pred = [torch.tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]), torch.ones(3, 2)]
    target = [torch.zeros(3, 2), torch.zeros(3, 2)]
    condition_mask = [torch.zeros(3, 1), torch.zeros(3, 1)]
    row_weights = [torch.tensor([[10.0], [1.0], [1.0]]), None]

    weighted, per_instance = compute_flow_matching_loss(
        pred=pred,
        target=target,
        condition_mask=condition_mask,
        timesteps=torch.zeros(2, 1),
        has_valid_tokens=True,
        rectified_flow=_UnitWeightFlow(),
        tensor_kwargs_fp32={"dtype": torch.float32},
        row_weights=row_weights,
    )
    # sample 0: (10*2 + 2 + 2) / 6 = 4 ; sample 1: plain mean = 1
    torch.testing.assert_close(per_instance, torch.tensor([4.0, 1.0]))
    torch.testing.assert_close(weighted, torch.tensor(2.5))

    with pytest.raises(ValueError, match="row_weights"):
        compute_flow_matching_loss(
            pred=pred[:1],
            target=target[:1],
            condition_mask=condition_mask[:1],
            timesteps=torch.zeros(1, 1),
            has_valid_tokens=True,
            rectified_flow=_UnitWeightFlow(),
            tensor_kwargs_fp32={"dtype": torch.float32},
            row_weights=[torch.ones(2, 1)],
        )


@pytest.mark.L0
def test_action_row_mse_covers_only_supervised_channels() -> None:
    """The a0 monitor reads one row per sample over the raw width and the valid channels only."""
    pred = [
        torch.tensor([[2.0, 100.0, 4.0, 9.0], [5.0, 5.0, 5.0, 5.0]]),  # row 0 = a0; channel 1 invalid, 3 padding
        torch.tensor([[1.0, 1.0, 1.0, 1.0]]),
        torch.ones(2, 4),
    ]
    target = [torch.zeros(2, 4), torch.zeros(1, 4), torch.zeros(2, 4)]
    raw_action_dim = [torch.tensor(3), torch.tensor(4), None]
    action_valid_mask = [torch.tensor([1.0, 0.0, 1.0, 1.0]), None, None]

    mse = compute_action_row_mse(pred, target, [0, 0, None], raw_action_dim, action_valid_mask)

    # sample 0: (2^2 + 4^2) / 2 valid raw channels = 10 ; sample 1: plain mean = 1 ; sample 2: no a0 row
    torch.testing.assert_close(mse, torch.tensor(5.5))
    assert not mse.requires_grad
    assert compute_action_row_mse(pred, target, [None, None, None]) is None

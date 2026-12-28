# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.trainer.pipelines.mot.action_stream_loss import (
    action_stream_loss_items,
    add_action_stream_losses,
    check_action_stream_loss_config,
)
from cosmos_framework.trainer.pipelines.mot.config import ActionStreamLossConfig

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

T = 3  # steps per stream block


def _item(
    stream_types: list[int], condition_rows: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One action item of len(stream_types) blocks of T rows: pred, target, condition mask, per-row stream type."""
    blocks = len(stream_types)
    pred = torch.randn(blocks * T, 9)  # [S*T,9]
    target = torch.randn(blocks * T, 9)  # [S*T,9]
    mask = torch.zeros(blocks, T)  # [S,T]
    mask[:, :condition_rows] = 1
    ids = torch.tensor(stream_types).repeat_interleave(T)  # [S*T]
    return pred, target, mask.reshape(-1, 1), ids


def _block_mse(
    pred: torch.Tensor, target: torch.Tensor, block: int, channels: int, condition_rows: int = 1
) -> torch.Tensor:
    rows = slice(block * T + condition_rows, (block + 1) * T)
    return (pred[rows, :channels] - target[rows, :channels]).pow(2).mean()


def test_each_stream_is_its_own_mse_over_generation_rows_and_real_channels() -> None:
    pred, target, mask, ids = _item([0, 1, 1])
    camera = action_stream_loss_items([pred], [target], [mask], [ids], [3], [7], stream_type=0, channels=9)
    gripper = action_stream_loss_items([pred], [target], [mask], [ids], [3], [7], stream_type=1, channels=1)

    assert torch.allclose(camera.weighted_losses[0], _block_mse(pred, target, 0, 9))
    assert camera.valid.tolist() == [True, False, False]
    assert torch.allclose(gripper.weighted_losses[1:], torch.stack([_block_mse(pred, target, b, 1) for b in (1, 2)]))
    assert gripper.valid.tolist() == [False, True, True]
    assert gripper.sample_ids.tolist() == [7, 7, 7]
    total, count = gripper.sample_sum_and_count()  # the sample's mean over its two gripper streams, counted once
    assert torch.allclose(total, (_block_mse(pred, target, 1, 1) + _block_mse(pred, target, 2, 1)) / 2)
    assert count.item() == 1


def test_a_block_of_mixed_types_or_without_a_generation_row_counts_for_no_type() -> None:
    pred, target, mask, ids = _item([0, 1])
    ids[T] = 0  # the gripper block's first row claims the camera type
    for stream_type, channels in ((0, 9), (1, 1)):
        items = action_stream_loss_items([pred], [target], [mask], [ids], [2], [0], stream_type, channels)
        assert not items.valid[1]
    pred, target, mask, ids = _item([0], condition_rows=T)
    assert not action_stream_loss_items([pred], [target], [mask], [ids], [1], [0], 0, 9).valid.any()


def test_items_need_their_block_count_and_one_type_per_row() -> None:
    pred, target, mask, ids = _item([0, 1])
    with pytest.raises(ValueError, match="stream blocks"):
        action_stream_loss_items([pred], [target], [mask], [ids], None, [0], 0, 9)
    with pytest.raises(ValueError, match="per-row stream types"):
        action_stream_loss_items([pred], [target], [mask], [ids[:1]], [2], [0], 0, 9)


def test_malformed_action_rows_are_rejected_before_batching() -> None:
    pred, target, mask, ids = _item([0])
    with pytest.raises(ValueError, match="condition-mask rows"):
        action_stream_loss_items([pred], [target], [mask[:-1]], [ids], [1], [0], 0, 9)
    with pytest.raises(ValueError, match="target rows"):
        action_stream_loss_items([pred], [target[:-1]], [mask], [ids], [1], [0], 0, 9)
    with pytest.raises(ValueError, match="at least 9 channels"):
        action_stream_loss_items([pred[:, :1]], [target], [mask], [ids], [1], [0], 0, 9)


def _config(**rf: object) -> SimpleNamespace:
    knobs = {"action_loss_weight": 0.0, "loss_reduction_mode": "global_sample_mean", "train_time_weight": "uniform"}
    return SimpleNamespace(
        rectified_flow_training_config=SimpleNamespace(**(knobs | rf)),
        action_gen=True,
        action_stream_loss=ActionStreamLossConfig(),
    )


def test_the_companion_knobs_are_required() -> None:
    check_action_stream_loss_config(_config())
    with pytest.raises(ValueError, match="action_loss_weight"):
        check_action_stream_loss_config(_config(action_loss_weight=1.0))
    with pytest.raises(ValueError, match="train_time_weight"):
        check_action_stream_loss_config(_config(train_time_weight="reweighting"))


def test_the_terms_replace_the_uniform_action_keys_and_add_to_the_total() -> None:
    pred_a, target_a, mask_a, ids_a = _item([0, 1])
    pred_b, target_b, mask_b, ids_b = _item([0, 0, 1])
    action = SimpleNamespace(
        tokens=[pred_a, pred_b],
        mse_loss_indexes=torch.tensor([1, 2]),
        condition_mask=[mask_a, mask_b],
        domain_id=[ids_a, ids_b],
    )
    losses = {"flow_matching_loss_action": torch.tensor(1.0), "global_sample_loss_action": torch.tensor(1.0)}
    weights = ActionStreamLossConfig(camera_trajectory_loss_weight=10.0, gripper_width_loss_weight=1.0)
    total = add_action_stream_losses(
        torch.tensor(2.0),
        losses,
        weights=weights,
        out_net={"preds_action": [pred_a, pred_b]},
        action=action,
        vt_target_action=[target_a, target_b],
        num_views_per_action_item=[2, 3],
        action_sample_ids=[0, 1],
        group=None,
        group_size=1,
    )
    camera = (
        _block_mse(pred_a, target_a, 0, 9)
        + (_block_mse(pred_b, target_b, 0, 9) + _block_mse(pred_b, target_b, 1, 9)) / 2
    ) / 2
    gripper = (_block_mse(pred_a, target_a, 1, 1) + _block_mse(pred_b, target_b, 2, 1)) / 2

    assert set(losses) == {"global_sample_loss_camera_trajectory", "global_sample_loss_gripper_width"}
    assert torch.allclose(losses["global_sample_loss_camera_trajectory"], camera)
    assert torch.allclose(losses["global_sample_loss_gripper_width"], gripper)
    assert torch.allclose(total, 2.0 + 10.0 * camera + 1.0 * gripper)

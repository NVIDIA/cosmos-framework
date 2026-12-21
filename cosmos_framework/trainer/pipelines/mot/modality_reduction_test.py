# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Reference objectives for sparse modalities and uneven distributed batches."""

from unittest.mock import patch

import pytest
import torch

from cosmos_framework.data.sequence_packing.common.modality import ModalityData
from cosmos_framework.trainer.pipelines.mot.losses import FlowMatchingLossItems
from cosmos_framework.trainer.pipelines.mot.modality_reduction import (
    MODALITIES,
    ModalityLossItems,
    build_modality_loss_items,
    reduce_global_modality_means,
    reduce_global_modality_means_with_activity,
    supervised_token_counts,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _items(losses: torch.Tensor, owners: list[int], valid: list[bool] | None = None) -> ModalityLossItems:
    return ModalityLossItems(
        weighted_losses=losses,
        sample_ids=torch.tensor(owners, dtype=torch.long),  # [N_items]
        valid=torch.tensor(valid if valid is not None else [True] * len(owners), dtype=torch.bool),  # [N_items]
    )


def test_sample_means_exclude_invalid_items_and_preserve_fixed_weights() -> None:
    image = torch.tensor([2.0, 6.0, 1000.0, 10.0], requires_grad=True)  # [4]
    video = torch.tensor([7.0], requires_grad=True)  # [1]
    action = torch.tensor([3.0, 900.0], requires_grad=True)  # [2]
    sound_probe = torch.tensor([8.0], requires_grad=True)  # [1]
    loss, means, input_presence, target_presence = reduce_global_modality_means_with_activity(
        {
            "image": _items(image, [0, 0, 0, 1], [True, True, False, True]),
            "video": _items(video, [2]),
            "action": _items(action, [2, 3], [True, False]),
            "sound": _items(sound_probe * 0, [0], [False]),
        },
        {"image": 2.0, "video": 3.0, "action": 10.0, "sound": 100.0},
    )
    # Image sample means are 4 and 10. Neither invalid items nor the absent audio
    # modality dilute the sample denominators or redistribute configured weights.
    assert loss.item() == pytest.approx(2 * 7 + 3 * 7 + 10 * 3)
    assert means["sound"].item() == 0
    assert input_presence.tolist() == [True, True, True, True, False, False]
    assert target_presence.tolist() == [True, True, True, False, False, False]
    loss.backward()
    torch.testing.assert_close(image.grad, torch.tensor([0.5, 0.5, 0.0, 1.0]))
    torch.testing.assert_close(video.grad, torch.tensor([3.0]))
    torch.testing.assert_close(action.grad, torch.tensor([10.0, 0.0]))
    torch.testing.assert_close(sound_probe.grad, torch.zeros(1))


@pytest.mark.parametrize("ordinary_scale", [1.0, 0.0])
def test_sample_mean_drops_zero_scale_samples_from_objective_only(ordinary_scale: float) -> None:
    losses = torch.tensor([4.0, 10.0], requires_grad=True)
    video = ModalityLossItems(
        weighted_losses=losses,
        sample_ids=torch.tensor([0, 1]),
        valid=torch.tensor([True, True]),
        objective_scales=torch.tensor([ordinary_scale, 0.0]),
    )
    rows: dict[str, torch.Tensor] = {}
    total, means, _, _ = reduce_global_modality_means_with_activity({"video": video}, {"video": 1.0}, row_metrics=rows)
    torch.testing.assert_close(means["video"], torch.tensor(7.0))
    torch.testing.assert_close(total, torch.tensor(4.0 * ordinary_scale))
    torch.testing.assert_close(rows["_row_objective_stats"][1].sum(), torch.tensor(ordinary_scale))
    total.backward()
    torch.testing.assert_close(losses.grad, torch.tensor([ordinary_scale, 0.0]))


def test_reordering_items_keeps_objective_and_gradients() -> None:
    values = torch.tensor([1.0, 5.0, 9.0, 11.0], requires_grad=True)  # [4]
    permutation = torch.tensor([3, 1, 0, 2])  # [4]
    baseline, _ = reduce_global_modality_means({"video": _items(values, [0, 1, 1, 2])}, {"video": 2.0})
    reordered, _ = reduce_global_modality_means({"video": _items(values[permutation], [2, 1, 0, 1])}, {"video": 2.0})
    baseline_grad = torch.autograd.grad(baseline, values, retain_graph=True)[0]  # [4]
    reordered_grad = torch.autograd.grad(reordered, values)[0]  # [4]
    torch.testing.assert_close(baseline, reordered)
    torch.testing.assert_close(baseline_grad, reordered_grad)


@pytest.mark.parametrize("cp_copies", [1, 2])
def test_uneven_rank_partitions_and_cp_copies_match_global_reference(cp_copies: int) -> None:
    # Two independent batches: the first rank has two images and one video, the
    # second only a video with action. CP replicas process the same owner batch.
    parameter = torch.tensor(2.0, requires_grad=True)  # []
    image_losses = parameter.square() * torch.tensor([1.0, 3.0])  # [2]
    video_losses = parameter.square() * torch.tensor([5.0, 7.0])  # [2]
    action_losses = parameter.square() * torch.tensor([11.0])  # [1]
    global_items = {
        "image": _items(image_losses, [0, 1]),
        "video": _items(video_losses, [2, 3]),
        "action": _items(action_losses, [3]),
    }
    weights = {"image": 2.0, "video": 3.0, "action": 0.5, "sound": 20.0}
    reference, _ = reduce_global_modality_means(global_items, weights)
    reference_gradient = torch.autograd.grad(reference, parameter, retain_graph=True)[0]  # []
    sums = torch.tensor([16.0, 48.0, 44.0, 0.0, 0.0, 0.0], dtype=torch.float64)  # [6]
    counts = torch.tensor([2.0, 2.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float64)  # [6]
    presence = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float64)  # [6]
    weighted_sums = sums * sums.new_tensor([weights.get(name, 0.0) for name in MODALITIES])
    global_stats = torch.stack((sums, counts, presence, weighted_sums, counts)) * cp_copies  # [5,6]
    world_size = 2 * cp_copies
    local_items = [
        {"image": global_items["image"], "video": _items(video_losses[:1], [2])},
        {"video": _items(video_losses[1:], [3]), "action": global_items["action"]},
    ]

    def all_reduce(tensor: torch.Tensor, **kwargs: object) -> None:
        tensor.copy_(global_stats)  # [5,6]

    gradients: list[torch.Tensor] = []
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=world_size),
        patch("torch.distributed.all_reduce", side_effect=all_reduce) as collective,
    ):
        for rank in range(world_size):
            local_loss, means, global_input_presence, global_target_presence = (
                reduce_global_modality_means_with_activity(
                    local_items[rank // cp_copies], weights, gradient_average_size=world_size
                )
            )
            torch.testing.assert_close(local_loss, reference)
            assert set(means) == set(MODALITIES)
            assert global_input_presence.tolist() == [True, True, True, False, False, False]
            assert global_target_presence.tolist() == [True, True, True, False, False, False]
            gradients.append(torch.autograd.grad(local_loss, parameter, retain_graph=True)[0])  # []
        assert collective.call_count == world_size
    averaged_gradient = torch.stack(gradients).mean()  # []
    torch.testing.assert_close(averaged_gradient, reference_gradient)


def test_invalid_metadata_fails_before_reduction() -> None:
    values = torch.ones(2, requires_grad=True)  # [2]
    with pytest.raises(ValueError, match="aligned"):
        reduce_global_modality_means({"image": _items(values, [0])}, {"image": 1.0})
    with pytest.raises(ValueError, match="Unknown"):
        reduce_global_modality_means({"unknown": _items(values, [0, 1])}, {})


def test_radar_sample_means_retain_supervision_and_absent_head_gradients() -> None:
    radar = torch.tensor([2.0, 6.0, 10.0, 99.0], requires_grad=True)  # [4]
    probe = torch.tensor([7.0], requires_grad=True)  # [1]
    loss, means = reduce_global_modality_means(
        {"radar": _items(radar, [0, 0, 2, 2], [True, True, True, False])},
        {"radar": 3.0},
    )  # [], dict of []
    assert means["radar"].item() == pytest.approx(7.0)
    assert loss.item() == pytest.approx(21.0)
    loss.backward()
    torch.testing.assert_close(radar.grad, torch.tensor([0.75, 0.75, 1.5, 0.0]))
    absent_loss, absent_means = reduce_global_modality_means(
        {"radar": _items(probe * 0, [0], [False])}, {"radar": 3.0}
    )  # [], dict of []
    absent_loss.backward()
    assert absent_means["radar"].item() == 0
    torch.testing.assert_close(probe.grad, torch.zeros(1))


@pytest.mark.parametrize("image_flags", [[True, False, True, False, False], [True] * 5, [False] * 5])
def test_cpu_ownership_matches_sparse_reference_without_dynamic_grouping(image_flags: list[bool]) -> None:
    values = torch.tensor([2.0, 6.0, 100.0, 10.0, 14.0], requires_grad=True)  # [5]
    probe = torch.tensor([7.0], requires_grad=True)  # [1]
    owners = [91, -3, 91, 10000, -3]
    validity = [True, True, False, True, True]
    valid = torch.tensor(validity)  # [5]
    items = build_modality_loss_items(
        {"vision": FlowMatchingLossItems(values, valid), "action": FlowMatchingLossItems()},
        {"preds_action": [probe]},
        {"vision": owners, "action": []},
        vision_is_image=image_flags,
        is_image_batch=False,
    )
    reference_items = {"action": _items(probe * 0.0, [0], [False])}
    for name, is_image in (("image", True), ("video", False)):
        rows = [index for index, flag in enumerate(image_flags) if flag == is_image]
        indexes = torch.tensor(rows, dtype=torch.long)  # [N_selected]
        reference_items[name] = _items(
            values.index_select(0, indexes),  # [N_selected]
            [owners[index] for index in rows],
            [validity[index] for index in rows],
        )
    weights = {"image": 2.0, "video": 3.0, "action": 5.0}
    reference, reference_means = reduce_global_modality_means(reference_items, weights)  # [], dict of []
    # CPU ownership is sufficient even for sparse IDs, empty splits and dummy
    # heads. The production path must not rediscover group sizes on the device.
    with patch("torch.unique", side_effect=AssertionError("Unexpected dynamic grouping")):
        actual, actual_means = reduce_global_modality_means(items, weights)  # [], dict of []
    torch.testing.assert_close(actual, reference)
    for name in MODALITIES:
        torch.testing.assert_close(actual_means[name], reference_means[name])
    reference_grads = torch.autograd.grad(reference, (values, probe), retain_graph=True)  # [5], [1]
    actual_grads = torch.autograd.grad(actual, (values, probe))  # [5], [1]
    for actual_grad, reference_grad in zip(actual_grads, reference_grads, strict=True):
        torch.testing.assert_close(actual_grad, reference_grad)


def test_explicit_presence_distinguishes_absent_stream_from_conditioned_zero_loss() -> None:
    action_probe = torch.tensor([1.0], requires_grad=True)  # [1]
    sound_condition = torch.tensor([2.0], requires_grad=True)  # [1]
    _, _, input_presence, target_presence = reduce_global_modality_means_with_activity(
        {
            "action": _items(action_probe * 0.0, [0], [False]),
            "sound": _items(sound_condition * 0.0, [0], [False]),
        },
        {"action": 1.0, "sound": 1.0},
        local_input_presence={"action": False, "sound": True},
    )
    assert input_presence.tolist() == [False, False, False, True, False, False]
    assert target_presence.tolist() == [False, False, False, False, False, False]


def test_cpu_grouping_excludes_invalid_nan_and_retains_valid_nan() -> None:
    values = torch.tensor([2.0, float("nan"), 6.0], requires_grad=True)  # [3]
    valid = torch.tensor([True, False, True])  # [3]
    items = build_modality_loss_items(
        {"action": FlowMatchingLossItems(values, valid)},
        {},
        {"action": [99, 99, 99]},
        vision_is_image=None,
        is_image_batch=False,
    )
    sample_sum, sample_count = items["action"].sample_sum_and_count()  # [], []
    torch.testing.assert_close(sample_sum, torch.tensor(4.0))
    torch.testing.assert_close(sample_count, torch.tensor(1.0))
    sample_sum.backward()
    torch.testing.assert_close(values.grad, torch.tensor([0.5, 0.0, 0.5]))
    valid.fill_(True)  # [3]
    sample_sum, _ = items["action"].sample_sum_and_count()  # [], []
    assert torch.isnan(sample_sum)


@pytest.mark.parametrize("lidar_scale", [0.0, 3.0, 10.0])
def test_global_token_mean_uses_token_fractions_and_modality_scales(lidar_scale: float) -> None:
    video = torch.tensor([2.0, 6.0, float("nan")], requires_grad=True)  # [3]
    lidar = torch.tensor([10.0], requires_grad=True)  # [1]
    items = {
        "video": ModalityLossItems(
            video,
            torch.tensor([0, 0, 1]),
            torch.tensor([True, True, False]),
            token_counts=torch.tensor([100, 300, 999]),
        ),
        "lidar": ModalityLossItems(lidar, torch.tensor([2]), torch.tensor([True]), token_counts=torch.tensor([100])),
    }
    loss, means, _, presence = reduce_global_modality_means_with_activity(
        items, {"video": 10.0, "lidar": lidar_scale}, token_mean=True
    )  # [], dict, [6], [6]
    # Nonzero scales only change the numerator; zero scale disables LiDAR's count.
    denominator = 400 + (100 if lidar_scale != 0 else 0)
    assert loss.item() == pytest.approx((10.0 * 400 * 5.0 + lidar_scale * 100 * 10.0) / denominator)
    assert means["video"].item() == pytest.approx(5.0)
    assert presence.tolist() == [False, True, False, False, True, False]
    loss.backward()
    torch.testing.assert_close(video.grad, torch.tensor([1000.0, 3000.0, 0.0]) / denominator)
    torch.testing.assert_close(lidar.grad, torch.tensor([lidar_scale * 100 / denominator]))


def test_token_counts_use_packed_patches_not_frames_or_channels() -> None:
    modality = ModalityData(
        token_shapes=[(3, 2, 4), (2, 1, 1)],
        condition_mask=[torch.tensor([1.0, 0.0, 0.0]).reshape(3, 1, 1), torch.ones(2, 1, 1)],  # [3,1,1], [2,1,1]
    )
    torch.testing.assert_close(supervised_token_counts(modality), torch.tensor([16.0, 0.0]))


def test_global_token_mean_all_conditioned_is_graph_connected_zero() -> None:
    value = torch.tensor([4.0], requires_grad=True)  # [1]
    item = ModalityLossItems(value, torch.tensor([0]), torch.tensor([False]), token_counts=torch.zeros(1))
    loss, _, _, targets = reduce_global_modality_means_with_activity(
        {"action": item}, {"action": 10.0}, token_mean=True
    )  # [], dict, [6], [6]
    loss.backward()
    assert loss.item() == 0.0 and not targets.any()
    torch.testing.assert_close(value.grad, torch.zeros(1))


def test_token_counts_read_only_host_shapes_for_packed_indexes() -> None:
    # Meta tensors have shapes but no readable data. The fast path must produce
    # real CPU counts without executing any mask arithmetic or reading indexes.
    modality = ModalityData(
        token_shapes=[(3, 2, 4), (2,), (1, 3, 3)],
        condition_mask=[
            torch.empty(3, 1, 1, device="meta"),
            torch.empty(2, 1, device="meta"),
            torch.empty(1, 1, 1, device="meta"),
        ],
        noisy_frame_indexes=[
            torch.empty(2, device="meta"),
            torch.empty(1, device="meta"),
            torch.empty(0, device="meta"),
        ],
    )
    counts = supervised_token_counts(modality)  # [3]
    torch.testing.assert_close(counts, torch.tensor([16.0, 1.0, 0.0]))


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_host_token_counts_follow_losses_device_before_vision_split(device: str) -> None:
    losses = torch.tensor([2.0, 3.0], device=device, requires_grad=True)  # [2]
    valid = torch.ones(2, dtype=torch.bool, device=device)  # [2]
    items = build_modality_loss_items(
        {"vision": FlowMatchingLossItems(losses, valid)},
        {},
        {"vision": [0, 1]},
        vision_is_image=[True, False],
        is_image_batch=False,
        token_counts={"vision": torch.tensor([4.0, 16.0], device="cpu")},
    )
    for name, expected_count in (("image", 4.0), ("video", 16.0)):
        counts = items[name].token_counts  # [1]
        assert counts is not None and counts.device == losses.device and counts.shape == (1,)
        _, count = items[name].token_sum_and_count()  # [], []
        if device == "cpu":
            assert count.item() == expected_count


@pytest.mark.parametrize(
    "invalid", ["loss_rank", "valid_shape", "valid_dtype", "valid_device", "count_shape", "count_device"]
)
def test_token_reduction_rejects_misaligned_inputs(invalid: str) -> None:
    losses = torch.ones(2)  # [2]
    valid = torch.ones(2, dtype=torch.bool)  # [2]
    counts = torch.ones(2)  # [2]
    if invalid == "loss_rank":
        losses = losses.reshape(1, 2)  # [1,2]
        valid = valid.reshape(1, 2)  # [1,2]
        counts = counts.reshape(1, 2)  # [1,2]
    elif invalid == "valid_shape":
        valid = valid[:1]  # [1], would silently broadcast
    elif invalid == "valid_dtype":
        valid = valid.float()  # [2]
    elif invalid == "valid_device":
        valid = valid.to("meta")  # [2]
    elif invalid == "count_shape":
        counts = counts[:1]  # [1]
    else:
        counts = counts.to("meta")  # [2]
    item = ModalityLossItems(losses, torch.arange(2), valid, token_counts=counts)
    with pytest.raises(ValueError):
        item.token_sum_and_count()


def test_global_token_mean_all_zero_scales_is_graph_connected_zero() -> None:
    value = torch.tensor([4.0], requires_grad=True)  # [1]
    item = ModalityLossItems(value, torch.tensor([0]), torch.tensor([True]), token_counts=torch.tensor([10]))
    loss, means, _, targets = reduce_global_modality_means_with_activity(
        {"video": item}, {"video": 0.0}, token_mean=True
    )  # [], dict, [6], [6]
    loss.backward()
    assert loss.item() == 0.0 and targets.any()
    # Diagnostics still describe the available targets, even if disabled for training.
    assert means["video"].item() == 4.0
    torch.testing.assert_close(value.grad, torch.zeros(1))

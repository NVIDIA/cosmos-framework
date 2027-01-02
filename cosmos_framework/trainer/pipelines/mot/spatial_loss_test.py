# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Spatial normalization, masked gradients, and the unchanged uniform objective."""

from typing import Any

import pytest
import torch

from cosmos_framework.configs.base.defaults.spatial_loss import SpatialLossConfig
from cosmos_framework.trainer.pipelines.mot.losses import (
    FlowMatchingLossItems,
    compute_flow_matching_loss,
)
from cosmos_framework.trainer.pipelines.mot.spatial_loss import (
    build_spatial_loss_components,
    build_target_spatial_loss_components,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class Flow:
    def train_time_weight(self, t: torch.Tensor, kwargs: dict[str, Any]) -> torch.Tensor:  # [T] -> [T]
        return t.to(**kwargs)  # [T]


@pytest.mark.parametrize("exclude", [False, True])
def test_spatial_and_packed_items_preserve_order_and_gradients(exclude: bool) -> None:
    predictions = [torch.full((1, 2, 1, 2), float(i + 1), requires_grad=True) for i in range(4)]  # list[[C,T,H,W]]
    masks = [torch.zeros(2, 1, 1) for _ in predictions]  # list[[T,1,1]]
    masks[2].fill_(1)  # [T,1,1]
    weights = torch.zeros(6, 2, 1, 2)  # [G,T,H,W]
    weights[-1, :, :, 0] = 4  # [T,H]
    components = [None, weights, weights, None]
    times = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])  # [B,T]
    items = FlowMatchingLossItems()
    actual, per_item = compute_flow_matching_loss(
        predictions,
        [torch.zeros_like(value) for value in predictions],
        masks,
        times,
        True,
        Flow(),
        {},
        exclude_fully_conditioned_items=exclude,
        item_losses=items,
        spatial_components=components,
    )  # [], [B]
    expected_items = []
    for i, prediction in enumerate(predictions):
        # Independent pixel/time reduction, including the fully conditioned item.
        errors = prediction.square().mean(dim=0)  # [T,H,W]
        frame_errors = errors.mean(dim=(1, 2)) if components[i] is None else errors[:, 0, 0]  # [T]
        expected_items.append((frame_errors * (1 - masks[i][:, 0, 0]) * times[i]).mean())  # []
    expected = torch.stack(expected_items).sum() / (3 if exclude else 4)  # []
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(per_item, torch.tensor([1.0, 4.0, 0.0, 16.0]))
    assert items.valid is not None and items.valid.tolist() == [True, True, False, True]
    assert items.weighted_losses is not None
    torch.testing.assert_close(items.weighted_losses, torch.stack(expected_items))
    actual_gradients = torch.autograd.grad(actual, predictions, retain_graph=True)  # tuple[[C,T,H,W]]
    expected_gradients = torch.autograd.grad(expected, predictions)  # tuple[[C,T,H,W]]
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual_gradient, expected_gradient)


def test_diagnostics_use_configured_group_names() -> None:
    pred = torch.ones(1, 1, 1, 2, requires_grad=True)  # [C,T,H,W]
    target = torch.zeros_like(pred)  # [C,T,H,W]
    presence = torch.tensor([[[[False, False]]], [[[True, False]]]])  # [G,T,H,W]
    config = SpatialLossConfig(("base", "detail"), {"base": 1.0, "detail": 4.0}, {"detail": 0})
    components = build_spatial_loss_components([pred], None, None, config, [presence])  # list[[G,T,H,W] or None]
    condition = torch.zeros(1, 1, 1)  # [T,1,1]
    times = torch.ones(1, 1)  # [B,T]
    metrics: dict[str, torch.Tensor] = {}
    loss, _ = compute_flow_matching_loss(
        [pred],
        [target],
        [condition],
        times,
        True,
        Flow(),
        {},
        spatial_components=components,
        spatial_metrics=metrics,
        spatial_group_names=config.group_names,
    )  # [],[B]
    loss.backward()
    torch.testing.assert_close(metrics["spatial_loss_weight_share/detail"], torch.tensor(0.8))
    torch.testing.assert_close(metrics["spatial_loss_weight_share/base"], torch.tensor(0.2))


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_uniform_weights_preserve_loss_gradient_and_time_weighting(active: bool, batched: bool) -> None:
    shape = (1, 2, 3, 2, 2) if batched else (2, 3, 2, 2)
    pred = torch.arange(24, dtype=torch.float32).reshape(shape).requires_grad_()  # [1,2,3,2,2] or [2,3,2,2]
    target = torch.zeros_like(pred)  # [2,3,2,2]
    mask = torch.tensor([1, 0, 0], dtype=torch.float32).reshape(3, 1, 1)  # [3,1,1]
    times = torch.tensor([[2.0, 3.0, 5.0]])  # [1,3]
    options = dict(
        pred=[pred],
        target=[target],
        condition_mask=[mask],
        timesteps=times,
        has_valid_tokens=True,
        rectified_flow=Flow(),
        tensor_kwargs_fp32={},
        normalize_by_active=active,
    )
    reference, _ = compute_flow_matching_loss(**options)
    reference_grad = torch.autograd.grad(reference, pred)[0]  # [2,3,2,2]
    components = torch.zeros(6, 3, 2, 2)  # [6,3,2,2]
    components[1] = 0.25  # [3,2,2]
    actual, _ = compute_flow_matching_loss(**options, spatial_components=[components])
    actual_grad = torch.autograd.grad(actual, pred)[0]  # [2,3,2,2]
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(actual_grad, reference_grad)


def test_zero_weight_cell_has_zero_direct_gradient_and_region_shares() -> None:
    pred = torch.tensor([[[[2.0, 3.0], [4.0, 5.0]]]], requires_grad=True)  # [1,1,2,2]
    components = torch.zeros(6, 1, 2, 2)  # [6,1,2,2]
    components[2, 0, 0, 0] = 4  # []
    components[3, 0, 1, 0] = 4  # []
    components[1, 0, 1, 1] = 1  # []
    metrics: dict[str, torch.Tensor] = {}
    loss, _ = compute_flow_matching_loss(
        [pred],
        [torch.zeros_like(pred)],
        [torch.zeros(1, 1, 1)],
        torch.ones(1, 1),
        True,
        Flow(),
        {},
        spatial_components=[components],
        spatial_metrics=metrics,
        spatial_group_names=("base", "foreground", "detail_a", "detail_b", "ignored", "other"),
    )  # [], [1]
    loss.backward()
    assert pred.grad is not None
    assert pred.grad[0, 0, 0, 1] == 0
    torch.testing.assert_close(loss, torch.tensor((4 * 4 + 16 * 4 + 25) / 9))
    torch.testing.assert_close(
        sum(v for k, v in metrics.items() if k.startswith("spatial_loss_share")), torch.tensor(1.0)
    )
    assert metrics["spatial_loss_share/ignored"] == 0


def test_fully_zero_weight_sample_is_finite_and_not_supervised() -> None:
    pred = torch.ones(1, 2, 3, 2, 2, requires_grad=True)  # [1,2,3,2,2]
    collector = FlowMatchingLossItems()
    loss, per_item = compute_flow_matching_loss(
        [pred],
        [torch.zeros_like(pred)],
        [torch.zeros(3, 1, 1)],
        torch.ones(1, 1),
        True,
        Flow(),
        {},
        normalize_by_active=True,
        exclude_fully_conditioned_items=True,
        item_losses=collector,
        spatial_components=[torch.zeros(6, 3, 2, 2)],
    )  # [], [1]
    loss.backward()
    assert torch.isfinite(loss) and loss == 0 and per_item[0] == 0
    assert collector.valid is not None and not collector.valid[0]
    assert pred.grad is not None and torch.count_nonzero(pred.grad) == 0


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("exclude", [False, True])
def test_ragged_multiview_uniform_metric_matches_baseline_without_changing_gradients(
    active: bool, exclude: bool
) -> None:
    predictions = [
        torch.arange(2 * frames * 4, dtype=torch.float32).reshape(1, 2, frames, 2, 2).requires_grad_()
        for frames in (4, 4, 9)
    ]  # list[[1,C,V*LT,H,W]], two samples with item counts [2,1]
    presence = [torch.zeros(2, frames, 2, 2, dtype=torch.bool) for frames in (10, 27)]  # list[[G,V*T,H,W]]
    presence[0][1, :, 0, 0] = True  # [V*T], detail regions over otherwise background
    config = SpatialLossConfig(("base", "detail"), {"base": 0.25, "detail": 4.0}, {"detail": 0})
    components = build_spatial_loss_components(predictions, [2, 1], [2, 2, 3], config, presence)
    components[2] = None  # An unweighted vision sample shares the packed feature-width bucket.
    masks = [torch.zeros(frames, 1, 1) for frames in (4, 4, 9)]  # list[[V*LT,1,1]]
    masks[0].fill_(1)  # [V*LT,1,1], fully conditioned control
    masks[1][0] = 1  # [1,1]
    times = torch.arange(1, 28, dtype=torch.float32).reshape(3, 9)  # [N,max_T]
    options = dict(
        pred=predictions,
        target=[torch.zeros_like(p) for p in predictions],
        condition_mask=masks,
        timesteps=times,
        has_valid_tokens=True,
        rectified_flow=Flow(),
        tensor_kwargs_fp32={},
        normalize_by_active=active,
        exclude_fully_conditioned_items=exclude,
    )
    baseline, _ = compute_flow_matching_loss(**options)  # [], [N]
    metrics: dict[str, torch.Tensor] = {}
    items = FlowMatchingLossItems()
    loss, raw = compute_flow_matching_loss(
        **options,
        spatial_components=components,
        spatial_metrics=metrics,
        item_losses=items,
    )  # [], [N]
    expected_raw, expected_weighted = [], []
    for i, prediction in enumerate(predictions):
        error = prediction[0].square().mean(dim=0)  # [T,H,W]
        if components[i] is None:
            frame_error = error.mean(dim=(1, 2))  # [T]
        else:
            weight = components[i].sum(dim=0)  # [T,H,W]
            frame_error = (error * weight).sum(dim=(1, 2)) / weight.sum(dim=(1, 2))  # [T]
        noisy = 1 - masks[i].reshape(-1)  # [T]
        denominator = noisy.sum().clamp_min(1) if active else len(noisy)  # [] or int
        expected_raw.append((frame_error * noisy).sum() / denominator)  # []
        expected_weighted.append((frame_error * noisy * times[i, : len(noisy)]).sum() / denominator)  # []
    expected = torch.stack(expected_weighted).sum() / (2 if exclude else 3)  # []
    torch.testing.assert_close(raw, torch.stack(expected_raw))
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(metrics["flow_matching_loss_vision_uniform"], baseline)
    assert not metrics["flow_matching_loss_vision_uniform"].requires_grad
    actual_grad = torch.autograd.grad(loss, predictions, retain_graph=True)  # tuple[[1,C,T,H,W]]
    expected_grad = torch.autograd.grad(expected, predictions)  # tuple[[1,C,T,H,W]]
    for a, b in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(a, b)


def test_uniform_metric_includes_cells_with_zero_spatial_weight() -> None:
    pred = torch.full((1, 2, 1, 1), 3.0, requires_grad=True)  # [C,T,H,W]
    metrics: dict[str, torch.Tensor] = {}
    loss, _ = compute_flow_matching_loss(
        [pred],
        [torch.zeros_like(pred)],
        [torch.zeros(2, 1, 1)],
        torch.ones(1, 2),
        True,
        Flow(),
        {},
        spatial_components=[torch.zeros(6, 2, 1, 1)],
        spatial_metrics=metrics,
        normalize_by_active=True,
        exclude_fully_conditioned_items=True,
    )  # [], [1]
    assert loss == 0
    torch.testing.assert_close(metrics["flow_matching_loss_vision_uniform"], torch.tensor(9.0))


def test_uniform_metric_is_zero_on_ranks_without_noisy_tokens() -> None:
    pred = torch.ones(1, 1, 1, 1, requires_grad=True)  # [C,T,H,W]
    metrics: dict[str, torch.Tensor] = {}
    loss, _ = compute_flow_matching_loss(
        [pred],
        [torch.zeros_like(pred)],
        [torch.ones(1, 1, 1)],
        torch.ones(1, 1),
        False,
        Flow(),
        {},
        spatial_components=[None],
        spatial_metrics=metrics,
    )  # [], [1]
    loss.backward()
    assert metrics["flow_matching_loss_vision_uniform"] == 0
    assert not metrics["flow_matching_loss_vision_uniform"].requires_grad


def test_build_target_spatial_loss_components_multi_ref_arbitrary_counts_and_shapes() -> None:
    config = SpatialLossConfig(
        ("background", "face"), {"background": 1.0, "face": 11.0}, {"face": 0}, allow_unweighted_batches=True
    )
    # Packed batch with 4 logical samples:
    # - sample 0: 3 vision items (2 refs with mismatched resolutions + 1 target [1,1,1,2,2]) with face presence
    # - sample 1: 1 vision item (T2I target) with None presence -> unweighted
    # - sample 2: 0 vision items (text-only) with None presence -> skipped cleanly
    # - sample 3: 4 vision items (3 refs with arbitrary shapes + 1 target [1,1,1,3,2]) with face presence
    latents = [
        torch.zeros(1, 4, 1, 5, 3),  # sample 0 ref 0
        torch.zeros(1, 4, 1, 3, 7),  # sample 0 ref 1
        torch.zeros(1, 4, 1, 2, 2),  # sample 0 target (index 2)
        torch.zeros(1, 4, 1, 4, 4),  # sample 1 target (index 3)
        torch.zeros(1, 4, 1, 6, 4),  # sample 3 ref 0
        torch.zeros(1, 4, 1, 2, 5),  # sample 3 ref 1
        torch.zeros(1, 4, 1, 8, 8),  # sample 3 ref 2
        torch.zeros(1, 4, 1, 3, 2),  # sample 3 target (index 7)
    ]
    p0 = torch.zeros(2, 1, 2, 2, dtype=torch.bool)
    p0[0] = True
    p0[1, 0, 0, 1] = True
    p0[0, 0, 0, 1] = False
    p3 = torch.zeros(2, 1, 3, 2, dtype=torch.bool)
    p3[0] = True
    p3[1, 0, 2, 0] = True
    p3[0, 0, 2, 0] = False

    components = build_target_spatial_loss_components(
        latents=latents,
        counts=[3, 1, 0, 4],
        views=[1] * len(latents),
        config=config,
        native_presence=[p0, None, None, p3],
    )
    assert len(components) == len(latents)
    for idx in (0, 1, 3, 4, 5, 6):
        assert components[idx] is None
    assert components[2] is not None and components[2].shape == (2, 1, 2, 2)
    torch.testing.assert_close(components[2][1, 0, 0, 1], torch.tensor(11.0))
    torch.testing.assert_close(components[2][0, 0, 0, 0], torch.tensor(1.0))
    assert components[7] is not None and components[7].shape == (2, 1, 3, 2)
    torch.testing.assert_close(components[7][1, 0, 2, 0], torch.tensor(11.0))
    torch.testing.assert_close(components[7][0, 0, 0, 0], torch.tensor(1.0))

    # Works with default counts=None, views=None (1 item, 1 view per sample).
    single = build_target_spatial_loss_components([latents[2]], None, None, config, [p0])
    assert len(single) == 1 and single[0] is not None
    torch.testing.assert_close(single[0], components[2])


def test_build_target_spatial_loss_components_rejects_invalid_inputs() -> None:
    config = SpatialLossConfig(("background", "face"), {"background": 1.0, "face": 11.0}, {"face": 0})
    presence = torch.ones(2, 1, 2, 2, dtype=torch.bool)
    latents = [torch.zeros(1, 4, 1, 2, 2)]

    with pytest.raises(ValueError, match="requires vision targets"):
        build_target_spatial_loss_components(None, [1], [1], config, [presence])
    with pytest.raises(ValueError, match="ownership mismatch"):
        build_target_spatial_loss_components(latents, [2], [1], config, [presence])
    with pytest.raises(ValueError, match="ownership mismatch"):
        build_target_spatial_loss_components(latents, [1], [1, 1], config, [presence])
    with pytest.raises(ValueError, match="target-aligned dataloader masks"):
        build_target_spatial_loss_components(latents, [1], [1], config, None)
    with pytest.raises(ValueError, match="target-aligned dataloader masks"):
        build_target_spatial_loss_components(latents, [1], [1], config, [presence, None])
    with pytest.raises(ValueError, match="mask for every supervised sample"):
        build_target_spatial_loss_components([latents[0], latents[0]], [1, 1], [1, 1], config, [presence, None])
    allow_unweighted = SpatialLossConfig(
        ("background", "face"), {"background": 1.0, "face": 11.0}, {"face": 0}, allow_unweighted_batches=True
    )
    with pytest.raises(ValueError, match="needs a vision target"):
        build_target_spatial_loss_components(latents, [0, 1], [1], allow_unweighted, [presence, None])

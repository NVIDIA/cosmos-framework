# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Independent value/gradient checks for packed flow-matching reductions."""

import copy
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from cosmos_framework.datasets.generator.action.utils.unified_action_schema import (
    UNIFIED_ACTION_DIM,
    UNIFIED_ACTION_SLOT_GROUPS,
)
from cosmos_framework.generation.diffusion.process import RectifiedFlow
from cosmos_framework.generation.diffusion.schedules import TrainTimeWeight
from cosmos_framework.trainer.pipelines.mot import losses as flow_matching
from cosmos_framework.trainer.pipelines.mot.losses import (
    ActionSlotLossStats,
    FlowMatchingLossItems,
    compute_flow_matching_loss,
)


class _NonuniformFlow:
    scale: float

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def train_time_weight(self, timesteps: torch.Tensor, tensor_kwargs: dict[str, Any]) -> torch.Tensor:  # [T] -> [T]
        return 0.5 + self.scale * timesteps.to(**tensor_kwargs).square()  # [T]


@dataclass
class _Case:
    pred: list[torch.Tensor]  # modality-specific shapes
    target: list[torch.Tensor]  # same shapes as pred
    masks: list[torch.Tensor]  # [T,1,...] or [1,T]
    timesteps: torch.Tensor  # [B,1] or [B,T_max]
    flows: _NonuniformFlow | list[_NonuniformFlow]
    raw_widths: list[int | None] | None = None
    valid_channels: list[torch.Tensor] | None = None  # list[[D_mask]]
    time_axis: int = 0
    row_weights: list[torch.Tensor | None] | None = None  # list[[T,1] or None]


def _case(modality: str, shared_timestep: bool = False, device: str = "cpu") -> _Case:
    torch.manual_seed(631)
    if modality == "vision":
        shapes = [(2, 3, 2, 2), (1, 2, 2, 1, 3)]
        masks = [
            torch.tensor([0.0, 1.0, 0.0], device=device)[:, None, None],
            torch.ones(2, 1, 1, device=device),
        ]  # list[[T,1,1]]
    elif modality == "sound":
        shapes = [(3, 3), (2, 5)]
        masks = [
            torch.tensor([[0.0, 1.0, 0.0]], device=device),
            torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0]], device=device),
        ]  # list[[1,T]]
    else:
        shapes = [(3, 64), (2, 64), (4, 64), (2, 64)]
        masks = [
            torch.tensor(values, device=device)[:, None]
            for values in ([0.0, 1.0, 0.0], [1.0, 0.0], [0.0] * 4, [1.0, 1.0])
        ]  # list[[T,1]]
    time_axis = 1 if modality == "sound" else 0
    max_frames = 1 if shared_timestep else max(mask.shape[time_axis] for mask in masks)
    timesteps = (
        torch.linspace(0.1, 0.9, len(shapes) * max_frames, device=device)
        .reshape(len(shapes), max_frames)
        .requires_grad_()
    )  # [B,1] or [B,T_max]
    case = _Case(
        pred=[torch.randn(shape, device=device, requires_grad=True) for shape in shapes],  # list[[*shape]]
        target=[torch.randn(shape, device=device, requires_grad=True) for shape in shapes],  # list[[*shape]]
        masks=masks,
        timesteps=timesteps,
        flows=_NonuniformFlow() if shared_timestep else [_NonuniformFlow(1.0 + i) for i in range(len(shapes))],
        time_axis=time_axis,
    )
    if modality == "action":
        case.raw_widths = [UNIFIED_ACTION_DIM, 7, None, UNIFIED_ACTION_DIM]
        case.valid_channels = [
            torch.arange(64, device=device) % 3 == 0,
            torch.arange(64, device=device) % 2 == 0,
            torch.zeros(64, dtype=torch.bool, device=device),
            torch.ones(UNIFIED_ACTION_DIM, dtype=torch.bool, device=device),
        ]  # list[[D_mask]]
    return case


def _reference(
    case: _Case,
    normalize: bool,
    exclude: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute each item's mathematical mean directly, with explicit element eligibility."""
    plain: list[torch.Tensor] = []
    weighted: list[torch.Tensor] = []
    valid: list[torch.Tensor] = []
    active: list[torch.Tensor] = []
    slots = len(UNIFIED_ACTION_SLOT_GROUPS)
    slot_loss = torch.zeros(len(case.pred), slots, device=case.timesteps.device)  # [B,S]
    slot_count = torch.zeros_like(slot_loss)  # [B,S]
    for i, (prediction, target, mask) in enumerate(zip(case.pred, case.target, case.masks, strict=True)):
        raw = case.raw_widths[i] if case.raw_widths is not None else None
        if raw is not None:
            prediction, target = prediction[:, :raw], target[:, :raw]  # each [T,D_raw]
        error = (prediction - target).square()  # [*item_shape]
        if case.row_weights is not None and case.row_weights[i] is not None:
            error = error * case.row_weights[i].to(dtype=error.dtype, device=error.device)  # [T,D_raw]
        eligible = torch.ones_like(error)  # [*item_shape]
        if case.valid_channels is not None:
            eligible = eligible * case.valid_channels[i][: error.shape[-1]]  # [T,D_raw]
        noisy = 1 - mask  # [T,1,...] or [1,T]
        numerator = error * eligible * noisy  # [*item_shape]
        denominator = (eligible * noisy).sum() if normalize else eligible.sum()  # []
        denominator = denominator.clamp_min(1)  # []
        plain.append(numerator.sum() / denominator)  # []
        frames = mask.shape[case.time_axis]
        timestep = case.timesteps[i, :frames]  # [1] or [T]
        scale = case.flows[i].scale if isinstance(case.flows, list) else case.flows.scale
        weights = 0.5 + scale * timestep.square()  # [1] or [T]
        weight_shape = [1] * mask.ndim
        weight_shape[case.time_axis] = -1
        weighted_error = numerator * weights.reshape(weight_shape)  # [*item_shape]
        weighted.append(weighted_error.sum() / denominator)  # []
        active.append(noisy.ne(0).any())  # []
        valid.append((eligible * noisy).ne(0).any())  # []
        if raw == UNIFIED_ACTION_DIM and case.valid_channels is not None:
            with torch.no_grad():
                channels = case.valid_channels[i][:raw]  # [D_raw]
                for j, (_, section) in enumerate(UNIFIED_ACTION_SLOT_GROUPS):
                    count = channels[section].sum()  # []
                    divisor = (noisy.sum() if normalize else noisy.numel()) * count  # []
                    slot_count[i, j] = count.gt(0)  # []
                    slot_loss[i, j] = weighted_error[..., section].sum() / divisor.clamp_min(1)  # []
    item_weighted = torch.stack(weighted)  # [B]
    included = torch.stack(active).to(item_weighted.dtype) if exclude else torch.ones_like(item_weighted)  # [B]
    scalar = (item_weighted * included).sum() / included.sum().clamp_min(1)  # []
    return (
        scalar,
        torch.stack(plain),
        item_weighted,
        torch.stack(valid),
        slot_loss,
        slot_count,
    )  # [],[B],[B],[B],[B,S],[B,S]


def _actual(
    case: _Case, normalize: bool, exclude: bool, has_valid_tokens: bool = True
) -> tuple[torch.Tensor, torch.Tensor, FlowMatchingLossItems, ActionSlotLossStats]:
    items = FlowMatchingLossItems()
    stats = ActionSlotLossStats(
        sample_loss=torch.zeros(len(case.pred), len(UNIFIED_ACTION_SLOT_GROUPS), device=case.timesteps.device),  # [B,S]
        sample_count=torch.zeros(
            len(case.pred), len(UNIFIED_ACTION_SLOT_GROUPS), device=case.timesteps.device
        ),  # [B,S]
    )
    raw_dims = (
        None
        if case.raw_widths is None
        else [None if width is None else torch.tensor(width, device=case.timesteps.device) for width in case.raw_widths]
    )  # list[[]] or None
    result = compute_flow_matching_loss(
        pred=case.pred,
        target=case.target,
        condition_mask=case.masks,
        timesteps=case.timesteps,
        has_valid_tokens=has_valid_tokens,
        rectified_flow=cast(RectifiedFlow | list[RectifiedFlow], case.flows),
        tensor_kwargs_fp32={"dtype": torch.float32, "device": case.timesteps.device},
        raw_action_dim=raw_dims,
        action_valid_mask=case.valid_channels,
        normalize_by_active=normalize,
        exclude_fully_conditioned_items=exclude,
        action_slot_stats=stats,
        item_losses=items,
        time_axis=case.time_axis,
        row_weights=case.row_weights,
    )
    return *result, items, stats


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "modality,normalize,exclude,shared",
    [
        ("vision", False, False, True),
        ("vision", True, True, False),
        ("sound", False, False, False),
        ("action", False, True, False),
        ("action", True, False, True),
    ],
)
def test_packed_loss_matches_independent_reference(modality: str, normalize: bool, exclude: bool, shared: bool) -> None:
    case = _case(modality, shared)
    reference_case = copy.deepcopy(case)
    scalar, plain, items, slots = _actual(case, normalize, exclude)
    assert items.weighted_losses is not None and items.valid is not None
    expected, expected_plain, expected_items, expected_valid, expected_slots, expected_counts = _reference(
        reference_case, normalize, exclude
    )
    torch.testing.assert_close(scalar, expected)
    torch.testing.assert_close(plain, expected_plain)
    torch.testing.assert_close(items.weighted_losses, expected_items)
    torch.testing.assert_close(items.valid, expected_valid)
    torch.testing.assert_close(slots.sample_loss, expected_slots)
    torch.testing.assert_close(slots.sample_count, expected_counts)
    assert not slots.sample_loss.requires_grad
    actual_inputs = (*case.pred, *case.target, case.timesteps)
    reference_inputs = (*reference_case.pred, *reference_case.target, reference_case.timesteps)
    upstream = torch.linspace(0.5, 1.5, len(case.pred))  # [B]
    actual_gradients = torch.autograd.grad(
        scalar + (items.weighted_losses * upstream).sum(), actual_inputs
    )  # tuple[[*input_shape]]
    expected_gradients = torch.autograd.grad(
        expected + (expected_items * upstream).sum(), reference_inputs
    )  # tuple[[*input_shape]]
    for actual, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual, expected_gradient, atol=2e-6, rtol=1e-5)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("normalize", [False, True])
def test_packed_action_row_weights_preserve_gradients_and_slot_metrics(normalize: bool) -> None:
    case = _case("action", shared_timestep=True)
    case.row_weights = [torch.tensor([[10.0], [1.0], [1.0]]), None, None, torch.ones(2, 1)]  # list[[T,1] or None]
    reference_case = copy.deepcopy(case)
    scalar, plain, items, slots = _actual(case, normalize, exclude=False)
    assert items.weighted_losses is not None
    expected, expected_plain, expected_items, _, expected_slots, expected_counts = _reference(
        reference_case, normalize, exclude=False
    )
    torch.testing.assert_close(scalar, expected)
    torch.testing.assert_close(plain, expected_plain)
    torch.testing.assert_close(items.weighted_losses, expected_items)
    torch.testing.assert_close(slots.sample_loss, expected_slots)
    torch.testing.assert_close(slots.sample_count, expected_counts)
    actual_gradients = torch.autograd.grad(
        scalar + items.weighted_losses.sum(), (*case.pred, *case.target, case.timesteps)
    )  # tuple[[*input_shape]]
    expected_gradients = torch.autograd.grad(
        expected + expected_items.sum(), (*reference_case.pred, *reference_case.target, reference_case.timesteps)
    )  # tuple[[*input_shape]]
    for actual, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual, expected_gradient, atol=2e-6, rtol=1e-5)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("chunk_budget", [None, 96])
def test_mixed_dtype_groups_preserve_item_rounding_order_and_gradients(
    monkeypatch: pytest.MonkeyPatch, chunk_budget: int | None
) -> None:
    if chunk_budget is not None:
        monkeypatch.setattr(flow_matching, "_PACKED_LOSS_ELEMENTS", chunk_budget)
    torch.manual_seed(923)
    lengths = (2, 3, 4, 2, 1, 2)
    target_dtypes = (torch.float16, torch.float32, torch.float16, torch.float32, torch.float64, torch.float16)
    mask_dtypes = (torch.float16, torch.float32, torch.float16, torch.float32, torch.float16, torch.float32)
    predictions = [torch.randn(t, 32, dtype=torch.float16, requires_grad=True) for t in lengths]  # list[[T,D]]
    targets = [
        torch.randn(t, 32, dtype=dtype, requires_grad=True) for t, dtype in zip(lengths, target_dtypes, strict=True)
    ]  # list[[T,D]]
    masks = [
        (torch.arange(t) % 2).to(dtype)[:, None] for t, dtype in zip(lengths, mask_dtypes, strict=True)
    ]  # list[[T,1]]
    reference_predictions = [p.detach().clone().requires_grad_() for p in predictions]  # list[[T,D]]
    reference_targets = [t.detach().clone().requires_grad_() for t in targets]  # list[[T,D]]
    timesteps = torch.ones(len(lengths), max(lengths))  # [B,T_max]
    plain_reference: list[torch.Tensor] = []
    weighted_reference: list[torch.Tensor] = []
    for i, (prediction, target, mask) in enumerate(zip(reference_predictions, reference_targets, masks, strict=True)):
        error = (prediction - target).square()  # [T,D]
        noisy = 1.0 - mask  # [T,1]
        plain_reference.append((error * noisy).mean())  # []
        weight = timesteps[i, : lengths[i], None]  # [T,1]
        weighted_reference.append((error * weight * noisy).mean())  # []
    expected_plain = torch.stack(plain_reference)  # [B]
    expected_items = torch.stack(weighted_reference)  # [B]
    items = FlowMatchingLossItems()
    scalar, plain = compute_flow_matching_loss(
        pred=predictions,
        target=targets,
        condition_mask=masks,
        timesteps=timesteps,
        has_valid_tokens=True,
        rectified_flow=cast(RectifiedFlow, SimpleNamespace(train_time_weight=TrainTimeWeight(None))),
        tensor_kwargs_fp32={"dtype": torch.float32},
        item_losses=items,
    )
    assert items.weighted_losses is not None and items.valid is not None
    torch.testing.assert_close(plain, expected_plain, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(items.weighted_losses, expected_items, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(scalar, expected_items.mean(), atol=1e-7, rtol=1e-6)
    assert items.valid.all()
    weights = torch.linspace(0.5, 1.5, len(lengths))  # [B]
    actual_grads = torch.autograd.grad(
        (items.weighted_losses * weights).sum(), (*predictions, *targets)
    )  # tuple[[T,D]]
    expected_grads = torch.autograd.grad(
        (expected_items * weights).sum(), (*reference_predictions, *reference_targets)
    )  # tuple[[T,D]]
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-4)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_wide_half_precision_loss_preserves_finite_mean_and_weight_dtype(dtype: torch.dtype) -> None:
    prediction = torch.full((1, 65_536), 2.0, dtype=dtype, requires_grad=True)  # [T,D]
    weighted, plain = compute_flow_matching_loss(
        pred=[prediction],
        target=[torch.zeros_like(prediction)],  # list[[T,D]]
        condition_mask=[torch.zeros(1, 1, dtype=dtype)],  # list[[T,1]]
        timesteps=torch.ones(1, 1),  # [B,1]
        has_valid_tokens=True,
        rectified_flow=cast(RectifiedFlow, SimpleNamespace(train_time_weight=TrainTimeWeight(None))),
        tensor_kwargs_fp32={"dtype": torch.float32},
    )
    # mean() accumulates before casting; FP32 time weights promote only the weighted loss.
    torch.testing.assert_close(weighted, torch.tensor(4.0))  # []
    torch.testing.assert_close(plain, torch.tensor([4.0], dtype=dtype))  # [B]
    weighted.backward()
    torch.testing.assert_close(prediction.grad, torch.full_like(prediction, 4.0 / prediction.numel()))  # [T,D]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("dtype,length", [(torch.float16, 3000), (torch.bfloat16, 300)])
def test_long_half_precision_active_counts_preserve_training_and_slot_normalization(
    dtype: torch.dtype, length: int
) -> None:
    prediction = torch.full((length, 64), 0.125, dtype=dtype, requires_grad=True)  # [T,D]
    reference = prediction.detach().clone().requires_grad_()  # [T,D]
    target = torch.zeros_like(prediction)  # [T,D]
    condition = torch.zeros(length, 1, dtype=dtype)  # [T,1]
    condition[0] = 1  # [1]
    valid = torch.zeros(64, dtype=torch.bool)  # [D]
    for _, section in UNIFIED_ACTION_SLOT_GROUPS:
        valid[section.start] = True  # []
    stats = ActionSlotLossStats(sample_loss=torch.zeros(1, 7), sample_count=torch.zeros(1, 7))  # each [B,S]
    weighted, plain = compute_flow_matching_loss(
        pred=[prediction],
        target=[target],
        condition_mask=[condition],
        timesteps=torch.ones(1, 1),  # [B,1]
        has_valid_tokens=True,
        rectified_flow=cast(RectifiedFlow, SimpleNamespace(train_time_weight=TrainTimeWeight(None))),
        tensor_kwargs_fp32={"dtype": torch.float32},
        raw_action_dim=[torch.tensor(UNIFIED_ACTION_DIM)],  # list[[]]
        action_valid_mask=[valid],
        normalize_by_active=True,
        action_slot_stats=stats,
    )
    # Native sum accumulates before casting: 299/2999 round to 300/3000 in the
    # training dtype, whereas detached slot denominators retain the FP32 counts.
    noisy = 1.0 - condition  # [T,1]
    channels = valid[:UNIFIED_ACTION_DIM].to(dtype)  # [D_raw]
    error = (reference[:, :UNIFIED_ACTION_DIM] - target[:, :UNIFIED_ACTION_DIM]).square() * channels  # [T,D_raw]
    denominator = (noisy.sum() * channels.sum()).clamp_min(1)  # []
    expected_plain = (error * noisy).sum() / denominator  # []
    weighted_error = error * torch.ones(length, 1) * noisy  # [T,D_raw]
    expected_weighted = weighted_error.sum() / denominator  # []
    torch.testing.assert_close(weighted, expected_weighted)
    torch.testing.assert_close(plain, expected_plain[None])  # [B]
    expected_slots = torch.stack(
        [
            weighted_error.detach()[..., section].sum(dtype=torch.float32)
            / (noisy.sum(dtype=torch.float32) * channels[section].sum(dtype=torch.float32)).clamp_min(1)
            for _, section in UNIFIED_ACTION_SLOT_GROUPS
        ]
    )[None]  # [B,S]
    torch.testing.assert_close(stats.sample_loss, expected_slots)
    torch.testing.assert_close(stats.sample_count, torch.ones(1, 7))  # [B,S]
    weighted.backward()
    expected_weighted.backward()
    torch.testing.assert_close(prediction.grad, reference.grad)


@pytest.mark.L0
@pytest.mark.CPU
def test_empty_modality_preserves_connected_zero_items() -> None:
    case = _case("vision")
    scalar, plain, items, slots = _actual(case, False, False, has_valid_tokens=False)
    assert items.weighted_losses is not None and items.valid is not None
    scalar.backward()
    assert scalar.item() == 0
    torch.testing.assert_close(plain, torch.zeros(len(case.pred)))
    torch.testing.assert_close(items.weighted_losses, torch.zeros(len(case.pred)))
    assert not items.valid.any()
    assert not slots.sample_count.any()
    for prediction in case.pred:
        torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction))


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocator/profiler required")
def test_cuda_action_raw_dimensions_do_not_read_device_scalars() -> None:
    case = _case("action", device="cuda")
    _actual(case, True, True)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        _actual(case, True, True)
        torch.cuda.synchronize()
    names = {event.key for event in profile.key_averages()}
    assert "aten::_local_scalar_dense" not in names
    assert "aten::item" not in names

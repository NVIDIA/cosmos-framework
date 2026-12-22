# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Route contract of the control helpers (RF-032-4 T2). Legacy oracle: packages/cosmos3/cosmos3/transfer.py at T —
build_transfer_batch (:842-925), _keep_last_items (:1002-1013), _scatter_mix_flat_ranges (:1035-1052),
_build_no_control_inference_state (:1071-1155), build_control_cfg_postprocess (:1157-1262); the cfg-mix numerics restate
legacy transfer_test.py:1243-1289."""

import dataclasses

import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.trainer.pipelines.mot import control_generation as cg

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _item(value: float, t: int = 5) -> torch.Tensor:
    return torch.full((3, t, 16, 16), value, dtype=torch.bfloat16)


def _request(**overrides):
    base = dict(
        items=[_item(0.5), _item(-0.25)],
        weights=[0.3, 0.7],
        target=torch.zeros(3, 5, 16, 16, dtype=torch.bfloat16),
        condition_frame_indexes=[],
        share_vision_temporal_positions=True,
        control_guidance=1.0,
        control_guidance_interval=None,
    )
    base.update(overrides)
    return base


def test_control_requests_passthrough_and_validation() -> None:
    assert cg.control_requests(None, count=2) is None
    assert cg.control_requests([None, None], count=2) is None
    with pytest.raises(ValueError, match="matching lengths"):
        cg.control_requests([_request()], count=2)
    with pytest.raises(ValueError, match="mixed batches are refused"):
        cg.control_requests([_request(), None], count=2)
    with pytest.raises(ValueError, match="exact keys"):
        cg.control_requests([{**_request(), "extra": 1}], count=1)
    with pytest.raises(ValueError, match="one weight per control item"):
        cg.control_requests([_request(weights=[1.0])], count=1)
    with pytest.raises(ValueError, match="normalised"):
        cg.control_requests([_request(weights=[1.0, 2.0])], count=1)
    # uint8 items are accepted at the request layer (the multiview consumer's raw camera-major pixels, RF-032-MV); the
    # single-view executor still refuses them at its encode (generate_latents_control_test). Other dtypes are refused.
    (uint8_request,) = cg.control_requests(
        [
            _request(
                items=[torch.zeros(3, 5, 16, 16, dtype=torch.uint8), torch.zeros(3, 5, 16, 16, dtype=torch.uint8)],
                target=torch.zeros(3, 5, 16, 16, dtype=torch.uint8),
            )
        ],
        count=1,
    )
    assert uint8_request.items[0].dtype == torch.uint8 and uint8_request.target.dtype == torch.uint8
    with pytest.raises(ValueError, match="floating or uint8"):
        cg.control_requests([_request(items=[torch.zeros(3, 5, 16, 16, dtype=torch.int32), _item(0.1)])], count=1)
    with pytest.raises(ValueError, match="same shape"):
        cg.control_requests([_request(items=[_item(0.5, t=9), _item(0.1)])], count=1)
    with pytest.raises(ValueError, match=r"\[lo, hi\]"):
        cg.control_requests([_request(control_guidance_interval=[1.0])], count=1)
    with pytest.raises(ValueError, match="at least one control item"):
        cg.control_requests([_request(items=[], weights=[])], count=1)
    with pytest.raises(ValueError, match="one entry per item"):
        cg.control_requests([_request(num_views_per_vision_item=[1, 1])], count=1)
    with pytest.raises(ValueError, match="normalised"):  # sums to 1.0 but a weight is negative
        cg.control_requests([_request(weights=[1.5, -0.5])], count=1)
    (request,) = cg.control_requests([_request()], count=1)
    assert isinstance(request, cg.ControlRequest)
    assert request.num_views_per_vision_item == (1, 1, 1)  # default ones, len N+1
    assert request.weights == (0.3, 0.7) and request.condition_frame_indexes == ()
    assert request.share_vision_temporal_positions is True and request.control_guidance_interval is None
    first, second = cg.control_requests([_request(), _request()], count=2)
    assert first != second  # eq=False: identity equality, the tensor fields never reach a generated __eq__


@pytest.mark.parametrize(
    "key",
    ["items", "weights", "target", "condition_frame_indexes", "share_vision_temporal_positions", "control_guidance"],
)
def test_control_request_required_keys_are_never_defaulted(key: str) -> None:
    entry = _request()
    del entry[key]
    with pytest.raises(ValueError, match="exact keys"):
        cg.control_requests([entry], count=1)


@pytest.mark.parametrize("share", [None, 1, "yes"])
def test_share_vision_temporal_positions_must_be_a_bool(share) -> None:
    with pytest.raises(ValueError, match="share_vision_temporal_positions must be a bool"):
        cg.control_requests([_request(share_vision_temporal_positions=share)], count=1)


def test_control_items_plans_and_data() -> None:
    requests = cg.control_requests(
        [_request(condition_frame_indexes=[0], share_vision_temporal_positions=False)], count=1
    )
    items = cg.control_items(requests, 0)
    assert len(items) == 3 and items[-1] is requests[0].target and items[0] is requests[0].items[0]
    assert cg.control_items(None, 0) is None
    plan = SequencePlan(
        has_text=True, has_vision=True, condition_frame_indexes_vision=[7], share_vision_temporal_positions=True
    )
    assert cg.control_plans(None, [plan]) == [plan]
    (planned,) = cg.control_plans(requests, [plan])
    assert planned.condition_frame_indexes_vision == [0] and planned.share_vision_temporal_positions is False
    data = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[torch.zeros(1, 2, 2, 1, 1)] * 3,
        fps_vision=torch.tensor([24.0]),
        num_vision_items_per_sample=[3],
    )
    assert cg.with_control_data(data, None) is data
    data = cg.with_control_data(data, requests)
    assert data.control_weights == [[0.3, 0.7]] and data.num_views_per_vision_item == [1, 1, 1]
    assert data.num_vision_items_per_sample == [3]


def _plan(**overrides) -> SequencePlan:
    return SequencePlan(has_text=True, has_vision=True, **overrides)


def test_no_control_data_keeps_the_last_item_and_drops_the_weights() -> None:
    x0 = [torch.full((1, 2, 2, 1, 1), float(i)) for i in range(5)]  # sample A: 3 items, sample B: 2 items
    data = GenerationDataClean(
        batch_size=2,
        is_image_batch=False,
        x0_tokens_vision=x0,
        fps_vision=torch.tensor([24.0, 24.0]),
        num_vision_items_per_sample=[3, 2],
        control_weights=[[0.3, 0.7], [1.0]],
        num_views_per_vision_item=[1, 1, 1, 1, 1],
    )
    nc = cg.no_control_data(data, [3, 2], [_plan(), _plan()])
    assert [x[0, 0, 0, 0, 0].item() for x in nc.x0_tokens_vision] == [2.0, 4.0]
    assert nc.num_vision_items_per_sample is None and nc.control_weights is None
    assert nc.num_views_per_vision_item == [1, 1] and nc.batch_size == 2 and nc.fps_vision is data.fps_vision
    assert cg.target_item_indexes([3, 2]) == [2, 4] and cg.target_item_indexes([1]) == [0]
    with pytest.raises(AssertionError):  # transfer.py:1100
        cg.no_control_data(GenerationDataClean(batch_size=1, is_image_batch=False), [1], [_plan()])
    plan = _plan(condition_frame_indexes_vision=[0], share_vision_temporal_positions=True)
    (nc_plan,) = cg.no_control_plans([plan])
    assert nc_plan.share_vision_temporal_positions is False and nc_plan.condition_frame_indexes_vision == [0]
    assert nc_plan.vision_temporal_position_groups is None


def test_no_control_data_lidar_items_are_counted_by_the_plans() -> None:
    """transfer.py:1085-1096 / :1105-1106: LiDAR keeps its last item per sample; ``has_lidar=False`` counts 0 items."""
    base = dict(
        batch_size=2,
        is_image_batch=False,
        x0_tokens_vision=["v0", "v1", "v2", "v3"],  # sample A: 2 items, sample B: 2 items
    )
    lidar = ["l0", "l1", "l2"]
    data = GenerationDataClean(
        **base, raw_state_lidar=["r0", "r1", "r2"], x0_tokens_lidar=lidar, num_lidar_items_per_sample=[2, 1]
    )
    nc = cg.no_control_data(data, [2, 2], [_plan(has_lidar=True), _plan(has_lidar=True)])
    assert nc.x0_tokens_lidar == ["l1", "l2"] and nc.raw_state_lidar == ["r1", "r2"]
    assert nc.num_lidar_items_per_sample is None
    # no num_lidar_items_per_sample: one item per has_lidar sample
    data = GenerationDataClean(**base, x0_tokens_lidar=["l0", "l1"])
    assert cg.no_control_data(data, [2, 2], [_plan(has_lidar=True), _plan(has_lidar=True)]).x0_tokens_lidar == [
        "l0",
        "l1",
    ]
    # a sample without has_lidar counts 0 items even when lidar tokens are present (the original's count 0)
    data = GenerationDataClean(**base, x0_tokens_lidar=["l0", "l1"], num_lidar_items_per_sample=[1, 1])
    assert cg.no_control_data(data, [2, 2], [_plan(), _plan()]).x0_tokens_lidar == []
    assert cg.no_control_data(data, [2, 2], [_plan(has_lidar=True), _plan()]).x0_tokens_lidar == ["l0"]


def test_no_control_data_field_policy_is_pinned_per_field() -> None:
    """transfer.py:1112-1134: five vision fields and the two LiDAR fields keep their last item, the per-sample fields pass through,
    every other field of ``GenerationDataClean`` is the constructor default (a sentinel in every field, per category)."""
    keep_last = {
        "raw_state_vision",
        "x0_tokens_vision",
        "temporal_positions_vision",
        "num_views_per_vision_item",
        "vision_view_ids",
    }
    keep_last_lidar = {"raw_state_lidar", "x0_tokens_lidar"}
    passthrough = {
        "rotary_cape_poses_per_sample",
        "camera_pose_sets",
        "batch_size",
        "is_image_batch",
        "fps_vision",
        "fps_lidar",
        "action_stream_views",
        "num_views_per_action_item",
        "raw_state_action",
        "x0_tokens_action",
        "action_domain_id",
        "fps_action",
        "raw_action_dim",
        "raw_state_sound",
        "x0_tokens_sound",
        "fps_sound",
    }
    names = [field.name for field in dataclasses.fields(GenerationDataClean)]
    assert keep_last | keep_last_lidar | passthrough <= set(names)
    values: dict = {}
    for name in names:
        if name in keep_last | keep_last_lidar:
            values[name] = [f"{name}:{index}" for index in range(3)]  # sample A: 2 items, sample B: 1 item
        else:
            values[name] = f"{name}:sentinel"
    values.update(batch_size=2, is_image_batch=False, num_lidar_items_per_sample=[2, 1])
    data = GenerationDataClean(**values)
    nc = cg.no_control_data(data, [2, 1], [_plan(has_lidar=True), _plan(has_lidar=True)])
    default = GenerationDataClean(batch_size=2, is_image_batch=False)
    for name in names:
        result = getattr(nc, name)
        if name in keep_last | keep_last_lidar:
            assert result == [f"{name}:1", f"{name}:2"], name
        elif name in passthrough:
            assert result is getattr(data, name), name
        else:
            assert result == getattr(default, name), name
    assert nc.num_vision_items_per_sample is None and nc.num_lidar_items_per_sample is None


def test_no_control_plans_build_the_originals_thirteen_field_plan() -> None:
    """transfer.py:1136-1153: a fresh plan; ``text_view_ids`` and the radar fields are not carried (constructor default)."""
    plan = SequencePlan(
        has_text=True,
        text_view_ids=[0, 1],
        has_vision=True,
        condition_frame_indexes_vision=[0, 1],
        condition_view_indexes_vision=[2],
        share_vision_temporal_positions=True,
        vision_temporal_position_groups=[0, 0, None],
        has_lidar=True,
        condition_frame_indexes_lidar=[3],
        has_radar=True,
        condition_frame_indexes_radar=[4],
        has_action=True,
        condition_frame_indexes_action=[5],
        action_start_frame_offset=7,
        has_sound=True,
        condition_frame_indexes_sound=[6],
    )
    (nc_plan,) = cg.no_control_plans([plan])
    assert nc_plan is not plan
    assert nc_plan == SequencePlan(
        has_text=True,
        has_vision=True,
        condition_frame_indexes_vision=[0, 1],
        condition_view_indexes_vision=[2],
        share_vision_temporal_positions=False,
        vision_temporal_position_groups=None,
        has_lidar=True,
        condition_frame_indexes_lidar=[3],
        has_action=True,
        condition_frame_indexes_action=[5],
        action_start_frame_offset=7,
        has_sound=True,
        condition_frame_indexes_sound=[6],
    )
    assert nc_plan.text_view_ids is None and nc_plan.has_radar is False and nc_plan.condition_frame_indexes_radar == []
    assert plan.share_vision_temporal_positions is True and plan.vision_temporal_position_groups == [0, 0, None]


def test_control_guidance_builder_and_mix_restate_the_legacy_numerics() -> None:
    assert cg.control_guidance(None) is None
    assert cg.control_guidance(cg.control_requests([_request(control_guidance=1.0)], count=1)) is None  # :1178-1179
    guide = cg.control_guidance(
        cg.control_requests([_request(control_guidance=2.0, control_guidance_interval=[200.0, 800.0])], count=1)
    )
    assert guide == cg.ControlGuidance(guidance=2.0, interval=(200.0, 800.0))
    assert guide.active(torch.tensor([[500.0]]))
    assert not guide.active(torch.tensor([[200.0]])) and not guide.active(torch.tensor([[900.0]]))
    assert not guide.active(torch.tensor([[800.0]]))  # both bounds are strict (transfer.py:1207-1210)
    assert guide.cfg_branches(torch.tensor([[500.0]])) == ("cond_no_control",)
    assert guide.cfg_branches(torch.tensor([[100.0]])) == ()
    assert cg.ControlGuidance(guidance=1.5, interval=None).active(torch.tensor([[0.0]]))
    # legacy transfer_test.py:1243-1289: control_guidance 2.0 with text guidance 3.0 -> eff = 1 + (2-1)/3
    assert guide.effective(3.0) == pytest.approx(1.0 + 1.0 / 3.0)
    assert guide.effective(1.0) == 2.0
    with pytest.raises(ValueError, match="text guidance scale 0.0"):
        guide.effective(0.0)
    # the mix touches the target item only: controls (index 0, 1) untouched, target (index 2) = nc + eff * (full - nc)
    conditional = [torch.zeros(4), torch.zeros(4), torch.full((4,), 3.0)]
    no_control = [torch.full((4,), 1.0)]
    mixed = cg.mix_control_velocities(conditional, no_control, [2], effective=1.5)
    assert mixed[0] is conditional[0] and mixed[1] is conditional[1]
    assert torch.allclose(mixed[2], torch.full((4,), 1.0 + 1.5 * (3.0 - 1.0)))
    with pytest.raises(AssertionError, match="shape mismatch"):
        cg.mix_control_velocities(conditional, [torch.ones(3)], [2], effective=1.5)
    with pytest.raises(AssertionError, match="dtype mismatch"):
        cg.mix_control_velocities(conditional, [torch.ones(4, dtype=torch.bfloat16)], [2], effective=1.5)


def test_mix_control_velocities_over_a_multi_sample_batch() -> None:
    # sample A: items 0, 1 (controls), 2 (target); sample B: items 3 (control), 4 (target)
    conditional = [torch.full((2,), float(i)) for i in range(5)]
    no_control = [torch.full((2,), -1.0), torch.full((2,), 10.0)]
    mixed = cg.mix_control_velocities(conditional, no_control, cg.target_item_indexes([3, 2]), effective=0.5)
    for index in (0, 1, 3):
        assert mixed[index] is conditional[index]
    assert torch.allclose(mixed[2], torch.full((2,), -1.0 + 0.5 * (2.0 + 1.0)))
    assert torch.allclose(mixed[4], torch.full((2,), 10.0 + 0.5 * (4.0 - 10.0)))
    assert [float(c[0]) for c in conditional] == [0.0, 1.0, 2.0, 3.0, 4.0]  # the inputs are not mutated


def test_control_guidance_must_agree_across_a_batch() -> None:
    with pytest.raises(ValueError, match="share control_guidance"):
        cg.control_guidance(
            cg.control_requests([_request(control_guidance=1.5), _request(control_guidance=2.0)], count=2)
        )


@pytest.mark.parametrize("branch", ["trainer", "transfer"])
def test_no_control_repack_preserves_action_poses(branch: str) -> None:
    from cosmos_framework.contracts.representation import SampleCameraPoses
    from cosmos_framework.data.sequence_packing import pack_input_sequence
    from cosmos_framework.inference.pipelines.transfer import _build_no_control_inference_state
    from cosmos_framework.model.mot.attention.pose_rotary_cape import camera_pose_per_token

    views = torch.eye(4).repeat(2, 1, 1)
    views[:, 0, 3] = torch.tensor([1.0, 2.0])
    data = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[torch.randn(1, 2, 4, 4, 4) for _ in range(2)],
        fps_vision=torch.tensor([15.0]),
        num_vision_items_per_sample=[2],
        num_views_per_vision_item=[2, 2],
        x0_tokens_action=[torch.randn(8, 9)],
        fps_action=torch.tensor([15.0]),
        num_views_per_action_item=[2],
        camera_pose_sets=[SampleCameraPoses(torch.eye(4), views, views)],
    )
    plans = [
        _plan(
            has_action=True,
            condition_frame_indexes_vision=[0],
            condition_frame_indexes_action=list(range(8)),
            action_start_frame_offset=1,
        )
    ]
    if branch == "trainer":
        data = cg.no_control_data(data, [2], plans)
        plans = cg.no_control_plans(plans)
    else:
        state = _build_no_control_inference_state(plans, data)
        assert state is not None
        plans, data, _ = state
    packed = pack_input_sequence(
        plans,
        [[10, 11]],
        data,
        torch.zeros(1),
        special_tokens={"eos_token_id": 1, "start_of_generation": 2, "end_of_generation": 3},
        latent_patch_size=2,
        action_dim=9,
        sound_base_temporal_compression_factor=1,
        lidar_temporal_compression_factor=1,
        radar_temporal_compression_factor=1,
    )
    assert packed.camera_pose_sets is not None and packed.action is not None
    poses = camera_pose_per_token(packed, packed.camera_pose_sets)
    torch.testing.assert_close(poses[packed.action.sequence_indexes], views.repeat_interleave(4, dim=0))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest
import torch
import torch.nn.functional as F

from cosmos_framework.model.mot.attention.multiview_mask import (
    CaptionMaskItem,
    SensorMaskItem,
    _multiview_mask_mod,
    build_flex_cudnn_mask,
    build_multiview_flex_metadata,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("pattern", ["cross_view", "own_view"])
@pytest.mark.parametrize("action_control", [False, True])
@pytest.mark.parametrize("action_start", [0, 1])
@pytest.mark.parametrize("with_radar", [False, True])
def test_role_group_time_mask_matches_reference_and_gradients(
    pattern: str, action_control: bool, action_start: int, with_radar: bool
) -> None:
    # Raw-rate actions share camera groups, regardless of legacy sensor/control
    # classification. WSM remains a distinct same-group-only control role.
    items: list[SensorMaskItem] = []
    rows: list[tuple[int, str, float]] = []
    for group in range(3 if with_radar else 2):
        for role in ("radar",) if group == 2 else ("video", "action", "wsm"):
            times = [0.0, 0.4, 0.8] if role != "action" else [(i + action_start) / 10 for i in range(9)]
            items.append(
                SensorMaskItem(
                    token_shape=(len(times), 1, 1),
                    condition_mask=torch.zeros(len(times), dtype=torch.bool),
                    num_views=1,
                    view_offset=group,
                    is_control=action_control if role == "action" else role == "wsm",
                    seconds_per_frame=0.1 if role == "action" else 0.4,
                    caption_access="all_captions" if role == "radar" else "camera",
                    frame_offset=0,
                    cross_view_action=False,
                    token_role="action" if role == "action" else "sensor",
                    frame_timestamps=torch.tensor(times),
                    is_radar=role == "radar",
                    camera_ids=torch.tensor([group]) if with_radar and role in ("video", "wsm") else None,
                )
            )
            rows.extend((group, role, time) for time in times)
    length = len(rows)
    metadata = build_multiview_flex_metadata(
        gen_seq_len=2 * length,
        full_q_offsets=torch.tensor([0, length, 2 * length]),
        und_seq_len=4,
        causal_offsets=torch.tensor([0, 2, 4]),
        attention_scope="decomposed",
        decomposed_temporal_window_seconds=(-0.4, 0.0),
        sensor_mask_items=[items, items],
        caption_mask_items=[[CaptionMaskItem(0, 1), CaptionMaskItem(1, 1)]] * 2,
        device=torch.device("cpu"),
        includes_first_frame=True,
        action_pattern=pattern,
        radar_camera_visibility=torch.tensor([[True, False, True]]) if with_radar else None,
    )
    expected = torch.zeros((2 * length, 4 + 2 * length), dtype=torch.bool)  # [Q,K]
    for sample in (0, 1):
        for qi, (q_group, q_role, q_time) in enumerate(rows):
            if q_role == "radar":
                expected[sample * length + qi, sample * 2 : sample * 2 + 2] = True  # [2] shared sensor captions
            else:
                expected[sample * length + qi, sample * 2 + q_group] = True  # [] caption ownership
            for ki, (k_group, k_role, k_time) in enumerate(rows):
                own_group = q_group == k_group
                roles_allowed = (
                    q_role != "wsm"
                    and k_role != "wsm"
                    and (pattern == "cross_view" or (q_role in ("video", "radar") and k_role in ("video", "radar")))
                )
                time_allowed = -0.400001 <= k_time - q_time <= 0.000001 or k_time == 0
                # The upstream radar restriction excludes only camera group 1,
                # including its WSM tokens; Action reach still follows A/B.
                hidden_radar_pair = (q_role == "radar" and k_group == 1 and k_role in ("video", "wsm")) or (
                    k_role == "radar" and q_group == 1 and q_role in ("video", "wsm")
                )
                expected[sample * length + qi, 4 + sample * length + ki] = (
                    own_group or (roles_allowed and time_allowed)
                ) and not hidden_radar_pair
    zero = torch.tensor(0)  # []
    queries, keys = torch.arange(2 * length), torch.arange(4 + 2 * length)  # [Q], [K]
    actual = _multiview_mask_mod(metadata)(zero, zero, queries[:, None], keys[None, :])  # [Q,K]
    torch.testing.assert_close(actual, expected)
    endpoints = build_flex_cudnn_mask(metadata)[0].T  # [Q,F]
    decoded = keys[None] < endpoints[:, :1]  # [Q,K]
    for column in range(1, endpoints.shape[1], 2):
        decoded |= (keys[None] >= endpoints[:, column : column + 1]) & (
            keys[None] < endpoints[:, column + 1 : column + 2]
        )  # [Q,K]
    torch.testing.assert_close(decoded, expected)
    torch.manual_seed(11)
    tensors = [torch.randn(1, 2, size, 8, requires_grad=True) for size in (2 * length, 4 + 2 * length, 4 + 2 * length)]
    reference = [tensor.detach().clone().requires_grad_() for tensor in tensors]  # list[[1,H,Q/K,D]]
    output = F.scaled_dot_product_attention(*tensors, attn_mask=decoded)  # [1,H,Q,D]
    target = F.scaled_dot_product_attention(*reference, attn_mask=expected)  # [1,H,Q,D]
    output.square().sum().backward()
    target.square().sum().backward()
    torch.testing.assert_close(output, target)
    for tensor, expected_tensor in zip(tensors, reference, strict=True):
        torch.testing.assert_close(tensor.grad, expected_tensor.grad)


def test_only_stream_patterns_allow_a_shared_caption_in_a_per_view_pack() -> None:
    cameras = SensorMaskItem(
        token_shape=(2, 1, 1),
        condition_mask=torch.zeros(2, dtype=torch.bool),
        num_views=2,
        view_offset=0,
        is_control=False,
        seconds_per_frame=0.1,
        caption_access="camera",
    )

    def build(pattern: str) -> torch.Tensor:
        return build_multiview_flex_metadata(
            gen_seq_len=4,
            full_q_offsets=torch.tensor([0, 2, 4]),
            und_seq_len=3,
            causal_offsets=torch.tensor([0, 2, 3]),
            attention_scope="decomposed",
            decomposed_temporal_window_seconds=(-0.4, 0.0),
            sensor_mask_items=[[cameras], [cameras]],
            caption_mask_items=[[CaptionMaskItem(0, 1), CaptionMaskItem(1, 1)], [CaptionMaskItem(-1, 1)]],
            device=torch.device("cpu"),
            action_pattern=pattern,
        ).view_id

    with pytest.raises(ValueError, match="Sample 1 has 1 captions"):
        build("legacy")
    for pattern in ("cross_view", "own_view"):
        assert build(pattern)[:3].tolist() == [0, 1, -1]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Joint camera, LiDAR and surround radar teacher forcing on the RGB clock."""

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from cosmos_framework.configs.base.defaults.interactive_replay_attention import (
    TeacherForcingReplayPolicyConfig,
)
from cosmos_framework.configs.base.defaults.multiview_attention import (
    MultiviewAttentionConfig,
    MultiviewAttentionMaskConfig,
)
from cosmos_framework.contracts.representation import PackedSequencePort
from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.generator.conditioning.rig_view_embedding import (
    build_radar_camera_visibility,
)
from cosmos_framework.data.sequence_packing.common.sequence import PackedSequence, SequencePlan
from cosmos_framework.data.sequence_packing.generator.packers import (
    make_teacher_forcing_clean_pack,
    pack_input_sequence,
)
from cosmos_framework.model.mot.attention.mot_attention import SplitInfo
from cosmos_framework.model.mot.causal.flex_attention import (
    build_teacher_forcing_multiview_flex_metadata,
)
from cosmos_framework.model.mot.causal.network import (
    InteractiveCosmos3VFMNetwork,
    build_interactive_multiview_mask_items,
)
from cosmos_framework.runtime.manifests.mot import sequence_pack_from_packed_sequence

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _joint_pack(*, given_cameras: bool = False, samples: int = 1, width: int = 1) -> PackedSequence:
    """Pack a rear tele / front wide rig with a corner radar before the front radar."""
    data = GenerationDataClean(
        batch_size=samples,
        is_image_batch=False,
        x0_tokens_vision=[torch.zeros(1, 4, 8, 1, width)] * samples,
        num_vision_items_per_sample=[1] * samples,
        num_views_per_vision_item=[2] * samples,
        vision_view_ids=[torch.tensor([3, 0])] * samples,
        x0_tokens_lidar=[torch.zeros(1, 4, 5, 1, width)] * samples,
        num_lidar_items_per_sample=[1] * samples,
        x0_tokens_radar=[torch.zeros(1, 4, 9, 1, width) for _ in range(4 * samples)],
        num_radar_items_per_sample=[4] * samples,
        fps_vision=torch.tensor([30.0] * samples),
        fps_lidar=torch.tensor([10.0] * samples),
        fps_radar=torch.tensor([20.0] * samples),
    )
    plan = SequencePlan(
        has_text=True,
        has_vision=True,
        has_lidar=True,
        has_radar=True,
        condition_frame_indexes_vision=list(range(4)) if given_cameras else [0],
        condition_frame_indexes_lidar=[] if given_cameras else [0],
        condition_frame_indexes_radar=[] if given_cameras else [0],
        radar_items_per_sensor=2,
        radar_sensor_slots=[3, 0],
    )
    batch = pack_input_sequence(
        sequence_plans=[plan] * samples,
        input_text_indexes=[[1, 2]] * samples,
        gen_data_clean=data,
        input_timesteps=torch.tensor([0.5] * samples),
        special_tokens={"eos_token_id": 3, "start_of_generation": 4, "end_of_generation": 5},
        enable_fps_modulation=True,
        temporal_compression_factor=4,
        lidar_temporal_compression_factor=1,
        radar_temporal_compression_factor=1,
    )
    assert batch.sample_lens == [4 + 49 * width] * samples
    batch.text_caption_lens = [[2, 2]] * samples
    batch.text_caption_view_ids = [[0, 1]] * samples
    return batch


def _policy() -> TeacherForcingReplayPolicyConfig:
    return TeacherForcingReplayPolicyConfig(
        control_visibility="causal",
        controls_read_strict_past_clean_rgb=True,
        clean_pass_causality="chunk",
        multiview_attention_scope="decomposed",
        decomposed_temporal_window_seconds=0.4,
    )


def test_clean_pack_preserves_noisy_radar_targets() -> None:
    batch = _joint_pack()
    clean = make_teacher_forcing_clean_pack(batch)
    assert clean.radar is not None and batch.radar is not None
    assert all(mask.all() for mask in clean.radar.condition_mask)
    assert clean.radar.timesteps.numel() == clean.radar.mse_loss_indexes.numel() == 0
    assert all(idx.numel() == 0 for idx in clean.radar.noisy_frame_indexes)
    assert not batch.radar.condition_mask[1][1]
    assert batch.radar.mse_loss_indexes.numel() == 16
    assert torch.all(batch.radar.timesteps == 0.5)


@pytest.mark.parametrize(("chunk", "expected"), [(1, [0, 1, 1, 2, 2, 2, 3, 3, 3]), (3, [0] + [1] * 8)])
def test_joint_radar_clock(chunk: int, expected: list[int]) -> None:
    batch = _joint_pack()
    assert batch.radar is not None
    # An actual measurement straddles an RGB boundary despite its nominal frame rate.
    times = torch.tensor([0.0, 0.05, 0.10, 0.13, 0.2, 0.25, 0.30, 0.35, 0.40])
    batch.radar.frame_timestamps = [times, times, None, None]
    meta = build_teacher_forcing_multiview_flex_metadata(
        seq_len=128,
        full_q_offsets=torch.tensor([0, 49]),
        sensor_mask_items=build_interactive_multiview_mask_items(cast(PackedSequencePort, batch)),
        device=torch.device("cpu"),
        num_und=128,
        causal_offsets=torch.tensor([0, 4]),
        frames_per_chunk=chunk,
        pass_kind="noisy",
        clean_memory_seq_len=128,
        teacher_forcing_replay_policy=_policy(),
    )
    assert meta.query.causal_step_id[40:49].tolist() == expected
    measured = expected.copy()
    measured[3] = 1
    assert meta.query.causal_step_id[22:31].tolist() == measured
    assert meta.query.causal_step_id[8:13].tolist() == ([0, 1, 2, 3, 3] if chunk == 1 else [0, 1, 1, 1, 1])


def _replay_edges(
    pass_kind: str, chunk: int = 1, *, given_cameras: bool = False, restrict_cameras: bool = True
) -> tuple[torch.Tensor, SplitInfo, torch.Tensor]:
    batch = _joint_pack(given_cameras=given_cameras)
    if given_cameras:
        assert batch.radar is not None
        # The corner scan precedes the first camera. The front radar starts at zero.
        times = torch.arange(9) / 20 - 0.010
        batch.radar.frame_timestamps = [times, times, None, None]
    elif chunk == 3:
        # The last front scan crosses the 400 ms boundary, opening the previous chunk for replay.
        assert batch.radar is not None
        times = torch.tensor([0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.401])
        batch.radar.frame_timestamps = [None, None, times, times]
    original = [
        item.condition_mask for item in build_interactive_multiview_mask_items(cast(PackedSequencePort, batch))[0]
    ]
    packed = make_teacher_forcing_clean_pack(batch) if pass_kind == "clean" else batch
    setattr(packed, "teacher_forcing_pass", pass_kind)
    setattr(packed, "teacher_forcing_original_condition_masks_sensors", original)
    setattr(packed, "teacher_forcing_selected_clean_target_padded_capacity", 128)
    pack = sequence_pack_from_packed_sequence(
        packed_sequence=torch.zeros(53, 1),
        attn_modes=["causal", "full"],
        split_lens=[4, 49],
        sample_lens=[53],
        packed_und_token_indexes=torch.arange(4),
        packed_gen_token_indexes=torch.arange(4, 53),
        cp_world_size=1,
        full_seq_alignment=128,
        causal_seq_alignment=128,
        text_caption_lens=[[2, 2]],
    )
    info = SplitInfo(split_lens=[4, 49], attn_modes=["causal", "full"], sample_lens=[53], actual_len=53)
    poses = torch.randn(128, 57)
    info.rotary_cape_payload = (torch.randn(128, 57), poses)
    network = object.__new__(InteractiveCosmos3VFMNetwork)
    torch.nn.Module.__init__(network)
    visibility = {
        "front_radar_ars620": ["camera_front_wide_120fov"],
        "radar_corner_front_left": ["camera_rear_tele_30fov"],
    }
    network._active_packed_seq = cast(PackedSequencePort, packed)
    cameras = visibility if restrict_cameras else None
    network.radar_camera_visibility = build_radar_camera_visibility(cameras)
    setattr(
        network,
        "config",
        SimpleNamespace(
            multiview_attention_config=MultiviewAttentionConfig(
                mask=MultiviewAttentionMaskConfig(radar_attends_captions=False, radar_visible_cameras=cameras)
            )
        ),
    )
    network.teacher_forcing_replay_policy = _policy()
    network.teacher_forcing_frames_per_chunk = chunk
    setattr(network, "multiview_backend", "flex_triton")
    setattr(network, "flex_backend", SimpleNamespace(name="flex_triton", block_size=(128, 128)))
    network.parallel_dims = None
    network._replace_teacher_forcing_mask(torch.nn.Identity(), (pack,), {"attention_mask": info})
    plan = getattr(info, "replay_plan")
    edges = plan.block_mask.mask_mod(
        torch.tensor(0),
        torch.tensor(0),
        torch.arange(49)[:, None],
        torch.arange(384 if pass_kind == "noisy" else 256)[None, :],
    )
    # The same run table drives cuDNN interval lowering and Flex block classification.
    runs = plan.runs
    expanded = runs.visibility.repeat_interleave(torch.as_tensor(runs.q_starts).diff(), dim=0).repeat_interleave(
        torch.as_tensor(runs.kv_starts).diff(), dim=1
    )
    torch.testing.assert_close(expanded[:49], edges, rtol=0, atol=0)
    return edges, info, poses


@pytest.mark.parametrize("pass_kind", ["clean", "noisy"])
@pytest.mark.parametrize("chunk", [1, 3])
@pytest.mark.parametrize("restrict_cameras", [True, False], ids=["physical", "unrestricted"])
def test_front_radar_control_reads_only_visible_earlier_camera_history(
    pass_kind: str, chunk: int, restrict_cameras: bool
) -> None:
    edges, _, _ = _replay_edges(pass_kind, chunk, restrict_cameras=restrict_cameras)
    # C1 at 350 ms reads front wide at 267 ms. C3 at 401 ms reads the previous 400 ms chunk.
    query = 38 if chunk == 1 else 39
    history = edges[query, 128:177] if pass_kind == "clean" else edges[query, 256:]
    front, rear = (6, 2) if pass_kind == "clean" else (4, 1)
    assert history[front]
    assert history[rear] == (not restrict_cameras)
    assert history[front + 1] == (chunk == 3)  # 400 ms is still in the current chunk for C1.
    # A 150 ms scan cannot see 267 ms (same chunk) or 400 ms (future for C1).
    earlier = edges[34, 128:177] if pass_kind == "clean" else edges[34, 256:]
    assert not earlier[front] and not earlier[front + 1]


@pytest.mark.parametrize("pass_kind", ["clean", "noisy"])
def test_surround_replay_visibility_and_history(pass_kind: str) -> None:
    edges, info, poses = _replay_edges(pass_kind)
    live = edges[:, 128:177]
    assert not edges[13:, :4].any()
    assert edges[7, 2:4].all() and not edges[7, :2].any()
    # The last frame of each sensor shares the 400 ms boundary.
    assert live[7, 48] and live[48, 7] and live[3, 30] and live[30, 3]
    assert not live[3, 48] and not live[48, 3] and not live[7, 30] and not live[30, 7]
    assert live[48, 12] and live[12, 48] and live[48, 39] and not live[48, 21]
    assert not live[41, 48] and not live[41, 39]
    if pass_kind == "clean":
        assert live[48, 41] and live[48, 5] and not live[48, 1]
        return
    # Each selected target must carry its physical IDs and pose into K/V, never the HD map.
    selected = [1, 2, 3, 5, 6, 7, 9, 10, 11, 12, *range(23, 31), *range(41, 49)]
    assert info.clean_key_cape_payload is not None
    torch.testing.assert_close(info.clean_key_cape_payload[:26], poses[selected])
    history = edges[:, 256:]
    assert history[48, 3] and not history[48, 0] and history[7, 18] and not history[3, 18]
    assert not history[:, 26:].any()
    steps = torch.tensor([0, 1, 2, 3] * 2 + [0, 1, 2, 3, 3] + [0, 1, 1, 2, 2, 2, 3, 3, 3] * 4)
    # Includes all controls and all sensor targets. No edge reaches same-chunk or future GT.
    assert not (history[:, :26] & (steps[selected][None, :] >= steps[:, None])).any()
    assert not (live & (steps[None, :] > steps[:, None])).any()


@pytest.mark.parametrize("chunk", [1, 3])
def test_future_gt_cannot_reach_current_predictions_through_replay(chunk: int) -> None:
    """Propagate independent perturbations of every clean target through both passes and all controls."""
    clean, _, _ = _replay_edges("clean", chunk)
    noisy, _, _ = _replay_edges("noisy", chunk)
    selected = torch.tensor([1, 2, 3, 5, 6, 7, 9, 10, 11, 12, *range(23, 31), *range(41, 49)])
    steps = torch.tensor([0, 1, 2, 3] * 2 + [0, 1, 2, 3, 3] + [0, 1, 1, 2, 2, 2, 3, 3, 3] * 4)
    steps = (steps + chunk - 1) // chunk
    if chunk == 3:
        steps[[39, 48]] = 2
    # An entry is positive iff at least one path carries that target's perturbation.
    # The noisy branch sees the selected clean layer input, never the clean layer output.
    gt = torch.eye(49)[:, selected]
    predictions = torch.zeros_like(gt)
    for _ in range(4):
        predictions = predictions + noisy[:, 128:177].float() @ predictions + noisy[:, 256:282].float() @ gt[selected]
        gt = gt + clean[:, 128:177].float() @ gt
    assert not predictions[steps[:, None] <= steps[selected][None, :]].any()
    assert predictions[48, 18] > 0  # Earlier front radar history remains visible.


@pytest.mark.parametrize("chunk", [1, 3])
@pytest.mark.parametrize(("past", "later", "cached"), [(40, 43, 14), (8, 10, 0)], ids=["radar", "lidar"])
def test_given_camera_relays_only_clean_sensor_history(chunk: int, past: int, later: int, cached: int) -> None:
    """A given camera at 133 ms must not relay a noisy scan at 0 ms to a later scan."""
    clean, _, _ = _replay_edges("clean", chunk, given_cameras=True)
    noisy, _, _ = _replay_edges("noisy", chunk, given_cameras=True)
    camera = 5  # Front wide, second RGB latent
    live = noisy[:, 128:177]
    assert live[later, camera] and clean[camera, 128 + past]
    # Perturb the earlier live scan while holding all cached K/V fixed. Two
    # uniform-attention layers include the path via the fully observed camera.
    delta = torch.zeros(49)
    delta[past] = 1
    for _ in range(2):
        delta = delta + live.float() @ delta
    assert delta[camera] == delta[later] == 0
    assert noisy[camera, 256 + cached] and not live[camera, past]


@pytest.mark.parametrize("pass_kind", ["clean", "noisy"])
def test_first_corner_scan_respects_past_only_camera_window(pass_kind: str) -> None:
    edges, _, _ = _replay_edges(pass_kind, given_cameras=True)
    live = edges[:, 128:177]
    # The first rear-visible scan (-10 ms) belongs to chunk zero but the
    # camera at 0 ms is still in its future. The next scan (+40 ms) sees it.
    assert not live[22, :8].any()
    assert live[23, 0] and not live[23, 4]
    assert live[40, 4] and not live[40, 0]

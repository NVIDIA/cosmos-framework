# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Pose CaPE through the network: a packer-built CAM UVA-shaped pack carrying per-sample camera poses gets the per-token
rotary payload at every token's und / gen position (identity on padding and on a sample without poses); a pack without
pose sets gets none."""

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.contracts.representation import SampleCameraPoses
from cosmos_framework.data.generator.conditioning.camera_pose_sets import (
    sample_camera_poses_from_batch,
)
from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan, pack_input_sequence
from cosmos_framework.model.attention.rotary_cape import (
    rotary_cape_payload,
    translation_rope_inv_freq,
)
from cosmos_framework.model.mot.attention.mot_attention import SplitInfo
from cosmos_framework.model.mot.network import Cosmos3VFMNetwork
from cosmos_framework.runtime.manifests.mot import sequence_pack_from_packed_sequence

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

STEPS = 4


def _pose(x: float) -> torch.Tensor:
    pose = torch.eye(4)  # [4,4]
    pose[:3, 3] = torch.tensor([x, -x, 0.5 * x])
    return pose


def _pack(pose_sets: list[SampleCameraPoses | None] | None, *, second_has_action: bool = True):
    data = GenerationDataClean(
        batch_size=2,
        is_image_batch=False,
        x0_tokens_vision=[torch.randn(1, 2, 2 * 2, 4, 4), torch.randn(1, 2, 2 * 2, 4, 4)],  # list[[1,C,V*T,H,W]]
        fps_vision=torch.tensor([15.0, 15.0]),  # [B]
        num_views_per_vision_item=[2, 2],
        x0_tokens_action=[torch.randn(2 * STEPS, 9), torch.randn(STEPS, 9)],  # list[[S*T,9]]
        fps_action=torch.tensor([15.0, 15.0]),  # [B_action]
        num_views_per_action_item=[2, 1],
        camera_pose_sets=pose_sets,
    )
    plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            condition_frame_indexes_vision=[0],
            has_action=True,
            condition_frame_indexes_action=[0],
            action_start_frame_offset=0,
        )
        for _ in range(2)
    ]
    if not second_has_action:
        plans[1] = SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0])
        data.x0_tokens_action = [data.x0_tokens_action[0]]
        data.fps_action = torch.tensor([15.0])
        data.num_views_per_action_item = [2]
        data.action_sample_ids = [0]
    packed = pack_input_sequence(
        plans,
        [[10, 11], [12]],
        data,
        torch.zeros(2),
        special_tokens={"eos_token_id": 1, "start_of_generation": 2, "end_of_generation": 3},
        latent_patch_size=2,
        action_dim=9,
        sound_base_temporal_compression_factor=1,
        lidar_temporal_compression_factor=1,
        radar_temporal_compression_factor=1,
    )
    layout = sequence_pack_from_packed_sequence(
        torch.empty(packed.sequence_length, 0),  # [N,0]
        packed.attn_modes,
        packed.split_lens,
        packed.sample_lens,
        packed.text_indexes,
        torch.cat([packed.vision.sequence_indexes, packed.action.sequence_indexes]),  # [GEN]
        text_caption_lens=packed.text_caption_lens,
    )
    meta = SplitInfo(packed.split_lens, packed.attn_modes, packed.sample_lens, packed.sequence_length)
    return packed, layout, meta


def _payload(pose: torch.Tensor) -> torch.Tensor:
    return rotary_cape_payload(pose[None], translation_rope_inv_freq(8, 10.0, 1000.0, torch.device("cpu")))[0]  # [57]


def test_every_token_gets_its_cameras_payload_at_its_stream_position() -> None:
    sets = [
        SampleCameraPoses(_pose(0.1), torch.stack([_pose(1.0), _pose(2.0)]), torch.stack([_pose(2.0), _pose(2.0)])),
        None,  # plain mRoPE for the second sample
    ]
    from cosmos_framework.trainer.pipelines.mot.sampling_batches import doubled_context

    data = GenerationDataClean(
        batch_size=2,
        is_image_batch=False,
        x0_tokens_vision=[torch.zeros(1)] * 2,
        fps_vision=torch.tensor([15.0, 15.0]),
        camera_pose_sets=sets,
    )
    _, doubled = doubled_context([], data)
    assert doubled.camera_pose_sets is not None
    assert doubled.camera_pose_sets == sets + sets
    for offset in (0, 2):
        _assert_attention_payload(doubled.camera_pose_sets[offset : offset + 2])


def _assert_attention_payload(sets: list[SampleCameraPoses | None]) -> None:
    packed, layout, meta = _pack(sets)
    assert packed.camera_pose_sets is sets
    network = SimpleNamespace(head_dim=128)
    Cosmos3VFMNetwork._prepare_pose_cape(network, packed, layout, meta)  # type: ignore[arg-type]
    und, gen = meta.rotary_cape_payload  # [UND,57], [GEN,57]
    identity = _payload(torch.eye(4))

    position = {int(index): row for row, index in enumerate(layout["_full_indices"].tolist())}  # packed -> gen row
    vision = packed.vision.sequence_indexes.tolist()
    action = packed.action.sequence_indexes.tolist()
    per_view = len(vision) // 4  # two samples x two views
    assert torch.equal(gen[position[vision[0]]], _payload(_pose(1.0)))  # sample 0, view 0
    assert torch.equal(gen[position[vision[per_view]]], _payload(_pose(2.0)))  # sample 0, view 1
    assert torch.equal(gen[position[action[0]]], _payload(_pose(2.0)))  # sample 0, stream 0
    assert torch.equal(gen[position[vision[2 * per_view]]], identity)  # sample 1: no poses
    assert torch.equal(
        gen[len(layout["_full_indices"]) :], identity.expand(gen.shape[0] - len(layout["_full_indices"]), -1)
    )
    causal = {int(index): row for row, index in enumerate(layout["_causal_indices"].tolist())}
    assert torch.equal(und[causal[int(packed.text_indexes[0])]], _payload(_pose(0.1)))  # sample 0's caption pose


def test_a_pack_without_pose_sets_gets_no_payload_and_head_dim_is_checked() -> None:
    packed, layout, meta = _pack(None)
    Cosmos3VFMNetwork._prepare_pose_cape(SimpleNamespace(head_dim=128), packed, layout, meta)  # type: ignore[arg-type]
    assert meta.rotary_cape_payload is None
    sets = [SampleCameraPoses(torch.eye(4), torch.eye(4).repeat(2, 1, 1), torch.eye(4).repeat(2, 1, 1)), None]
    packed, layout, meta = _pack(sets)
    with pytest.raises(ValueError, match="head_dim=128"):
        Cosmos3VFMNetwork._prepare_pose_cape(SimpleNamespace(head_dim=64), packed, layout, meta)  # type: ignore[arg-type]


@pytest.mark.parametrize("mount", [None, [1, 1]])
def test_joint_fdm_and_pure_draws_reach_attention_with_their_selected_geometry(mount: list[int] | None) -> None:
    from cosmos_framework.datasets.generator.augmentors.joint_camera_conditioning_test import (
        _draw,
        _production_batch,
    )

    batch = _production_batch([_draw(1), _draw(0)])
    if mount is not None:
        batch["action_stream_view_index"] = [mount, None]
    sets = sample_camera_poses_from_batch(batch, 2)
    assert sets[0] is not None and sets[1] is None
    cameras = torch.as_tensor(batch["camera_geometry"][0]["sample_cape_poses"])
    assert not torch.equal(cameras[0], cameras[1])
    packed, layout, meta = _pack(sets, second_has_action=False)
    Cosmos3VFMNetwork._prepare_pose_cape(SimpleNamespace(head_dim=128), packed, layout, meta)  # type: ignore[arg-type]
    _, gen = meta.rotary_cape_payload
    position = {index: row for row, index in enumerate(layout["_full_indices"].tolist())}
    vision = packed.vision.sequence_indexes.tolist()
    action = packed.action.sequence_indexes.tolist()
    assert packed.modality_sample_ids["action"] == [0]
    for index, expected in zip(
        vision,
        [cameras[0]] * (len(vision) // 4) + [cameras[1]] * (len(vision) // 4) + [torch.eye(4)] * (len(vision) // 2),
        strict=True,
    ):
        torch.testing.assert_close(gen[position[index]], _payload(expected))
    for block, camera in enumerate(mount or [0, 1]):
        for index in action[block * STEPS : (block + 1) * STEPS]:
            torch.testing.assert_close(gen[position[index]], _payload(cameras[camera]))

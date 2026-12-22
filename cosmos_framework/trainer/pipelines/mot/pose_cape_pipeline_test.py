# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""``MoTPipeline.get_data_and_condition`` under ``camera_pose.method="rotary_cape"``: the batch's per-sample camera poses
become ``GenerationDataClean.camera_pose_sets`` with their CaPE observations; off, nothing is built; the AV rig geometry
and pose CaPE are exclusive (a host binding the pipeline's own methods, as ``radar_stream_metadata_test.py`` does)."""

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.data.generator.conditioning.camera_pose_sets import CameraPoseConfig
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _host(camera_pose: CameraPoseConfig, geometry: str | None = None) -> SimpleNamespace:
    model = SimpleNamespace(
        config=SimpleNamespace(
            lidar_state_ch=None,
            radar_state_ch=None,
            diffusion_expert_config=SimpleNamespace(num_view_embeddings=0),
            multiview_attention=SimpleNamespace(geometry_position_encoding=geometry),
            camera_pose=camera_pose,
        ),
        radar_visible_camera_ids=None,
        input_video_key="video",
        input_image_key="images",
        is_image_batch=lambda _data_batch: False,
        encode=lambda state: state.clone(),  # [B,C,T,H,W]
        tensor_kwargs_fp32={"device": "cpu", "dtype": torch.float32},
        tensor_kwargs={"device": "cpu", "dtype": torch.float32},
        tokenizer_sound_gen=None,
        _remove_padding_from_latent=lambda tensors, _frame_size: tensors,
        _get_temporal_positions_vision=lambda **_kwargs: None,
        _normalize_action_databatch=lambda _data_batch: (None, None, None),
        _normalize_sound_databatch_inplace=lambda _data_batch: None,
        _collect_lidar_stream=lambda _data_batch, _batch_size: (None, None),
        _encode_radar_stream=lambda _data_batch, _batch_size: (None, None, None),
    )
    for name in (
        "_vision_prefix_encode_applicable",
        "_encode_sensor_x0_tokens",
        "_has_vision_stream",
        "_normalize_uint8_vision_item",
        "_encode_vision_item",
        "_encode_vision_x0_tokens",
    ):
        setattr(model, name, getattr(MoTPipeline, name).__get__(model))
    model._validate_and_get_num_views = MoTPipeline._validate_and_get_num_views
    model._unwrap_vision_item = MoTPipeline._unwrap_vision_item
    return model


def _batch(**poses: object) -> dict:
    views = torch.eye(4).repeat(2, 1, 1)  # [2,4,4]
    views[1, 0, 3] = 0.5
    batch = {
        "video": [[torch.zeros(1, 10, 1, 1, dtype=torch.uint8)]],  # [C,V*T,H,W]
        "enable_per_camera_vae_encoding": [torch.tensor([True])],  # [B]
        "sample_n_views": [torch.tensor([2])],  # [B]
        "num_video_frames_per_view": [torch.tensor([5])],  # [B]
        "caption_pose_se3": [torch.eye(4)],
        "camera_start_pose_se3": [views],
        "dataset_name": ["robotiq/droid/AUTOLab_success"],
    }
    batch.update(poses)
    return batch


def test_the_batch_poses_become_the_samples_pose_sets_with_their_observations() -> None:
    data = MoTPipeline.get_data_and_condition(
        _host(CameraPoseConfig(method="rotary_cape")), _batch(), retain_raw_state_vision=False
    )
    (pose_set,) = data.camera_pose_sets
    assert torch.equal(pose_set.views[1, 0, 3], torch.tensor(0.5))
    assert pose_set.streams.shape == (0, 4, 4)  # no action in this sample
    assert [row["available"] for row in data.cape_pose_observations] == [True]


def test_off_builds_nothing_and_unavailable_poses_fall_back_with_an_observation() -> None:
    data = MoTPipeline.get_data_and_condition(_host(CameraPoseConfig()), _batch(), retain_raw_state_vision=False)
    assert data.camera_pose_sets is None and data.cape_pose_observations is None
    with pytest.warns(RuntimeWarning, match="pose information is missing"):
        data = MoTPipeline.get_data_and_condition(
            _host(CameraPoseConfig(method="rotary_cape")),
            _batch(camera_pose_available=[False]),
            retain_raw_state_vision=False,
        )
    assert data.camera_pose_sets is None
    assert [row["available"] for row in data.cape_pose_observations] == [False]


def test_av_rig_geometry_and_pose_cape_are_exclusive() -> None:
    with pytest.raises(ValueError, match="exclusive"):
        MoTPipeline.get_data_and_condition(
            _host(CameraPoseConfig(method="rotary_cape"), geometry="rotary_cape"),
            _batch(),
            retain_raw_state_vision=False,
        )


def test_missing_availability_preserves_another_samples_pose_rejection() -> None:
    from cosmos_framework.data.generator.conditioning.camera_pose_sets import (
        sample_camera_poses_from_batch,
    )
    from cosmos_framework.datasets.generator.joint_dataloader import custom_collate_fn

    record = {"camera_keys": ["a", "b"], "sample_cape_poses": torch.eye(4).repeat(2, 1, 1)}
    batch = custom_collate_fn(
        [{"camera_geometry": record}, {"camera_geometry": record, "camera_pose_available": False}]
    )
    assert batch["camera_pose_available"] == [None, False]
    first, second = sample_camera_poses_from_batch(batch, 2)
    assert first is not None and second is None

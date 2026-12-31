# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import random
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from cosmos_framework.data.generator.conditioning.rotary_cape import prepare_rotary_cape_poses
from cosmos_framework.data.sequence_packing.common.sequence import SequencePlan
from cosmos_framework.datasets.generator.augmentors.joint_camera_conditioning import (
    with_joint_camera_conditioning,
)
from cosmos_framework.datasets.generator.augmentors.sample_camera_geometry import (
    SampleCameraGeometry,
)
from cosmos_framework.datasets.generator.joint_dataloader import (
    _split_collated_samples,
    collate_mixed_samples,
)
from cosmos_framework.datasets.generator.multiview.multiview_dataset import (
    CameraPoseActionToTrainingFormat,
    multiview_collate_fn,
)
from cosmos_framework.testing.camera_pose import (
    camera_pose_parquet_bytes as _camera_pose_parquet_bytes,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _draw(
    probability: float,
    *,
    i2v_cape_probability: float = 0.0,
    views: int = 2,
    motion: bool = True,
    geometry: bool = True,
    dropout: bool = False,
    trajectory: torch.Tensor | None = None,
    format_pose_captions: bool = True,
    plan: SequencePlan | None = None,
) -> dict[str, Any]:
    keys = ["left", "right"][:views]
    mapping = {key: f"trajectory_{key}" for key in keys}
    streams = {key: key for key in keys}
    chain = {
        "sample_camera_geometry": SampleCameraGeometry(
            mapping, streams, add_camera_pose_info_to_caption=format_pose_captions
        ),
        "camera_pose_action_to_training_format": CameraPoseActionToTrainingFormat(
            camera_pose_key_mapping=mapping,
            camera_stream_id_mapping=streams,
            max_action_dim=9,
            require_camera_pose=True,
        ),
        "text_tokenization": lambda sample: sample,
    }
    dataset = SimpleNamespace(_augmentations=chain)
    assert with_joint_camera_conditioning(dataset, probability, i2v_cape_probability=i2v_cape_probability) is dataset
    sample = {
        "__key__": "scene",
        "__url__": "test",
        "camera_keys_selection": keys,
        "frame_indices": torch.arange(4),
        "video": torch.zeros(3, 4 * views, 4, 4),
        "sample_n_views": torch.tensor(views),
        "num_video_frames_per_view": torch.tensor(4),
        "ai_caption": ["A scene."] * views,
        "camera_geometry": {"camera_keys": keys, "rig_geometry": {"camera_to_rig": {}}},
    }
    if plan is not None:
        sample["sequence_plan"] = plan
    for i, key in enumerate(keys):
        transform = np.eye(4, dtype=np.float32)
        transform[0, 3] = i
        if geometry:
            sample["camera_geometry"]["rig_geometry"]["camera_to_rig"][key] = transform
        if motion:
            sample[mapping[key]] = _camera_pose_parquet_bytes(key, num_frames=4)
    if dropout:
        sample["camera_pose_metadata"] = {"dropout": True}
    if trajectory is not None:
        sample["camera_geometry"] = {
            "camera_keys": keys,
            "camera_to_world": trajectory,
            "pose_valid": torch.ones(trajectory.shape[:2], dtype=torch.bool),
        }
    for transform in chain.values():
        sample = transform(sample)
    return sample


def _production_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    # The worker collates one RGB sample; its parent then builds a ragged mixed batch.
    unpacked = [row for sample in samples for row in _split_collated_samples(multiview_collate_fn([sample]))]
    return collate_mixed_samples(unpacked)


@pytest.mark.parametrize(
    ("probability", "motion", "geometry", "mode", "frames", "views"),
    [
        (0, True, True, "multiview_i2v_sampled", [0, 1], []),
        (1, False, True, "multiview_i2v_fallback", [], []),
        (1, True, False, "multiview_i2v_fallback", [], [1]),
        (1, False, False, "multiview_i2v_fallback", [0], []),
    ],
)
def test_pure_i2v_has_no_pose_or_action_input(
    probability: float, motion: bool, geometry: bool, mode: str, frames: list[int], views: list[int]
) -> None:
    original = SequencePlan(
        has_text=True,
        has_vision=True,
        condition_frame_indexes_vision=frames,
        condition_view_indexes_vision=views,
        text_view_ids=[0, 1],
    )
    sample = _draw(probability, motion=motion, geometry=geometry, plan=original)
    assert sample["_exposure_selection"] == [mode]
    plan = _production_batch([sample])["sequence_plan"][0]
    assert plan.condition_frame_indexes_vision == [0] and plan.condition_view_indexes_vision == []
    assert plan.text_view_ids == [0, 1]
    assert original.condition_frame_indexes_vision == frames and original.condition_view_indexes_vision == views
    assert not sample["sequence_plan"].has_action and "action" not in sample and "action_raw" not in sample
    assert sample["camera_geometry"] is None and not sample["camera_pose_available"]
    assert all(
        cap.startswith("Camera pose information: unavailable.\n") and cap.count("Camera pose information:") == 1
        for cap in sample["ai_caption"]
    )
    assert _production_batch([sample])["camera_geometry"] == [None]


@pytest.mark.parametrize("motion", [True, False], ids=["sampled", "fallback"])
def test_pure_i2v_without_pose_captions_or_input_plan(motion: bool) -> None:
    sample = _draw(0, motion=motion, format_pose_captions=False)
    assert sample["ai_caption"] == ["A scene.", "A scene."]
    batch = _production_batch([sample])
    plan = batch["sequence_plan"][0]
    assert plan.has_text and plan.has_vision and not plan.has_action
    assert plan.condition_frame_indexes_vision == [0]
    assert sample["enable_per_camera_vae_encoding"] is True


def test_mixed_model_input_and_single_view_fdm() -> None:
    fdm, pure, single = _draw(1), _draw(0), _draw(0, views=1, i2v_cape_probability=1)
    assert [x["_exposure_selection"][0] for x in (fdm, single)] == ["multiview_fdm", "single_view_fdm"]
    for x, rows in [(fdm, 6), (single, 3)]:
        assert x["action"].shape == (rows, 9)
        assert x["sequence_plan"].condition_frame_indexes_action == list(range(rows))
        assert all(cap.startswith("Camera pose information: available.\n") for cap in x["ai_caption"])
    batch = _production_batch([fdm, pure, single])
    availability = []
    poses = prepare_rotary_cape_poses(
        batch["camera_geometry"],
        vision_counts=[1, 1, 1],
        num_views=[2, 2, 1],
        lidar_counts=[0, 0, 0],
        availability=availability,
    )
    assert availability == [True, False, True]
    assert poses[0].shape == (2, 4, 4) and not torch.equal(poses[0][0], poses[0][1])
    torch.testing.assert_close(poses[1], torch.eye(4).repeat(2, 1, 1))
    torch.testing.assert_close(poses[2], torch.eye(4)[None])


def test_same_rgb_clip_can_train_both_modes_with_reproducible_per_draw_rng() -> None:
    from cosmos_framework.datasets.generator.lance.sample_rng import isolated_sample_rng

    def draws(cape: float = 0.0) -> list[str]:
        states = []
        for seed in range(18):
            with isolated_sample_rng(seed):
                states.append(_draw(0.5, i2v_cape_probability=cape)["_exposure_selection"][0])
        return states

    first = draws()
    assert set(first) == {"multiview_i2v_sampled", "multiview_fdm"}
    assert draws() == first
    mixed = draws(0.5)
    assert set(mixed) == {"multiview_i2v_sampled", "multiview_i2v_cape_sampled", "multiview_fdm"}
    assert [mode == "multiview_fdm" for mode in mixed] == [mode == "multiview_fdm" for mode in first]


@pytest.mark.parametrize("cape", [0.0, 1.0])
def test_deterministic_i2v_fallback_preserves_caption_dropout_rng(cape: float) -> None:
    from cosmos_framework.datasets.generator.lance.sample_rng import isolated_sample_rng

    with isolated_sample_rng(15):
        before = random.getstate()
        _draw(0.5, motion=False, i2v_cape_probability=cape)
        assert random.getstate() == before


@pytest.mark.parametrize("motion", [True, False], ids=["sampled", "missing_future"])
def test_cape_i2v_keeps_only_first_frame_poses(motion: bool) -> None:
    trajectory = torch.eye(4).repeat(2, 4, 1, 1)  # [V,T,4,4]
    trajectory[:, 0, 0, 3] = torch.tensor([-1.0, 1.0])
    trajectory[:, 1:, 0, 3] = 10.0
    plan = SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0, 1], text_view_ids=[0, 1])
    sample = _draw(0 if motion else 1, i2v_cape_probability=1, motion=motion, trajectory=trajectory, plan=plan)
    assert sample["_exposure_selection"] == ["multiview_i2v_cape_sampled" if motion else "multiview_i2v_cape_fallback"]
    assert "camera_to_world" not in sample["camera_geometry"]
    assert all(cap.startswith("Camera pose information: available.\n") for cap in sample["ai_caption"])
    assert "action" not in sample and "action_raw" not in sample and sample["action_stream_camera_pose_se3"] is None
    batch = _production_batch([_draw(1, i2v_cape_probability=1), sample, _draw(0)])
    plans = batch["sequence_plan"]
    assert [p.has_action for p in plans] == [True, False, False]
    assert plans[1].condition_frame_indexes_vision == [0] and plans[1].text_view_ids == [0, 1]
    availability: list[bool] = []
    poses = prepare_rotary_cape_poses(
        batch["camera_geometry"],
        vision_counts=[1] * 3,
        num_views=[2] * 3,
        lidar_counts=[0] * 3,
        availability=availability,
    )
    assert availability == [True, True, False]
    torch.testing.assert_close(poses[1], trajectory[:, 0])


@pytest.mark.parametrize("dropout", [False, True], ids=["missing", "dropped"])
def test_cape_i2v_respects_unavailable_geometry(dropout: bool) -> None:
    sample = _draw(1, i2v_cape_probability=1, geometry=dropout, dropout=dropout)
    assert sample["_exposure_selection"] == ["multiview_i2v_fallback"]
    assert sample["camera_geometry"] is None and not sample["sequence_plan"].has_action
    assert all(cap.startswith("Camera pose information: unavailable.\n") for cap in sample["ai_caption"])


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_invalid_i2v_cape_probability(probability: float) -> None:
    with pytest.raises(ValueError, match="i2v_cape_probability"):
        _draw(0.5, i2v_cape_probability=probability)

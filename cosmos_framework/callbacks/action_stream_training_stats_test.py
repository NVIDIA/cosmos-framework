# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from typing import Any

import numpy as np
import pytest
import torch

from cosmos_framework.callbacks.action_stream_training_stats import (
    ACTION_START_FRAME_OFFSET,
    ACTION_STREAM_EMBODIMENT,
    ACTION_STREAM_VIEW_KEY,
    ActionStreamTrainingStatsCallback,
    _multiview_embodiment_batch,
    is_action_stream_batch,
)
from cosmos_framework.callbacks.training_stats import TrainingStatsCallback
from cosmos_framework.data.sequence_packing.common.sequence import SequencePlan
from cosmos_framework.datasets.generator.action.utils.domain_utils import get_domain_id
from cosmos_framework.datasets.generator.joint_dataloader import (
    _split_collated_samples,
    collate_mixed_samples,
)
from cosmos_framework.datasets.generator.multiview.camera_pose_actions import (
    CAMERA_ACTION_SLOTS_KEY,
    CameraActionSlotBinding,
    CameraActionSlots,
)
from cosmos_framework.datasets.generator.multiview.multiview_dataset import (
    CameraPoseActionToTrainingFormat,
    multiview_collate_fn,
)
from cosmos_framework.testing.camera_pose import (
    camera_pose_parquet_bytes as _camera_pose_parquet_bytes,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

CAMERA_POSE_DOMAIN_ID = get_domain_id("camera_pose")
_SOURCE_FRAMES = 20
_FIRST_FRAME = 3
_FRAMES = 9
_ACTION_DIM = 9


def _plan(*, has_action: bool = True, action_start_frame_offset: int = 1) -> SequencePlan:
    return SequencePlan(
        has_text=True,
        has_vision=True,
        has_action=has_action,
        action_start_frame_offset=action_start_frame_offset,
    )


def _multiview_sample(key: str, cameras: list[str], posed: list[str]) -> dict[str, Any]:
    sample: dict[str, Any] = {
        "__key__": key,
        "__url__": "synthetic",
        "video": torch.zeros((3, len(cameras) * _FRAMES, 8, 8), dtype=torch.uint8),
        "frame_indices": torch.arange(_FIRST_FRAME, _FIRST_FRAME + _FRAMES, dtype=torch.int64),
        "sample_n_views": torch.tensor(len(cameras), dtype=torch.int64),
        "num_video_frames_per_view": torch.tensor(_FRAMES, dtype=torch.int64),
        "camera_keys_selection": list(cameras),
        "ai_caption": "synthetic multiview sample",
        "sequence_plan": SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0]),
    }
    for camera in posed:
        sample[f"pose_{camera}"] = _camera_pose_parquet_bytes(camera, num_frames=_SOURCE_FRAMES)
    return sample


def _multiview_augmentor(cameras: list[str], *, layout: str) -> CameraPoseActionToTrainingFormat:
    return CameraPoseActionToTrainingFormat(
        camera_pose_key_mapping={camera: f"pose_{camera}" for camera in cameras},
        camera_stream_id_mapping={camera: camera for camera in cameras},
        max_action_dim=_ACTION_DIM,
        camera_action_layout=layout,  # type: ignore[arg-type]
        require_camera_pose=layout != "per_view_ego",
        emit_camera_start_poses=True,
    )


def _multiview_child_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    unpacked = [row for sample in samples for row in _split_collated_samples(multiview_collate_fn([sample]))]
    return collate_mixed_samples(unpacked)


def test_an_action_stream_batch_is_one_embodiment_per_sample() -> None:
    callback = ActionStreamTrainingStatsCallback()
    batch = {
        ACTION_STREAM_VIEW_KEY: [torch.tensor([0, 0]), torch.tensor([1, 1, 2])],
        "domain_id": [torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 1])],  # per-row stream types, not embodiments
        "sequence_plan": [_plan(action_start_frame_offset=ACTION_START_FRAME_OFFSET) for _ in range(2)],
    }
    assert is_action_stream_batch(batch)
    callback._accumulate_embodiment_counts(batch)
    assert callback._embodiment_total_count == 2
    assert callback._embodiment_counts == {ACTION_STREAM_EMBODIMENT: 2}
    assert callback._get_batch_embodiment(batch) == ACTION_STREAM_EMBODIMENT
    callback._accumulate_per_embodiment_loss(batch, {"video_loss": torch.tensor(0.5)}, torch.tensor(2.0))
    assert set(callback._per_embodiment_loss) == {ACTION_STREAM_EMBODIMENT}
    assert set(callback._per_embodiment_sub_loss[ACTION_STREAM_EMBODIMENT]) == {"video_loss"}


def test_frame_zero_action_batch_ignores_non_action_companion_plans() -> None:
    batch = {
        ACTION_STREAM_VIEW_KEY: [torch.tensor([0, 1]), None],
        "domain_id": [torch.tensor([0, 0, 1, 1]), None],
        "sequence_plan": [
            _plan(has_action=True, action_start_frame_offset=0),
            _plan(has_action=False, action_start_frame_offset=1),
        ],
    }
    assert is_action_stream_batch(batch)
    callback = ActionStreamTrainingStatsCallback()
    callback._accumulate_embodiment_counts(batch)
    assert callback._embodiment_total_count == 2
    assert callback._embodiment_counts == {ACTION_STREAM_EMBODIMENT: 2}
    assert callback._get_batch_embodiment(batch) == ACTION_STREAM_EMBODIMENT


def test_any_other_batch_is_the_base_callbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(TrainingStatsCallback, "_accumulate_embodiment_counts", lambda self, batch: seen.append(batch))
    monkeypatch.setattr(TrainingStatsCallback, "_get_batch_embodiment", lambda self, batch: "droid")
    callback = ActionStreamTrainingStatsCallback()
    batch = {"domain_id": torch.tensor([3])}
    assert not is_action_stream_batch(batch)
    assert _multiview_embodiment_batch(batch) is batch
    callback._accumulate_embodiment_counts(batch)
    assert seen == [batch]
    assert seen[0] is batch
    assert callback._get_batch_embodiment(batch) == "droid"


@pytest.mark.parametrize("layout", ["compact_wrist_slots", "compact_wrist_gripper_streams"])
def test_gripper_streams_preserve_multiview_training_stats(layout: str) -> None:
    """Port of legacy multiview_camera_pose_test::test_gripper_streams_preserve_multiview_training_stats
    using the real CameraPoseActionToTrainingFormat + multiview_collate_fn + collate_mixed_samples producer."""
    fd_cameras = ["camera_head", "camera_wrist_right"]
    fd_raw = _multiview_sample("fd", fd_cameras, fd_cameras)
    fd_raw[CAMERA_ACTION_SLOTS_KEY] = CameraActionSlots(
        by_camera={
            "camera_head": CameraActionSlotBinding("ego"),
            "camera_wrist_right": CameraActionSlotBinding(
                "right_wrist", openness=np.linspace(0.0, 1.0, _SOURCE_FRAMES, dtype=np.float32)
            ),
        },
        fully_open_gripper_width_m=0.08,
    )
    fd = _multiview_augmentor(fd_cameras, layout=layout)(fd_raw)
    assert fd is not None

    generic_cameras = ["view_00", "view_01", "view_02"]
    generic = _multiview_augmentor(generic_cameras, layout="per_view_ego")(
        _multiview_sample("generic", generic_cameras, generic_cameras)
    )
    unposed_cameras = ["view_00", "view_01"]
    unposed = _multiview_augmentor(unposed_cameras, layout="per_view_ego")(
        _multiview_sample("unposed", unposed_cameras, unposed_cameras[:1])
    )
    assert generic is not None and unposed is not None

    batch = _multiview_child_batch([fd, generic, unposed])
    routing_ids = batch["domain_id"]
    if layout == "compact_wrist_gripper_streams":
        assert ACTION_STREAM_VIEW_KEY in batch
        assert routing_ids[0].shape == (1, 3 * (_FRAMES - 1))
    else:
        assert ACTION_STREAM_VIEW_KEY not in batch
        assert routing_ids[0].shape == (1,)
    assert routing_ids[1].shape == (1,)
    assert routing_ids[2] is None

    original_ids = [value.clone() if value is not None else None for value in routing_ids]
    assert not is_action_stream_batch(batch)
    callback = ActionStreamTrainingStatsCallback()
    callback._accumulate_embodiment_counts(batch)
    assert callback._embodiment_counts == {"camera_pose": 2}
    assert callback._embodiment_total_count == 2
    assert callback._get_batch_embodiment(batch) == "camera_pose"
    callback._accumulate_per_embodiment_loss(batch, {"video_loss": torch.tensor(0.5)}, torch.tensor(2.0))
    assert set(callback._per_embodiment_loss) == {"camera_pose"}
    assert set(callback._per_embodiment_sub_loss["camera_pose"]) == {"video_loss"}

    # The model's per-token routing IDs must remain untouched.
    assert batch["domain_id"] is routing_ids
    for actual, expected in zip(routing_ids, original_ids, strict=True):
        if expected is None:
            assert actual is None
        else:
            torch.testing.assert_close(actual, expected)


def test_multiview_embodiment_batch_projects_first_routing_id_on_shallow_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_counts: list[dict[str, Any]] = []
    seen_embodiment: list[dict[str, Any]] = []
    monkeypatch.setattr(
        TrainingStatsCallback, "_accumulate_embodiment_counts", lambda self, batch: seen_counts.append(batch)
    )
    monkeypatch.setattr(
        TrainingStatsCallback,
        "_get_batch_embodiment",
        lambda self, batch: (seen_embodiment.append(batch), "camera_pose")[1],
    )
    routing_ids: list[torch.Tensor | None] = [
        torch.tensor([[CAMERA_POSE_DOMAIN_ID, 1], [1, 1]], dtype=torch.int64),
        None,
    ]
    batch: dict[str, Any] = {
        ACTION_STREAM_VIEW_KEY: [torch.tensor([0, 1]), None],
        "domain_id": routing_ids,
        "sequence_plan": [
            _plan(has_action=True, action_start_frame_offset=1),
            _plan(has_action=False, action_start_frame_offset=1),
        ],
        "other": "kept",
    }
    callback = ActionStreamTrainingStatsCallback()
    callback._accumulate_embodiment_counts(batch)
    assert callback._get_batch_embodiment(batch) == "camera_pose"

    for seen in (seen_counts[0], seen_embodiment[0]):
        assert seen is not batch
        assert seen["other"] == "kept"
        projected = seen["domain_id"]
        assert len(projected) == 2
        assert projected[0].ndim == 0 and int(projected[0].item()) == CAMERA_POSE_DOMAIN_ID
        assert projected[1] is None
    assert batch["domain_id"] is routing_ids
    assert batch["domain_id"][0].shape == (2, 2)


@pytest.mark.parametrize(
    "plans",
    [
        [_plan(has_action=True, action_start_frame_offset=0), _plan(has_action=True, action_start_frame_offset=1)],
        [_plan(has_action=False, action_start_frame_offset=0), _plan(has_action=False, action_start_frame_offset=0)],
    ],
)
def test_mixed_offsets_or_no_action_plans_are_not_action_stream_batches(plans: list[SequencePlan]) -> None:
    batch: dict[str, Any] = {
        ACTION_STREAM_VIEW_KEY: [torch.tensor([0]), None],
        "domain_id": [None, None],
        "sequence_plan": plans,
    }
    assert not is_action_stream_batch(batch)
    callback = ActionStreamTrainingStatsCallback()
    callback._accumulate_embodiment_counts(batch)
    assert callback._embodiment_total_count == 0
    assert callback._embodiment_counts == {}
    assert callback._get_batch_embodiment(batch) is None

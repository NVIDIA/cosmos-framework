# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# -----------------------------------------------------------------------------

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.callbacks import cape_pose_stats as stats
from cosmos_framework.data.generator.conditioning.pose_availability import (
    CapePoseObservation,
    cape_pose_observations,
)
from cosmos_framework.data.generator.conditioning.rotary_cape import prepare_rotary_cape_poses
from cosmos_framework.datasets.generator.joint_dataloader import custom_collate_fn

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _records() -> list[CapePoseObservation]:
    return cape_pose_observations(
        {
            "source_dataset_name": ["mads"] * 5,
            "__key__": [f"clip{i}" for i in range(5)],
            "camera_pose_metadata": [
                {"domain": "av", "expected": True},
                {"domain": "av", "expected": True, "reason": "missing lidar_to_rig"},
                {"domain": "av", "expected": True, "dropout": True},
                {"domain": "av", "expected": False},
                {"domain": "av"},
            ],
        },
        [True, False, False, False, False],
    )


def test_microbatches_count_active_payload_once_and_distinguish_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    logged: list[dict[str, float]] = []
    warnings: list[str] = []
    monkeypatch.setattr(stats.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(stats.wandb, "run", object())
    monkeypatch.setattr(stats.wandb, "log", lambda values, step: logged.append(values))
    monkeypatch.setattr(stats.log, "warning", warnings.append)
    callback = stats.CapePoseStats(every_n=2)
    model = SimpleNamespace(cape_pose_stats_enabled=True, parallel_dims=SimpleNamespace(cp_enabled=True, cp_rank=0))
    callback.on_train_start(model, iteration=3000)
    wrong_local_batch = {"dataset_name": ["not_the_active_CP_payload"]}
    for _ in range(2):  # Two gradient-accumulation microbatches, same optimizer iteration.
        model.cape_pose_observations = _records()
        callback.on_training_step_batch_end(model, wrong_local_batch, {}, torch.tensor(0.0), iteration=3001)
        callback.on_training_step_batch_end(model, wrong_local_batch, {}, torch.tensor(0.0), iteration=3001)
    callback.on_training_step_end(model, {}, {}, torch.tensor(0.0), iteration=3002)
    prefix = "train_cape_pose/window/domain/av/"
    assert logged[0][prefix + "samples"] == 10
    assert logged[0][prefix + "expected_samples"] == 4
    assert logged[0][prefix + "missing_expected_samples"] == 2
    assert logged[0][prefix + "missing_expected_fraction"] == 0.5
    assert logged[0][prefix + "cape_fraction"] == 0.2
    assert logged[0][prefix + "dropout_samples"] == 2
    assert logged[0][prefix + "unposed_samples"] == 2
    assert logged[0][prefix + "unknown_fallback_samples"] == 2
    assert logged[0]["train_cape_pose/tracking_start_iteration"] == 3000
    assert "clip1: missing lidar_to_rig" in warnings[0]
    assert not any("not_the_active" in key for key in logged[0])
    # Same clips consumed in another step count again; this is exposure, not unique dataset coverage.
    model.cape_pose_observations = _records()
    callback.on_training_step_batch_end(model, {}, {}, torch.tensor(0.0))
    callback.on_train_end(model, iteration=3003)
    assert logged[1][prefix + "samples"] == 5
    assert logged[1]["train_cape_pose/since_start/domain/av/samples"] == 15


def test_cp_replica_is_drained_without_counting_and_still_participates_in_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    callback = stats.CapePoseStats(every_n=1)
    model = SimpleNamespace(
        cape_pose_stats_enabled=True,
        parallel_dims=SimpleNamespace(cp_enabled=True, cp_rank=1),
        cape_pose_observations=_records(),
    )
    callback.on_training_step_batch_end(model, {}, {}, torch.tensor(0.0))
    assert model.cape_pose_observations is None and not callback._window
    gathered_inputs: list[Any] = []
    monkeypatch.setattr(stats.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(stats.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(stats.dist, "get_rank", lambda: 1)

    def gather(destination: list[Any], value: Any) -> None:
        gathered_inputs.append(value)
        destination[:] = [value, value]

    monkeypatch.setattr(stats.dist, "all_gather_object", gather)
    callback.on_training_step_end(model, {}, {}, torch.tensor(0.0), iteration=1)
    assert gathered_inputs == [({}, {})]


def test_global_counts_include_other_data_owners_without_averaging_rank_ratios(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local, remote = stats.CapePoseStats(), stats.CapePoseStats()
    for callback, rows in ((local, _records()[:1]), (remote, _records()[1:2] * 3)):
        model = SimpleNamespace(cape_pose_stats_enabled=True, parallel_dims=None, cape_pose_observations=rows)
        callback.on_training_step_batch_end(model, {}, {}, torch.tensor(0.0))
    logged: list[dict[str, float]] = []
    monkeypatch.setattr(stats.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(stats.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(stats.dist, "get_rank", lambda: 0)

    def gather(destination: list[Any], value: Any) -> None:
        destination[:] = [value, ({}, {}), (remote._window, remote._examples), ({}, {})]

    monkeypatch.setattr(stats.dist, "all_gather_object", gather)
    monkeypatch.setattr(stats.wandb, "run", object())
    monkeypatch.setattr(stats.wandb, "log", lambda values, step: logged.append(values))
    local.on_train_end(SimpleNamespace(cape_pose_stats_enabled=True), iteration=10)
    assert logged[0]["train_cape_pose/window/all/all/samples"] == 4
    assert logged[0]["train_cape_pose/window/all/all/missing_expected_fraction"] == 0.75


def test_fallback_reasons_are_counted_per_source_and_exclude_pose_dropout(monkeypatch: pytest.MonkeyPatch) -> None:
    observations = cape_pose_observations(
        {
            "camera_pose_metadata": [
                {"domain": "robot", "dataset": "droid", "expected": True, "reason": "missing_camera_pose"},
                {"domain": "av", "dataset": "mads", "expected": True, "reason": "missing_lidar_pose"},
                {"domain": "av", "dataset": "mads", "expected": True, "reason": "missing_lidar_pose"},
                {"domain": "av", "dataset": "mads", "expected": True, "dropout": True},
            ]
        },
        [False] * 4,
    )
    logged: list[dict[str, float]] = []
    warnings: list[str] = []
    monkeypatch.setattr(stats.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(stats.wandb, "run", object())
    monkeypatch.setattr(stats.wandb, "log", lambda values, step: logged.append(values))
    monkeypatch.setattr(stats.log, "warning", warnings.append)
    model = SimpleNamespace(cape_pose_stats_enabled=True, cape_pose_observations=observations)
    callback = stats.CapePoseStats()
    callback.on_training_step_batch_end(model, {}, {}, torch.tensor(0.0))
    callback.on_train_end(model)
    prefix = "train_cape_pose/window/dataset/"
    assert logged[0][prefix + "robot/droid/fallback_reason/missing_camera_pose"] == 1
    assert logged[0][prefix + "av/mads/fallback_reason/missing_lidar_pose"] == 2
    assert logged[0][prefix + "av/mads/missing_expected_samples"] == 2
    assert logged[0][prefix + "av/mads/dropout_samples"] == 1
    assert any("reasons={'missing_lidar_pose': 2}" in message for message in warnings)


def test_pose_availability_is_not_inferred_from_identity_and_mixed_sources_stay_aligned() -> None:
    identity = torch.eye(4).tolist()  # [4,4]
    record = {"camera_keys": ["front"], "rig_geometry": {"camera_to_rig": {"front": identity}}}
    availability: list[bool] = []
    with pytest.warns(RuntimeWarning, match="original mRoPE"):
        poses = prepare_rotary_cape_poses(
            [record, None], vision_counts=[1, 1], num_views=[1, 1], lidar_counts=[0, 0], availability=availability
        )
    assert availability == [True, False]
    assert torch.equal(poses[0], poses[1])
    observations = cape_pose_observations({"dataset_name": ["av", "robot"]}, availability)
    assert [row["dataset"] for row in observations] == ["av", "robot"]
    assert observations[1]["expected"] is None


@pytest.mark.parametrize("capability", [{}, {"cape_pose_stats_enabled": False}])
def test_disabled_cape_does_not_communicate_or_emit_zero_coverage(
    monkeypatch: pytest.MonkeyPatch, capability: dict[str, bool]
) -> None:
    monkeypatch.setattr(stats.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(stats.dist, "get_world_size", lambda: 2)
    gathered: list[Any] = []
    monkeypatch.setattr(stats.dist, "all_gather_object", lambda *args: gathered.append(args))
    logged: list[Any] = []
    monkeypatch.setattr(stats.wandb, "run", object())
    monkeypatch.setattr(stats.wandb, "log", lambda values, step: logged.append(values))
    callback = stats.CapePoseStats()
    model = SimpleNamespace(**capability)
    callback.on_train_start(model)
    callback.on_training_step_batch_end(model, {}, {}, torch.tensor(0.0))
    callback.on_training_step_end(model, {}, {}, torch.tensor(0.0), iteration=100)
    callback.on_train_end(model, iteration=101)
    assert not gathered and not logged


def test_source_metadata_survives_collation_without_losing_sparse_or_optional_fields() -> None:
    identity = torch.eye(4).tolist()  # [4,4]
    record = {"camera_keys": ["front"], "rig_geometry": {"camera_to_rig": {"front": identity}}}
    samples = [
        {"camera_pose_metadata": {"domain": "av", "expected": True}, "camera_geometry": record},
        {
            "camera_pose_metadata": {"domain": "robotics", "expected": True, "reason": "missing wrist"},
            "camera_geometry": None,
        },
        {},
    ]
    for order in (samples, list(reversed(samples))):
        batch = custom_collate_fn(order)
        assert batch["camera_pose_metadata"] == [sample.get("camera_pose_metadata") for sample in order]
        assert batch["camera_geometry"] == [sample.get("camera_geometry") for sample in order]
        availability: list[bool] = []
        with pytest.warns(RuntimeWarning, match="original mRoPE"):
            prepare_rotary_cape_poses(
                batch["camera_geometry"],
                vision_counts=[1] * 3,
                num_views=[1] * 3,
                lidar_counts=[0] * 3,
                availability=availability,
            )
        assert availability == [sample.get("camera_geometry") is not None for sample in order]
        observations = cape_pose_observations(batch, [False] * 3)
        assert sorted(row["domain"] for row in observations) == ["av", "robotics", "unknown"]
        assert next(row for row in observations if row["domain"] == "robotics")["reason"] == "missing wrist"

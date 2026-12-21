# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The bidirectional joint sensor request side (retirement row 14): the batch builders produce legacy's training-shaped
dicts (``transfer.py:3030-3105``, ``:3628-3714``, ``:3873-3973``), the camera side resolves frames and media as
``_prepare_joint_camera_side`` (:3268), the radar control loader and the admission facts carry legacy's rules and texts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.datasets.generator.augmentors.text_tokenizer import (
    _SYSTEM_PROMPT_AV_JOINT_CAMERA_LIDAR_TRANSFER,
    _SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER,
    _SYSTEM_PROMPT_TRANSFER,
)
from cosmos_framework.datasets.generator.multiview.caption_chunks import MultiviewCaptionChunk
from cosmos_framework.inference.preprocessing import joint_sensor_requests as joint
from cosmos_framework.inference.preprocessing.lidar_ar_requests_test import _joint_sample

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_LEGACY_CAM_LIDAR_KEYS = {
    "dataset_name",
    "system_prompt",
    "video",
    "lidar",
    "lidar_frame_indices",
    "image_size",
    "num_frames",
    "sample_n_views",
    "num_video_frames_per_view",
    "enable_per_camera_vae_encoding",
    "num_vision_items_per_sample",
    "num_lidar_items_per_sample",
    "control_weights",
    "sequence_plan",
    "fps",
    "conditioning_fps",
    "caption",
}
_LEGACY_CAM_RADAR_KEYS = (_LEGACY_CAM_LIDAR_KEYS - {"lidar", "lidar_frame_indices", "num_lidar_items_per_sample"}) | {
    "radar",
    "radar_frame_indices",
    "num_radar_items_per_sample",
}
_LEGACY_TRI_KEYS = _LEGACY_CAM_LIDAR_KEYS | {"radar", "radar_frame_indices", "num_radar_items_per_sample"}


def _controls(num_views: int, frames: int = 5, size: int = 8) -> list[torch.Tensor]:
    return [torch.full((3, frames, size, size), 10 * (index + 1), dtype=torch.uint8) for index in range(num_views)]


# --- admission facts -------------------------------------------------------------------------------------------------------


def test_the_snapshot_codec_facts_name_the_sensors_the_checkpoint_can_decode() -> None:
    transfer_auto = {"lidar_tokenizer": {"_target": "lidar_tokenizer_v1_interface"}, "lidar_state_ch": 128}
    assert joint.snapshot_joint_sensor_codecs(transfer_auto) == (True, False)
    assert joint.snapshot_joint_sensor_codecs({**transfer_auto, "radar_tokenizer": {}, "radar_state_ch": 128}) == (
        True,
        True,
    )
    assert joint.snapshot_joint_sensor_codecs({"lidar_tokenizer": {}}) == (False, False)  # no channels: not bound
    assert joint.snapshot_joint_sensor_codecs(SimpleNamespace(lidar_tokenizer=None, lidar_state_ch=None)) == (
        False,
        False,
    )
    assert joint.snapshot_joint_sensor_codecs(None) == (False, False)


def test_the_mode_name_follows_legacys_dispatch_order() -> None:
    def flags(**values: bool) -> SimpleNamespace:
        return SimpleNamespace(
            is_joint_cam_lidar_radar_transfer=values.get("tri", False),
            is_joint_cam_lidar_transfer=values.get("lidar", False),
            is_joint_cam_radar_transfer=values.get("radar", False),
        )

    assert joint.joint_mode_name(flags(tri=True, lidar=True)) == "camera+LiDAR+radar"
    assert joint.joint_mode_name(flags(lidar=True)) == "camera+LiDAR"
    assert joint.joint_mode_name(flags(radar=True)) == "camera+radar"
    assert joint.joint_mode_name(flags()) is None
    assert joint.joint_mode_name(SimpleNamespace()) is None


# --- the camera items ------------------------------------------------------------------------------------------------------


def test_camera_items_pack_control_and_target_camera_major_with_legacys_rules() -> None:
    items = joint.build_joint_camera_items(
        _controls(2, frames=3),
        None,
        num_camera_frames=5,
        camera_height=8,
        camera_width=8,
        condition_frame_indexes_vision=None,
        device="cpu",
        optimize_raw_pixel_memory=False,
        mode_name="camera+LiDAR",
    )
    assert items.sample_n_views == 2 and items.condition_frame_indexes_vision == []
    control, target = items.items
    assert tuple(control.shape) == (1, 3, 10, 8, 8) and control.dtype == torch.uint8
    assert tuple(target.shape) == (1, 3, 10, 8, 8) and int(target.unique().item()) == 128  # gray target, no conditions
    assert control[0, :, :3].unique().tolist() == [10] and control[0, :, 3:5].unique().tolist() == [
        10
    ]  # last frame repeated
    assert items.size.tolist() == [[8.0, 8.0, 8.0, 8.0]]
    conditioned = joint.build_joint_camera_items(
        _controls(2, frames=5),
        _controls(2, frames=1),
        num_camera_frames=5,
        camera_height=8,
        camera_width=8,
        condition_frame_indexes_vision=[0],
        device="cpu",
        optimize_raw_pixel_memory=True,
        mode_name="camera+radar",
    )
    assert conditioned.condition_frame_indexes_vision == [0] and conditioned.items[1].device.type == "cpu"
    with pytest.raises(ValueError, match="Camera condition indexes require one camera condition per view"):
        joint.build_joint_camera_items(
            _controls(1),
            None,
            num_camera_frames=5,
            camera_height=8,
            camera_width=8,
            condition_frame_indexes_vision=[0],
            device="cpu",
            optimize_raw_pixel_memory=False,
            mode_name="camera+LiDAR",
        )
    with pytest.raises(ValueError, match="Joint camera conditions require non-empty condition frame indexes"):
        joint.build_joint_camera_items(
            _controls(1),
            _controls(1, frames=1),
            num_camera_frames=5,
            camera_height=8,
            camera_width=8,
            condition_frame_indexes_vision=[],
            device="cpu",
            optimize_raw_pixel_memory=False,
            mode_name="camera+LiDAR",
        )
    with pytest.raises(ValueError, match=re.escape("Expected camera control [3,T,H,W], got (3, 8, 8)")):
        joint.build_joint_camera_items(
            [torch.zeros(3, 8, 8, dtype=torch.uint8)],
            None,
            num_camera_frames=5,
            camera_height=8,
            camera_width=8,
            condition_frame_indexes_vision=None,
            device="cpu",
            optimize_raw_pixel_memory=False,
            mode_name="camera+LiDAR",
        )
    with pytest.raises(ValueError, match="joint camera\\+radar transfer requires at least one camera control"):
        joint.build_joint_camera_items(
            [],
            None,
            num_camera_frames=5,
            camera_height=8,
            camera_width=8,
            condition_frame_indexes_vision=None,
            device="cpu",
            optimize_raw_pixel_memory=False,
            mode_name="camera+radar",
        )


# --- the three batches -----------------------------------------------------------------------------------------------------


def _lidar_batch(**overrides: Any) -> dict[str, object]:
    fields: dict[str, Any] = dict(
        camera_control=_controls(2),
        lidar_control=torch.ones(3, 2, 4, 6),
        lidar_frame_ids=torch.tensor([0, 3]),
        num_camera_frames=5,
        num_lidar_sweeps=2,
        camera_height=8,
        camera_width=8,
        camera_fps=30.0,
        prompt_key="caption",
        prompt="A car.",
        negative_prompt=None,
        device="cpu",
    )
    fields.update(overrides)
    return joint.build_joint_cam_lidar_batch(**fields)


def test_the_camera_lidar_batch_carries_legacys_keys_items_and_plan() -> None:
    batch = _lidar_batch(negative_prompt="blurry", camera_view_ids=[1, 2])
    assert set(batch) == _LEGACY_CAM_LIDAR_KEYS | {"camera_geometry", "neg_caption", "view_indices_selection"}
    assert batch["dataset_name"] == "joint_cam_lidar_transfer" and batch["system_prompt"] == _SYSTEM_PROMPT_TRANSFER
    control, target = batch["lidar"]  # type: ignore[misc]
    assert tuple(control.shape) == (3, 2, 4, 6) and control.dtype == torch.float32 and float(target.abs().sum()) == 0.0
    assert batch["lidar_frame_indices"].tolist() == [[0, 3]]  # type: ignore[union-attr]
    assert batch["num_frames"].tolist() == [10] and batch["sample_n_views"].tolist() == [2]  # type: ignore[union-attr]
    assert batch["num_vision_items_per_sample"] == [2] and batch["num_lidar_items_per_sample"] == [2]
    assert batch["control_weights"] == [[1.0]] and batch["enable_per_camera_vae_encoding"] is True
    assert batch["fps"].tolist() == [30.0] and batch["conditioning_fps"].tolist() == [30.0]  # type: ignore[union-attr]
    assert batch["caption"] == ["A car."] and batch["neg_caption"] == ["blurry"]
    assert batch["view_indices_selection"].tolist() == [[1, 2]]  # type: ignore[union-attr]
    (plan,) = batch["sequence_plan"]  # type: ignore[misc]
    assert isinstance(plan, SequencePlan)
    assert (plan.has_text, plan.has_vision, plan.has_lidar) == (True, True, True)
    assert plan.condition_frame_indexes_lidar == [] and plan.vision_temporal_position_groups == [0, 0]
    assert getattr(plan, "has_radar", False) is False


def test_the_camera_lidar_batch_places_a_measured_prefix_and_switches_the_system_prompt_for_per_view_captions() -> None:
    prefix = torch.full((3, 1, 4, 6), 7.0)
    batch = _lidar_batch(lidar_condition=prefix, prompt=["cam a", "cam b"])
    _, target = batch["lidar"]  # type: ignore[misc]
    assert torch.equal(target[:, :1], prefix) and float(target[:, 1:].abs().sum()) == 0.0
    assert batch["sequence_plan"][0].condition_frame_indexes_lidar == [0]  # type: ignore[index]
    assert batch["system_prompt"] == _SYSTEM_PROMPT_AV_JOINT_CAMERA_LIDAR_TRANSFER and batch["caption"] == [
        ["cam a", "cam b"]
    ]
    with pytest.raises(
        ValueError, match="LiDAR condition must match control channels/grid and be a nonempty, proper prefix"
    ):
        _lidar_batch(lidar_condition=torch.zeros(3, 2, 4, 6))  # the whole clip is not a proper prefix
    with pytest.raises(ValueError, match="lidar_frame_ids has 3 entries but the batch carries 2 sweeps"):
        _lidar_batch(lidar_frame_ids=torch.tensor([0, 3, 6]))
    with pytest.raises(ValueError, match=re.escape("Expected LiDAR control [C,T,H,W], got (3, 4, 6)")):
        _lidar_batch(lidar_control=torch.ones(3, 4, 6))
    with pytest.raises(ValueError, match="Expected 2 camera view IDs, got 1"):
        _lidar_batch(camera_view_ids=[1])
    retained = _lidar_batch(optimize_raw_pixel_memory=True)
    from cosmos_framework.data.generator.conditioning.data_and_condition import (
        INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY,
    )

    assert retained[INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY][0] is retained["video"][0]  # type: ignore[index]


def test_the_camera_radar_batch_keys_off_the_view_count_and_carries_the_ambiguity_rows() -> None:
    radar = torch.rand(6, 3, 4, 4)
    ids = torch.tensor([0, 2, 3])
    common: dict[str, Any] = dict(
        radar_control=radar,
        radar_frame_ids=ids,
        num_camera_frames=5,
        camera_height=8,
        camera_width=8,
        camera_fps=30.0,
        prompt_key="caption",
        prompt="A car.",
        negative_prompt=None,
        device="cpu",
    )
    single = joint.build_joint_cam_radar_batch(camera_control=_controls(1), **common)
    assert (
        set(single) == _LEGACY_CAM_RADAR_KEYS | {"camera_geometry"}
        and single["system_prompt"] == _SYSTEM_PROMPT_TRANSFER
    )
    multi = joint.build_joint_cam_radar_batch(
        camera_control=_controls(3), radar_doppler_ambiguity=torch.tensor([1.0, 2.0, 3.0]), **common
    )
    assert (
        multi["system_prompt"] == _SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER
        and multi["dataset_name"] == "joint_cam_radar_transfer"
    )
    control, target = multi["radar"]  # type: ignore[misc]
    assert (
        torch.equal(control, radar)
        and float(target.abs().sum()) == 0.0
        and multi["radar_frame_indices"].tolist() == [[0, 2, 3]]
    )  # type: ignore[union-attr]
    rows = multi["radar_doppler_ambiguity"]  # type: ignore[index]
    assert len(rows) == 2 and rows[0].tolist() == [1.0, 2.0, 3.0] and rows[1].data_ptr() != rows[0].data_ptr()
    (plan,) = multi["sequence_plan"]  # type: ignore[misc]
    assert (plan.has_lidar, plan.has_radar, plan.condition_frame_indexes_radar) == (False, True, [])
    with pytest.raises(ValueError, match="radar_doppler_ambiguity has 2 values but the radar control has 3 scans"):
        joint.build_joint_cam_radar_batch(
            camera_control=_controls(1), radar_doppler_ambiguity=torch.tensor([1.0, 2.0]), **common
        )
    with pytest.raises(ValueError, match="radar_frame_ids has 2 entries but the batch carries 3 scans"):
        joint.build_joint_cam_radar_batch(camera_control=_controls(1), **{**common, "radar_frame_ids": ids[:2]})


def test_the_tri_sensor_batch_carries_both_streams_and_the_multiview_transfer_prompt() -> None:
    batch = joint.build_joint_cam_lidar_radar_batch(
        camera_control=_controls(7),
        lidar_control=torch.ones(3, 2, 4, 6),
        lidar_frame_ids=torch.tensor([0, 3]),
        radar_control=torch.rand(6, 3, 4, 4),
        radar_frame_ids=torch.tensor([0, 2, 3]),
        num_camera_frames=5,
        num_lidar_sweeps=2,
        camera_height=8,
        camera_width=8,
        camera_fps=30.0,
        prompt_key="caption",
        prompt=["c"] * 7,
        negative_prompt=None,
        device="cpu",
    )
    assert set(batch) == _LEGACY_TRI_KEYS | {"camera_geometry"}
    assert batch["dataset_name"] == "joint_cam_lidar_radar_transfer"
    # the tri-sensor recipe never set training's joint_cam_lidar flag: the multiview transfer prompt even with per-view captions
    assert batch["system_prompt"] == _SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER
    (plan,) = batch["sequence_plan"]  # type: ignore[misc]
    assert (plan.has_lidar, plan.has_radar) == (True, True)
    assert plan.condition_frame_indexes_lidar == [] and plan.condition_frame_indexes_radar == []


def test_the_tri_sensor_batch_places_a_measured_lidar_prefix_as_camera_lidar_does() -> None:
    prefix = torch.full((3, 1, 4, 6), 7.0)
    common: dict[str, Any] = dict(
        lidar_control=torch.ones(3, 2, 4, 6),
        lidar_condition=prefix,
        lidar_frame_ids=torch.tensor([0, 3]),
        num_camera_frames=5,
        num_lidar_sweeps=2,
        camera_height=8,
        camera_width=8,
        camera_fps=30.0,
        prompt_key="caption",
        prompt="A car.",
        negative_prompt=None,
        device="cpu",
    )
    tri = joint.build_joint_cam_lidar_radar_batch(
        camera_control=_controls(2),
        radar_control=torch.rand(6, 3, 4, 4),
        radar_frame_ids=torch.tensor([0, 2, 3]),
        **common,
    )
    pair = joint.build_joint_cam_lidar_batch(camera_control=_controls(2), **common)
    assert tri["sequence_plan"][0].condition_frame_indexes_lidar == [0]  # type: ignore[index]
    assert tri["sequence_plan"][0].condition_frame_indexes_radar == []  # type: ignore[index]
    assert torch.equal(tri["lidar"][1], pair["lidar"][1]) and torch.equal(tri["lidar"][1][:, :1], prefix)  # type: ignore[index]
    with pytest.raises(ValueError, match="LiDAR condition must match control channels/grid"):
        joint.build_joint_cam_lidar_radar_batch(
            camera_control=_controls(2),
            radar_control=torch.rand(6, 3, 4, 4),
            radar_frame_ids=torch.tensor([0, 2, 3]),
            **{**common, "lidar_condition": torch.zeros(3, 2, 4, 6)},
        )


def test_measured_front_scan_times_fill_the_front_rows_beside_the_corners_and_must_match_the_scan_ids() -> None:
    from cosmos_framework.datasets.generator.multiview.surround_radar import (
        ScanTimeReferenceMismatch,
        SurroundSensorClip,
    )

    corner = SurroundSensorClip(
        name="radar_corner_front_left",
        slot=1,
        radar_grid=torch.ones(6, 2, 4, 4),
        map_grid=torch.ones(6, 2, 4, 4),
        frame_ids=torch.tensor([45, 47]),
        scan_seconds=torch.tensor([0.0, 2.0 / 30.0]),
        true_ambiguity=torch.full((2,), 30.0),
        model_ambiguity=torch.full((2,), 21.0),
        ego_velocity=torch.zeros(2, 3),
    )
    kwargs: dict[str, Any] = dict(
        camera_control=_controls(2),
        radar_control=torch.rand(6, 3, 4, 4),
        radar_frame_ids=torch.tensor(
            [46, 48, 49]
        ),  # the front's first scan trails the window start (45) by 1.25 frames
        radar_doppler_ambiguity=torch.full((3,), 12.5),
        surround_clips=[corner],
        radar_sensors=["radar_corner_front_left", "radar_front_center"],
        first_camera_frame_id=45.0,
        num_camera_frames=5,
        camera_height=8,
        camera_width=8,
        camera_fps=30.0,
        prompt_key="caption",
        prompt="A car.",
        negative_prompt=None,
        device="cpu",
    )
    front = torch.tensor([1.25, 3.1, 4.4]) / 30.0  # fractional positions 46.25, 48.1, 49.4 -> ids 46, 48, 49
    batch = joint.build_joint_cam_radar_batch(front_scan_seconds=front, **kwargs)
    rows = batch["radar_scan_seconds"]
    assert isinstance(rows, list) and len(rows) == 4
    assert torch.equal(rows[0], corner.scan_seconds) and torch.equal(rows[1], corner.scan_seconds)  # the corner first
    assert torch.equal(rows[2], front) and torch.equal(rows[3], front)  # then the front's map and target
    # Without them the front keeps its grid placement (None rows), as before.
    grid = joint.build_joint_cam_radar_batch(**{**kwargs, "first_camera_frame_id": None})
    assert grid["radar_scan_seconds"][2] is None and grid["radar_scan_seconds"][3] is None  # type: ignore[index]
    # A time that rounds onto another camera frame than the scan's id is refused (the whole request, not just radar).
    with pytest.raises(ScanTimeReferenceMismatch, match="radar_front_center"):
        joint.build_joint_cam_radar_batch(front_scan_seconds=front + 2.0 / 30.0, **kwargs)
    with pytest.raises(ValueError, match="first_camera_frame_id"):
        joint.build_joint_cam_radar_batch(front_scan_seconds=front, **{**kwargs, "first_camera_frame_id": None})


def test_the_radar_batches_carry_the_physical_camera_ids_a_rig_embedding_checkpoint_needs() -> None:
    """GTC Berlin Nano + front radar learned a rig view embedding: every radar sample trained with
    ``view_indices_selection``, so the radar batches carry the cameras' physical IDs as camera + LiDAR does."""
    common: dict[str, Any] = dict(
        radar_control=torch.rand(6, 3, 4, 4),
        radar_frame_ids=torch.tensor([0, 2, 3]),
        num_camera_frames=5,
        camera_height=8,
        camera_width=8,
        camera_fps=30.0,
        prompt_key="caption",
        prompt="A car.",
        negative_prompt=None,
        device="cpu",
    )
    batch = joint.build_joint_cam_radar_batch(camera_control=_controls(2), camera_view_ids=[0, 6], **common)
    assert batch["view_indices_selection"].tolist() == [[0, 6]]  # type: ignore[union-attr]
    assert "view_indices_selection" not in joint.build_joint_cam_radar_batch(camera_control=_controls(2), **common)
    tri = joint.build_joint_cam_lidar_radar_batch(
        camera_control=_controls(1),
        camera_view_ids=[0],
        lidar_control=torch.ones(3, 2, 4, 6),
        lidar_frame_ids=torch.tensor([0, 3]),
        num_lidar_sweeps=2,
        **common,
    )
    assert tri["view_indices_selection"].tolist() == [[0]]  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="Expected 2 camera view IDs, got 1"):
        joint.build_joint_cam_radar_batch(camera_control=_controls(2), camera_view_ids=[0], **common)


# --- the radar control ------------------------------------------------------------------------------------------------------


def test_a_prepared_radar_tensor_is_coerced_and_its_scan_ids_spread_over_the_camera_window(tmp_path: Path) -> None:
    clip = torch.rand(1, 6, 4, 8, 8)
    path = tmp_path / "radar.pt"
    torch.save(clip, path)
    loaded, ids, ambiguity = joint.load_radar_transfer_control(path, num_camera_frames=7)
    assert tuple(loaded.shape) == (6, 4, 8, 8) and loaded.dtype == torch.float32 and ambiguity is None
    assert ids.tolist() == [0, 2, 4, 6]  # linspace(0, 6, 4).round()
    with pytest.raises(ValueError, match="num_camera_frames must be positive, got 0"):
        joint.load_radar_transfer_control(path, num_camera_frames=0)
    with pytest.raises(ValueError, match="Remote radar tensor controls are unsupported"):
        joint.load_radar_transfer_control("s3://bucket/radar.pt", num_camera_frames=7)
    with pytest.raises(
        ValueError, match="Unsupported radar control .*Use a MADS radar_bev .tar or a prepared .pt clip"
    ):
        joint.load_radar_transfer_control(tmp_path / "radar.npz", num_camera_frames=7)
    torch.save({"grid": clip}, tmp_path / "dict.pt")
    with pytest.raises(TypeError, match="must contain a tensor, got dict"):
        joint.load_radar_transfer_control(tmp_path / "dict.pt", num_camera_frames=7)
    with pytest.raises(ValueError, match=re.escape("Expected a 6-channel radar clip, got (3, 4, 8, 8)")):
        joint.coerce_radar_clip(torch.zeros(3, 4, 8, 8))
    with pytest.raises(ValueError, match="Expected one radar clip"):
        joint.coerce_radar_clip(torch.zeros(2, 6, 4, 8, 8))
    pipeline = SimpleNamespace(tokenizer_radar_gen=None)
    with pytest.raises(ValueError, match="Joint camera\\+radar inference needs a radar tokenizer"):
        joint.load_joint_radar_control(pipeline, SimpleNamespace(control_path=str(path)), num_camera_frames=7)
    with pytest.raises(ValueError, match="radar transfer requires radar.control_path"):
        joint.load_joint_radar_control(pipeline, SimpleNamespace(control_path=None), num_camera_frames=7)
    with_codec = SimpleNamespace(tokenizer_radar_gen=object())
    control_path, loaded, ids, _ = joint.load_joint_radar_control(
        with_codec, SimpleNamespace(control_path=path), num_camera_frames=7
    )
    assert control_path == str(path) and tuple(loaded.shape) == (6, 4, 8, 8) and ids.tolist() == [0, 2, 4, 6]


def _radar_manifest_tar(path: Path, scans: list[dict[str, Any]]) -> Path:
    import io
    import tarfile

    payload = json.dumps({"sensor": "front_radar_ars620", "framerate": 30.0, "scans": scans}).encode()
    with tarfile.open(path, "w") as tar:
        info = tarfile.TarInfo("manifest.json")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    return path


def test_the_front_scan_seconds_are_the_measured_times_of_the_scans_the_window_loader_selects(tmp_path: Path) -> None:
    from cosmos_framework.data.tokenizer.radar.preprocessing import (
        load_radar_bev_manifest,
        select_scans_for_camera_window,
    )

    def scan(frame_id: int, video_frame: Any) -> dict[str, Any]:
        return {
            "file": f"{frame_id}.npz",
            "camera_frame_id": frame_id,
            "doppler_ambiguity": 30.0,
            "video_frame": video_frame,
        }

    scans = [scan(44, 44.3), scan(46, 46.4), scan(48, 47.75), scan(50, 49.6)]
    path = _radar_manifest_tar(tmp_path / "radar.tar", scans)
    # Window 46..49 (4 frames from 46): the scans on camera frames 46 and 48, timed from frame 46 on the 30 fps clock.
    seconds = joint.load_front_scan_seconds(path, num_camera_frames=4, first_camera_frame_id=46)
    assert seconds.dtype == torch.float32 and seconds.shape == (2,)
    torch.testing.assert_close(seconds, torch.tensor([0.4, 1.75]) / 30.0, rtol=0, atol=1e-7)
    chosen = select_scans_for_camera_window(
        load_radar_bev_manifest(path.read_bytes()), min_camera_frame_id=46, max_camera_frame_id=49
    )
    assert [scan["camera_frame_id"] for scan in chosen] == [46, 48]  # one row per scan the grid loader decodes
    # A measured time that is missing or not finite cannot be filled in: refuse, never fall back to the grid.
    for bad in (None, float("nan"), "late"):
        broken = _radar_manifest_tar(tmp_path / "broken.tar", [scan(46, 46.4), scan(48, bad)])
        with pytest.raises(ValueError, match="video_frame"):
            joint.load_front_scan_seconds(broken, num_camera_frames=4, first_camera_frame_id=46)
    with pytest.raises(IndexError, match="no scan lands on camera frames"):
        joint.load_front_scan_seconds(path, num_camera_frames=2, first_camera_frame_id=60)


# --- the camera side ----------------------------------------------------------------------------------------------------------


class _Tokenizer:
    temporal_compression_factor = 4

    def get_latent_num_frames(self, num_pixel_frames: int) -> int:
        return (num_pixel_frames - 1) // 4 + 1

    def get_pixel_num_frames(self, num_latent_frames: int, **_: Any) -> int:
        return (num_latent_frames - 1) * 4 + 1


def _stub_pipeline() -> SimpleNamespace:
    return SimpleNamespace(
        tokenizer_vision_gen=_Tokenizer(),
        config=SimpleNamespace(tokenizer=SimpleNamespace(temporal_compression_factor=4), resolution="480"),
        input_caption_key="caption",
    )


def _loaders(calls: list[tuple[Path, int, str]]) -> tuple[Any, Any]:
    def video_loader(path: Path, *, target_h: int, target_w: int, max_frames: int, keep: str = "first") -> torch.Tensor:
        calls.append((Path(path), max_frames, keep))
        return torch.full((3, min(max_frames, 3), target_h, target_w), 9, dtype=torch.uint8)

    def image_loader(path: Path, target_h: int, target_w: int) -> torch.Tensor:
        calls.append((Path(path), 1, "image"))
        return torch.zeros(3, target_h, target_w, dtype=torch.uint8)

    return video_loader, image_loader


def test_the_camera_side_pads_to_the_vae_grid_and_loads_the_controls_round_robin(tmp_path: Path) -> None:
    control = tmp_path / "lidar_control.pt"
    control.write_bytes(b"x")
    sample = _joint_sample(tmp_path, control, num_frames=7)
    calls: list[tuple[Path, int, str]] = []
    video_loader, image_loader = _loaders(calls)
    side = joint.prepare_joint_camera_side(
        sample,
        _stub_pipeline(),
        per_view_captions=False,
        mode_name="camera+LiDAR",
        video_loader=video_loader,
        image_loader=image_loader,
    )
    width, height = sample.vision_size
    # 7 frames stay on the 4x grid (ceil(6/4)*4+1 = 9 padded, 7 kept) -- legacy :3327-3333 with max_frames None keeps the padded count
    assert (side.num_camera_frames, side.output_camera_frames) == (9, 9)
    assert (side.camera_height, side.camera_width, side.camera_fps) == (height, width, 30.0)
    assert side.view_prompts is None and side.camera_conditions is None and side.sample.prompt == "A car."
    assert [call[1:] for call in calls] == [(9, "first")] * len(sample.multiview.views)  # type: ignore[union-attr]
    assert [tuple(clip.shape[:2]) for clip in side.camera_controls] == [(3, 3)] * len(calls)
    bounded = joint.prepare_joint_camera_side(
        sample.model_copy(update={"max_frames": 7}),
        _stub_pipeline(),
        per_view_captions=False,
        mode_name="camera+LiDAR",
        video_loader=video_loader,
        image_loader=image_loader,
    )
    assert (bounded.num_camera_frames, bounded.output_camera_frames) == (9, 7)
    with pytest.raises(ValueError, match="This checkpoint tokenizes one caption per camera"):
        joint.prepare_joint_camera_side(
            sample, _stub_pipeline(), per_view_captions=True, mode_name="camera+LiDAR", video_loader=video_loader
        )
    with pytest.raises(ValueError, match="joint camera\\+radar inference requires a vision tokenizer"):
        joint.prepare_joint_camera_side(
            sample, SimpleNamespace(tokenizer_vision_gen=None), per_view_captions=False, mode_name="camera+radar"
        )


def test_the_joint_prompt_appends_the_modes_emphasis_sentence_when_asked(tmp_path: Path) -> None:
    control = tmp_path / "lidar_control.pt"
    control.write_bytes(b"x")
    sample = _joint_sample(tmp_path, control, num_frames=7, emphasize_control_in_prompt=True)
    video_loader, image_loader = _loaders([])
    side = joint.prepare_joint_camera_side(
        sample,
        _stub_pipeline(),
        per_view_captions=False,
        mode_name="camera+LiDAR",
        video_loader=video_loader,
        image_loader=image_loader,
    )
    prompt, negative = joint.joint_prompt(
        sample, _stub_pipeline(), side, control_emphasis=joint.JOINT_CAM_LIDAR_CONTROL_EMPHASIS, device="cpu"
    )
    assert isinstance(prompt, str) and prompt.endswith(joint.JOINT_CAM_LIDAR_CONTROL_EMPHASIS)
    assert prompt.startswith("A car.") and isinstance(negative, str) and negative  # the defaults' formatted negative
    assert joint.wsm_control_weight(sample) == 1.0


@pytest.mark.parametrize("per_view", [False, True])
def test_caption_files_keep_the_checkpoints_text_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, per_view: bool
) -> None:
    control = tmp_path / "lidar_control.pt"
    control.write_bytes(b"x")
    sample = _joint_sample(tmp_path, control, num_frames=7)
    assert sample.multiview is not None
    sample.multiview.load_caption_from_data = True
    chunk = MultiviewCaptionChunk(0, 0, 9, "Merged scene caption.", ["Front view.", "Side view."])
    monkeypatch.setattr(joint.multiview_captions, "load_caption_chunks", lambda sample: [chunk])
    video_loader, image_loader = _loaders([])
    side = joint.prepare_joint_camera_side(
        sample,
        _stub_pipeline(),
        per_view_captions=per_view,
        mode_name="camera+LiDAR",
        video_loader=video_loader,
        image_loader=image_loader,
    )
    prompt, _ = joint.joint_prompt(sample, _stub_pipeline(), side, control_emphasis="", device="cpu")
    if per_view:
        assert isinstance(prompt, list) and len(prompt) == len(chunk.view_prompts)
    else:
        assert isinstance(prompt, str) and "Merged scene caption." in prompt
        assert side.view_prompts is None


@pytest.mark.parametrize("lidar_pose_available", [False, True])
@pytest.mark.parametrize("per_view", [False, True])
def test_joint_pose_prefix_checks_lidar_and_precedes_the_formatted_caption(
    tmp_path: Path, lidar_pose_available: bool, per_view: bool
) -> None:
    control = tmp_path / "lidar_control.pt"
    control.write_bytes(b"x")
    sample = _joint_sample(tmp_path, control, emphasize_control_in_prompt=True)
    assert sample.multiview is not None
    matrix = torch.eye(4).tolist()  # [4,4] serialized transform
    sample.multiview.sensor_rig = {
        "camera_to_rig": {key: matrix for key in sample.multiview.camera_keys},
        **({"lidar_to_rig": matrix} if lidar_pose_available else {}),
    }
    video_loader, image_loader = _loaders([])
    side = joint.prepare_joint_camera_side(
        sample,
        _stub_pipeline(),
        per_view_captions=False,
        mode_name="camera+LiDAR",
        video_loader=video_loader,
        image_loader=image_loader,
    )
    side.view_prompts = ["The front view.", "The side view."] if per_view else None
    original, negative = joint.joint_prompt(
        sample, _stub_pipeline(), side, control_emphasis=joint.JOINT_CAM_LIDAR_CONTROL_EMPHASIS, device="cpu"
    )
    assert side.sample.multiview is not None
    side.sample.multiview.add_camera_pose_info_to_caption = True
    prefixed, prefixed_negative = joint.joint_prompt(
        sample, _stub_pipeline(), side, control_emphasis=joint.JOINT_CAM_LIDAR_CONTROL_EMPHASIS, device="cpu"
    )
    status = "available" if lidar_pose_available else "unavailable"
    if per_view:
        assert isinstance(original, list) and isinstance(prefixed, list)
        assert prefixed == [f"Camera pose information: {status}.\n{caption}" for caption in original]
    else:
        assert isinstance(original, str) and isinstance(prefixed, str)
        assert prefixed == f"Camera pose information: {status}.\n{original}"
    assert prefixed_negative == negative


@pytest.mark.parametrize("first_only", [True, False])
def test_joint_caption_selection(tmp_path: Path, first_only: bool) -> None:
    control = tmp_path / "lidar.pt"
    control.touch()
    sample = _joint_sample(tmp_path, control, num_frames=9, num_video_frames_per_chunk=9)
    multiview = sample.multiview
    assert multiview is not None
    views = []
    for view in multiview.views:
        path = tmp_path / f"{view.camera_key}.json"
        path.write_text(
            json.dumps(
                {
                    "caption_structured": {
                        "chunk_0_13": {
                            "start_frame": 0,
                            "end_frame": 13,
                            "caption": f"Opening caption {view.camera_key}.",
                        },
                        "chunk_26_39": {"start_frame": 26, "end_frame": 39, "caption": "Later."},
                    },
                }
            )
        )
        views.append(view.model_copy(update={"caption_path": path}))
    sample = sample.model_copy(
        update={
            "multiview": multiview.model_copy(
                update={
                    "views": views,
                    "load_caption_from_data": True,
                    "use_first_chunk_only": first_only,
                }
            )
        }
    )
    video, image = _loaders([])
    if not first_only:
        with pytest.raises(ValueError, match="uncovered frame range"):
            joint.prepare_joint_camera_side(
                sample,
                _stub_pipeline(),
                per_view_captions=True,
                mode_name="camera + LiDAR",
                video_loader=video,
                image_loader=image,
            )
        return
    side = joint.prepare_joint_camera_side(
        sample,
        _stub_pipeline(),
        per_view_captions=True,
        mode_name="camera + LiDAR",
        video_loader=video,
        image_loader=image,
    )
    assert side.num_camera_frames == 9
    assert side.view_prompts is not None
    for view, prompt in zip(views, side.view_prompts, strict=True):
        assert f"Opening caption {view.camera_key}." in prompt
        assert "Later." not in prompt
    assert "Opening caption" in side.sample.prompt and "Later." not in side.sample.prompt


def test_joint_caption_frames_follow_the_explicit_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    control = tmp_path / "lidar.pt"
    control.touch()
    caption = tmp_path / "caption.json"
    caption.write_text(
        json.dumps(
            {"caption_structured": {"chunk_0_351": {"start_frame": 0, "end_frame": 351, "caption": "A driving scene."}}}
        )
    )
    video = tmp_path / "control.mp4"
    video.touch()
    sample = _joint_sample(
        tmp_path,
        control,
        num_frames=9,
        multiview={
            "load_caption_from_data": True,
            "views": [
                {"camera_key": "camera_front_wide_120fov", "control_path": str(video), "caption_path": str(caption)}
            ],
        },
    )
    # Bound CPU pixel allocation; the real caption reader and joint camera preparation remain under test.
    monkeypatch.setattr(type(sample), "vision_size", property(lambda _: (16, 8)))
    video_loader, image_loader = _loaders([])
    side = joint.prepare_joint_camera_side(
        sample,
        _stub_pipeline(),
        per_view_captions=False,
        mode_name="camera+LiDAR",
        video_loader=video_loader,
        image_loader=image_loader,
    )
    assert side.num_camera_frames == side.sample.num_frames == 9

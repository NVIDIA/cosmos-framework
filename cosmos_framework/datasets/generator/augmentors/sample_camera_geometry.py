# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Read sampled camera geometry independently of whether actions are generated."""

from typing import Any

import numpy as np
import torch

from cosmos_framework.data.augmentors.augmentor import Augmentor
from cosmos_framework.data.generator.conditioning.pose_availability import CAMERA_POSE_METADATA_KEY
from cosmos_framework.datasets.generator.multiview.camera_pose_actions import (
    SOURCE_STREAM_ID_KEY,
    camera_to_world_from_pose_table,
    read_camera_pose_table_from_bytes,
)
from cosmos_framework.datasets.generator.multiview.caption_format import (
    format_camera_pose_caption,
    format_sample_rig_caption,
)

from cosmos_framework.datasets.generator.multiview.sample_cape import (
    SampleCapePoses,
    resolve_sample_start_poses,
)
from cosmos_framework.datasets.generator.multiview.sensor_rig import (
    parse_sensor_rig,
    read_camera_to_rig_pickle,
)

SOURCE_CAPE_RIG_KEY = "_cape_rig_json"
SOURCE_CAPE_CAMERA_RIG_KEY = "_cape_camera_to_rig"


class SampleCameraGeometry(Augmentor):
    """Publish geometry and provenance before caption tokenization in any domain.

    Reuse physical-rig geometry if a previous reader supplied it. Pose sidecars
    are optional for I2V/transfer; their absence preserves the sample and is
    counted as fallback. Invalid selected poses retain the media and report a
    distinct fallback reason; malformed training layouts still raise.
    """

    def __init__(
        self,
        pose_keys: dict[str, str],
        stream_ids: dict[str, str],
        *,
        add_camera_pose_info_to_caption: bool = False,
        correct_radar_mount: bool = True,
        emit_camera_start_poses: bool = False,
    ) -> None:
        super().__init__([], None, None)
        self.pose_keys: dict[str, str] = dict(pose_keys)
        self.stream_ids: dict[str, str] = dict(stream_ids)
        self.add_camera_pose_info_to_caption: bool = add_camera_pose_info_to_caption
        self.correct_radar_mount: bool = correct_radar_mount
        self.emit_camera_start_poses: bool = emit_camera_start_poses

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        keys = list(data["camera_keys_selection"])
        record = data.get("camera_geometry")
        source = dict(data.get(CAMERA_POSE_METADATA_KEY) or {})
        lidar, radar = data.get("lidar"), data.get("radar")
        has_lidar = bool(lidar) if isinstance(lidar, list) else lidar is not None
        has_radar = bool(radar) if isinstance(radar, list) else radar is not None
        plan = data.get("sequence_plan")
        radar_sensor_names = plan.radar_sensor_names if plan is not None and has_radar else None
        source_ids = data.get(SOURCE_STREAM_ID_KEY) or self.stream_ids
        raw_rig = data.pop(SOURCE_CAPE_RIG_KEY, None)
        camera_rig = data.pop(SOURCE_CAPE_CAMERA_RIG_KEY, None)
        failure = str(source.get("cape_error") or "")
        if source.get("dropout", False):
            failure = "pose_dropout"
        elif has_radar and source.get("radar_mount_unavailable", False):
            failure = "unknown_radar_mount"
        elif raw_rig is not None:
            physical_keys = {key: f"camera_{source_ids[key].removeprefix('camera_')}" for key in keys}
            try:
                rig = parse_sensor_rig(
                    raw_rig,
                    camera_keys=list(physical_keys.values()),
                    include_lidar=has_lidar,
                    include_radar=has_radar and radar_sensor_names is None,
                    radar_sensor_names=radar_sensor_names,
                    correct_radar_mount=self.correct_radar_mount,
                )
                rig["camera_to_rig"] = {
                    key: rig["camera_to_rig"].get(physical_key) for key, physical_key in physical_keys.items()
                }
                record = {"camera_keys": keys, "rig_geometry": rig}
            except (ValueError, KeyError, TypeError, AttributeError):
                # A malformed nested rig field (for example a null correction)
                # is invalid optional geometry, not a reason to lose the media.
                failure = "invalid_rig_asset"
        elif camera_rig is not None:
            # The older Action export publishes individual camera-to-vehicle
            # matrices. Check only the final selection, and retain its common
            # vehicle origin instead of rebasing these onto the sampled mean.
            try:
                record = {
                    "camera_keys": keys,
                    "rig_geometry": {
                        "camera_to_rig": {
                            key: read_camera_to_rig_pickle(camera_rig[key]) if camera_rig.get(key) is not None else None
                            for key in keys
                        }
                    },
                }
            except (ValueError, KeyError, TypeError):
                failure = "invalid_camera_pose"
        decision = (
            SampleCapePoses(None, failure)
            if failure
            else resolve_sample_start_poses(
                record,
                num_views=len(keys),
                has_lidar=has_lidar,
                has_radar=has_radar,
                radar_sensor_names=radar_sensor_names,
            )
        )
        # Explicit dropout and invalid physical rigs must never be reconstructed
        # from spare sidecars. Ray calibration is independent: absent intrinsics
        # do not invalidate valid sampled start poses for CaPE.
        if decision.poses is None and record is None and not failure and self.pose_keys:
            frame_indices = torch.as_tensor(data["frame_indices"]).reshape(-1)  # [T]
            if not frame_indices.numel():
                raise ValueError("Sample camera geometry needs a nonempty sampled frame window")
            starts: list[np.ndarray] = []
            for key in keys:
                payload = data.get(self.pose_keys.get(key, ""))
                if payload is None:
                    break
                try:
                    table = read_camera_pose_table_from_bytes(payload)
                    camera_poses = camera_to_world_from_pose_table(
                        table, frame_indices=[int(frame_indices[0])], expected_stream_id=source_ids[key]
                    )  # [1,4,4]
                except (ValueError, KeyError, TypeError, OSError):
                    # Arrow reports corrupt Parquet data pages as OSError even
                    # when the footer/schema can be read successfully.
                    decision = SampleCapePoses(None, "invalid_camera_pose")
                    break
                starts.append(camera_poses[0])  # list[[4,4]]
            if len(starts) == len(keys):
                record = {
                    "camera_keys": keys,
                    "camera_start_pose_se3": torch.as_tensor(np.stack(starts), dtype=torch.float32),
                }  # [V,4,4]
                decision = resolve_sample_start_poses(
                    record,
                    num_views=len(keys),
                    has_lidar=has_lidar,
                    has_radar=has_radar,
                    radar_sensor_names=radar_sensor_names,
                )
        poses = decision.poses  # [V+has_lidar+R,4,4] or None
        available = poses is not None
        # The native CaPE adapter consumes the same finalized selection and fallback decision.
        data["camera_geometry"] = {
            **(record or {}),
            "camera_keys": keys,
            "camera_pose_available": available,
            "pose_fallback_reason": decision.reason,
            "sample_cape_poses": poses,
            "radar_sensor_names": radar_sensor_names,
        }
        if self.emit_camera_start_poses:
            # Ultra's pose-CaPE receiver and native AV use the same final decision.
            # Camera-derived action block v uses camera v's start pose. Robot
            # joint/EEF streams publish their mount poses in their own loader.
            data["camera_pose_available"] = available
            data["caption_pose_se3"] = torch.eye(4, dtype=torch.float32) if available else None  # [4,4] or None
            data["camera_start_pose_se3"] = poses[: len(keys)] if available else None  # [V,4,4] or None
            data["action_stream_camera_pose_se3"] = poses[: len(keys)] if available else None  # [V,4,4] or None
            data["lidar_start_pose_se3"] = (
                poses[len(keys) : len(keys) + 1] if available and has_lidar else None
            )  # [1,4,4] or None
            radar_poses = poses[len(keys) + int(has_lidar) :] if available and has_radar else None  # [R,4,4]
            if radar_poses is not None and plan is not None and plan.radar_items_per_sensor is not None:
                # The pose receiver consumes one row per radar item. Surround
                # controls and targets are consecutive within each sensor group.
                radar_poses = radar_poses.repeat_interleave(plan.radar_items_per_sensor, dim=0)  # [R*items,4,4]
            data["radar_start_pose_se3"] = radar_poses
        captions = data.get("ai_caption") if self.add_camera_pose_info_to_caption else None
        if isinstance(captions, list):
            if len(captions) != len(keys):
                raise ValueError("Per-view captions must match the sampled cameras")
            data["ai_caption"] = [
                format_camera_pose_caption(
                    format_sample_rig_caption(caption, keys, view_key=key) if self.emit_camera_start_poses else caption,
                    available=available,
                )
                for key, caption in zip(keys, captions, strict=True)
            ]
        elif captions is not None:
            data["ai_caption"] = format_camera_pose_caption(
                format_sample_rig_caption(captions, keys) if self.emit_camera_start_poses else captions,
                available=available,
            )

        source.setdefault("expected", None)
        source["reason"] = decision.reason
        data[CAMERA_POSE_METADATA_KEY] = source
        return data

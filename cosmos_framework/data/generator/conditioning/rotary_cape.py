# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""AV CaPE poses, in sampled camera order followed by LiDAR and front radar."""

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from cosmos_framework.data.generator.conditioning.pose_availability import warn_missing_camera_pose
from cosmos_framework.datasets.generator.multiview.camera_geometry import static_sensor_rig_poses


def selected_sensor_poses(record: Mapping[str, Any] | None, *, has_lidar: bool, has_radar: bool) -> Any:
    """Use a finalized pose selection, including a rejection, before consulting raw calibration."""
    if record is not None and "sample_cape_poses" in record:
        # The optional production gate has already selected/validated every participating sensor.
        return record["sample_cape_poses"]  # [V+has_lidar+R,4,4] or None
    return static_sensor_rig_poses(record, has_lidar=has_lidar, has_radar=has_radar)


def prepare_rotary_cape_poses(
    records: Sequence[Mapping[str, Any] | None] | None,
    *,
    vision_counts: Sequence[int],
    num_views: Sequence[int] | None,
    lidar_counts: Sequence[int],
    availability: list[bool] | None = None,
    radar_counts: Sequence[int] | None = None,
    sample_has_sensor_layout: Sequence[bool] | None = None,
) -> list[torch.Tensor]:
    """Return [V+has_lidar+R,4,4] per sample; absent poses disable CaPE for the entire sample.

    A sample without sensor layout of its own (``sample_has_sensor_layout``; ``None`` means every sample has it) takes
    one identity pose, [1,4,4]: multiview attention describes it as a single view over its whole generation split,
    whatever vision items it owns, and CaPE leaves that view as it is.

    Camera transforms map optical axes into the common FLU rig; LiDAR uses its
    sensor axes. Translations stay in metres. Controls and targets share poses.
    Unified records preserve physical-rig poses or the guarded mean of sampled camera start poses.
    Only the sampled start is used; future target poses do not condition the model.
    Identity here is a no-op on post-mRoPE Q/K, not invented calibration; the
    source geometry remains absent. Malformed supplied transforms still raise.
    """
    if records is None:
        raise ValueError(
            "rotary_cape requires camera_geometry records; the loader must explicitly supply "
            "a per-sample None for missing geometry"
        )
    if len(lidar_counts) != len(vision_counts) or len(records) != len(vision_counts):
        raise ValueError("rotary_cape camera_geometry records must match the packed samples")
    radar_counts = [0] * len(vision_counts) if radar_counts is None else radar_counts
    if len(radar_counts) != len(vision_counts):
        raise ValueError("rotary_cape radar counts must match the packed samples")
    if sample_has_sensor_layout is not None and len(sample_has_sensor_layout) != len(vision_counts):
        raise ValueError("rotary_cape sensor layout flags must match the packed samples")
    num_views = [1] * sum(vision_counts) if num_views is None else num_views
    if len(num_views) != sum(vision_counts):
        raise ValueError("rotary_cape requires per-camera VAE view counts")
    result: list[torch.Tensor] = []
    cursor = 0
    for sample, (record, vc, lc) in enumerate(zip(records, vision_counts, lidar_counts, strict=True)):
        if sample_has_sensor_layout is not None and not sample_has_sensor_layout[sample]:
            # Not a rig sample, so no geometry is missing: CaPE is simply not applied to it.
            if availability is not None:
                availability.append(False)
            result.append(torch.eye(4, dtype=torch.float32).unsqueeze(0))  # [1,4,4]
            cursor += vc
            continue
        views = num_views[cursor : cursor + vc]
        if not views or views[0] < 1 or any(v != views[0] for v in views):
            raise ValueError(f"Sample {sample}: camera geometry does not match sampled view order/count")
        if record and len(record["camera_keys"]) != views[0]:
            raise ValueError(f"Sample {sample}: camera geometry does not match sampled view order/count")
        has_radar = bool(radar_counts[sample])
        matrices = selected_sensor_poses(record, has_lidar=bool(lc), has_radar=has_radar)
        if availability is not None:
            availability.append(matrices is not None)
        if matrices is None:
            warn_missing_camera_pose()
            result.append(
                torch.eye(4, dtype=torch.float32).repeat(
                    views[0]
                    + bool(lc)
                    + (len(record.get("radar_sensor_names") or [0]) if record and has_radar else int(has_radar)),
                    1,
                    1,
                )
            )  # [V+has_lidar+R,4,4]
        else:
            result.append(torch.as_tensor(matrices, dtype=torch.float32))  # [V+has_lidar+R,4,4]
        cursor += vc
    return result

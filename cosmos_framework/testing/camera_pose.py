# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Synthetic camera poses for CPU tests that exercise the real Parquet reader."""

import io

import pyarrow as pa
import pyarrow.parquet as pq

_POSE_METADATA = {
    b"schema_name": b"cosmos.multiview.camera_pose",
    b"camera_axes": b"x_right_y_down_z_forward",
    b"transform_direction": b"camera_to_world",
    b"translation_unit": b"meter",
    b"quaternion_order": b"qw_qx_qy_qz",
}


def camera_pose_parquet_bytes(stream_id: str, *, num_frames: int) -> bytes:
    sample_indices = list(range(num_frames))
    table = pa.table(
        {
            "stream_id": [stream_id] * num_frames,
            "sample_index": sample_indices,
            "episode_time_ns": sample_indices,
            "position_x_m": [float(idx) for idx in sample_indices],
            "position_y_m": [0.0] * num_frames,
            "position_z_m": [0.0] * num_frames,
            "orientation_qw": [1.0] * num_frames,
            "orientation_qx": [0.0] * num_frames,
            "orientation_qy": [0.0] * num_frames,
            "orientation_qz": [0.0] * num_frames,
        }
    ).replace_schema_metadata(_POSE_METADATA)
    output = io.BytesIO()
    pq.write_table(table, output)
    return output.getvalue()

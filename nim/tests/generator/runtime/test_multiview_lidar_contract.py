# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Pins the vLLM-Omni LiDAR helpers the runtime imports lazily, so a vLLM-Omni bump that
changes them fails here instead of on the first multiview LiDAR request.
"""

from __future__ import annotations

import inspect
import tempfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
lidar = pytest.importorskip("vllm_omni.model_extras.cosmos3_lidar")
from cosmos3_serving.generator import multiview

required_lidar_sweeps, serialize_lidar_output = lidar.required_lidar_sweeps, lidar.serialize_lidar_output


def test_required_lidar_sweeps_signature_and_rounding() -> None:
    assert list(inspect.signature(required_lidar_sweeps).parameters) == [
        "num_frames",
        "camera_fps",
        "lidar_fps",
    ]
    for num_frames, camera_fps, lidar_fps in ((201, 30.0, 10.0), (200, 30.0, 10.0), (401, 30.0, 10.0), (93, 24.0, 10.0)):
        assert required_lidar_sweeps(num_frames, camera_fps, lidar_fps) == round(
            num_frames * lidar_fps / camera_fps
        )
    assert required_lidar_sweeps(201, 30.0, 10.0) == 67
    for bad in ((0, 30.0, 10.0), (201, 0.0, 10.0), (201, 30.0, float("inf")), (1, 300.0, 10.0)):
        try:
            required_lidar_sweeps(*bad)
        except ValueError:
            continue
        raise AssertionError(f"required_lidar_sweeps{bad} did not raise ValueError")


def test_sweep_wrapper_uses_the_engine_rule() -> None:
    # The runtime asks for the sweeps of the 4k+1 clip the model generates.
    assert multiview.multiview_lidar_sweeps(200, 30.0) == required_lidar_sweeps(201, 30.0, 10.0)


def test_serialize_lidar_output_matches_what_the_runtime_validates() -> None:
    assert callable(serialize_lidar_output)
    assert list(inspect.signature(serialize_lidar_output).parameters) == ["frames", "metadata"]
    frames = torch.zeros((1, 3, 2, 128, 1800), dtype=torch.float32)
    blob, details = serialize_lidar_output(frames, {"fps": 10.0})
    assert isinstance(blob, bytes)
    assert details["shape"] == [3, 2, 128, 1800]
    assert details["num_frames"] == 2 and details["fps"] == 10.0
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "lidar.safetensors"
        path.write_bytes(blob)
        multiview.validate_multiview_lidar(str(path), label="lidar", min_sweeps=2)
    try:
        serialize_lidar_output(frames.double(), {"fps": 10.0})
    except ValueError:
        return
    raise AssertionError("serialize_lidar_output accepted a non-FP32 tensor")


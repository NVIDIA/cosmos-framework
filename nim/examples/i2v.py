# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Canonical image-to-video request data."""

from pathlib import Path

from examples.common import LocalMediaRequests


ASSET = Path(__file__).resolve().parent / "assets" / "car_driving.jpg"

CASES = LocalMediaRequests({
    "i2v": {
        "model_mode": "image2video",
        "prompt": (
            "Seen through the windshield, the road curves around the mountain "
            "as the car drives steadily forward."
        ),
        "input_reference": ASSET,
        "resolution": "720",
        "num_frames": 189,
        "fps": 24.0,
        "num_inference_steps": 35,
        "guidance_scale": 6.0,
        "flow_shift": 10.0,
        "seed": 0,
    },
})

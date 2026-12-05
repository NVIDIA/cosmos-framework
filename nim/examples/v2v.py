# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Canonical video-to-video request data."""

VIDEO_URL = (
    "https://github.com/nvidia-cosmos/cosmos-dependencies/raw/"
    "2b17a2413bd86b2cf9b03823637108851e4ddf2d/inputs/vision/robot_pouring.mp4"
)

CASES = {
    "v2v": {
        "model_mode": "video2video",
        "prompt": (
            "A robotic arm holding a small green pitcher pours a transparent liquid "
            "into a clear glass containing a reddish-brown liquid and a spoon, in a "
            "clean modern indoor setting with bright lighting and soft shadows."
        ),
        "input_reference": VIDEO_URL,
        "condition_frame_indexes_vision": [0, 1],
        "condition_video_keep": "first",
        "resolution": "720",
        "num_frames": 93,
        "fps": 24.0,
        "num_inference_steps": 35,
        "guidance_scale": 6.0,
        "flow_shift": 10.0,
        "seed": 0,
    },
}

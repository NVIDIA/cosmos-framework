# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Canonical text-to-video request data."""


CASES = {
    "t2v": {
        "model_mode": "text2video",
        "prompt": "A storm trooper vacuuming the beach.",
        "resolution": "720_16_9",
        "num_frames": 189,
        "fps": 24.0,
        "num_inference_steps": 35,
        "guidance_scale": 6.0,
        "flow_shift": 10.0,
        "seed": 0,
    },
}

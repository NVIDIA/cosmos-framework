# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Explicit DROID policy request data."""

from pathlib import Path

from examples.common import media_to_data_url

ASSET = Path(__file__).resolve().parent / "assets" / "policy_droid_observation.jpg"

REQUEST = {
    "model_mode": "policy",
    "prompt": "Remove the crumpled paper from the sink and place it in the trash can.",
    "input_reference": media_to_data_url(ASSET),
    "action_params": {
        "domain_name": "droid_lerobot",
        "action_chunk_size": 32,
        "observation": {
            "observation/joint_position": [
                0.04376881942152977,
                -0.40943676233291626,
                0.42356184124946594,
                -2.431333065032959,
                -0.027579963207244873,
                1.9793097972869873,
                0.6358067393302917,
            ],
            "observation/gripper_position": 0.0,
        },
    },
    "seed": 0,
}

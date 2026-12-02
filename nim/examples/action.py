# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Canonical action-capability request data."""

import json
from pathlib import Path

from examples.common import ExampleRequestError, LocalMediaRequests


ASSETS = Path(__file__).resolve().parent / "assets"
INVERSE_VIDEO_URL = (
    "https://github.com/nvidia-cosmos/cosmos-dependencies/raw/"
    "2b17a2413bd86b2cf9b03823637108851e4ddf2d/inputs/action/"
    "bridge_20260501_0.mp4"
)


def _load_trajectory(path: Path) -> list[list[float]]:
    trajectory = json.loads(path.read_text())
    if not isinstance(trajectory, list) or not trajectory:
        raise ExampleRequestError(f"Trajectory must be a non-empty list: {path}")
    if not all(isinstance(row, list) and row for row in trajectory):
        raise ExampleRequestError(f"Trajectory rows must be non-empty lists: {path}")
    width = len(trajectory[0])
    if any(len(row) != width for row in trajectory):
        raise ExampleRequestError(f"Trajectory rows have inconsistent widths: {path}")
    try:
        return [[float(value) for value in row] for row in trajectory]
    except (TypeError, ValueError) as exc:
        raise ExampleRequestError(f"Trajectory contains a non-numeric value: {path}") from exc


ACTION_IMAGE = ASSETS / "av_action.jpg"
FORWARD_TRAJECTORIES = {
    direction: _load_trajectory(ASSETS / f"av_{direction}_trajectory.json")
    for direction in ("forward", "left", "right")
}

CASES = LocalMediaRequests({
    "action_forward_dynamics_left": {
        "model_mode": "forward_dynamics",
        "prompt": "You are an autonomous vehicle planning system.",
        "input_reference": ACTION_IMAGE,
        "action_params": {
            "domain_name": "av",
            "action_chunk_size": 60,
            "action": FORWARD_TRAJECTORIES["left"],
            "raw_action_dim": 9,
            "action_space": "joint_pos",
            "image_size": "480",
            "action_fps": 10.0,
        },
        "fps": 10.0,
        "num_inference_steps": 30,
        "guidance_scale": 1.0,
        "flow_shift": 10.0,
        "seed": 0,
    },
    "action_forward_dynamics_right": {
        "model_mode": "forward_dynamics",
        "prompt": "You are an autonomous vehicle planning system.",
        "input_reference": ACTION_IMAGE,
        "action_params": {
            "domain_name": "av",
            "action_chunk_size": 60,
            "action": FORWARD_TRAJECTORIES["right"],
            "raw_action_dim": 9,
            "action_space": "joint_pos",
            "image_size": "480",
            "action_fps": 10.0,
        },
        "fps": 10.0,
        "num_inference_steps": 30,
        "guidance_scale": 1.0,
        "flow_shift": 10.0,
        "seed": 0,
    },
    "action_forward_dynamics_forward": {
        "model_mode": "forward_dynamics",
        "prompt": "You are an autonomous vehicle planning system.",
        "input_reference": ACTION_IMAGE,
        "action_params": {
            "domain_name": "av",
            "action_chunk_size": 60,
            "action": FORWARD_TRAJECTORIES["forward"],
            "raw_action_dim": 9,
            "action_space": "joint_pos",
            "image_size": "480",
            "action_fps": 10.0,
        },
        "fps": 10.0,
        "num_inference_steps": 30,
        "guidance_scale": 1.0,
        "flow_shift": 10.0,
        "seed": 0,
    },
    "action_policy": {
        "model_mode": "policy",
        "prompt": "You are an autonomous vehicle planning system.",
        "input_reference": ACTION_IMAGE,
        "action_params": {
            "domain_name": "av",
            "action_chunk_size": 60,
            "raw_action_dim": 9,
            "action_space": "joint_pos",
            "image_size": "480",
            "action_fps": 10.0,
        },
        "fps": 10.0,
        "num_inference_steps": 30,
        "guidance_scale": 1.0,
        "flow_shift": 10.0,
        "seed": 0,
    },
    "action_inverse_dynamics": {
        "model_mode": "inverse_dynamics",
        "prompt": "Put the pot to the left of the purple item.",
        "input_reference": INVERSE_VIDEO_URL,
        "action_params": {
            "domain_name": "bridge_orig_lerobot",
            "action_chunk_size": 16,
            "raw_action_dim": 10,
            "action_space": "joint_pos",
            "image_size": "480",
            "action_fps": 5.0,
        },
        "fps": 5.0,
        "num_inference_steps": 30,
        "guidance_scale": 1.0,
        "flow_shift": 10.0,
        "seed": 0,
    },
})

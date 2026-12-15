# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Canonical transfer request data."""

import json
from pathlib import Path

from examples.common import ExampleRequestError


# Keep catalog media immutable so a stable case ID always sends the same input.
COSMOS_COOKBOOK_ASSET_ROOT = (
    "https://raw.githubusercontent.com/NVIDIA/cosmos/"
    "c2392d18924ac9df26d0d7c3cb6731f9926abcd2/"
    "cookbooks/cosmos3/generator/transfer/assets"
)
LOCAL_PROMPT_ROOT = Path(__file__).resolve().parent / "assets" / "transfer"
ROBOT_VIDEO_URL = (
    "https://media.githubusercontent.com/media/nvidia-cosmos/"
    "cosmos-transfer2.5/ec1b10fba4665d53a0398a4daa096873cee6b6e3/"
    "assets/robot_example/robot_input.mp4"
)


def _precomputed_control_url(hint: str) -> str:
    return f"{COSMOS_COOKBOOK_ASSET_ROOT}/{hint}/control_{hint}.mp4"


def _load_precomputed_prompt(hint: str) -> str:
    path = LOCAL_PROMPT_ROOT / hint / "prompt.json"
    try:
        prompt = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExampleRequestError(f"Failed to load transfer prompt {path}: {exc}") from exc
    if not isinstance(prompt, dict):
        raise ExampleRequestError(f"Transfer prompt must be a JSON object: {path}")
    return json.dumps(prompt, separators=(",", ":"))


ROBOT_PROMPT = (
    "A contemporary luxury kitchen with marble countertops and a white robot "
    "arm interacting with a coffee cup and espresso machine at sunset."
)
PRECOMPUTED_PROMPTS = {
    hint: _load_precomputed_prompt(hint)
    for hint in ("edge", "blur", "depth", "seg", "wsm")
}
# The upstream single-hint fixtures depict unrelated scenes. Reuse one fixture
# for the multi-input capability smoke so the controls stay spatially aligned.
MULTI_CONTROL_FIXTURE = "depth"

CASES = {
    "transfer_precomputed_edge": {
        "model_mode": "video2video",
        "prompt": PRECOMPUTED_PROMPTS["edge"],
        "transfer": {
            "edge": {"video": _precomputed_control_url("edge")},
            "control_guidance": 1.5,
            "num_conditional_frames": 1,
            "num_first_chunk_conditional_frames": 0,
            "num_video_frames_per_chunk": 121,
        },
        "resolution": "720_16_9",
        "num_frames": 121,
        "fps": 30.0,
        "num_inference_steps": 50,
        "guidance_scale": 3.0,
        "flow_shift": 10.0,
        "seed": 0,
    },
    "transfer_precomputed_blur": {
        "model_mode": "video2video",
        "prompt": PRECOMPUTED_PROMPTS["blur"],
        "transfer": {
            "blur": {"video": _precomputed_control_url("blur")},
            "control_guidance": 1.5,
            "num_conditional_frames": 1,
            "num_first_chunk_conditional_frames": 0,
            "num_video_frames_per_chunk": 121,
        },
        "resolution": "720_4_3",
        "num_frames": 121,
        "fps": 30.0,
        "num_inference_steps": 50,
        "guidance_scale": 3.0,
        "flow_shift": 10.0,
        "seed": 0,
    },
    "transfer_precomputed_depth": {
        "model_mode": "video2video",
        "prompt": PRECOMPUTED_PROMPTS["depth"],
        "transfer": {
            "depth": {"video": _precomputed_control_url("depth")},
            "control_guidance": 1.5,
            "num_conditional_frames": 1,
            "num_first_chunk_conditional_frames": 0,
            "num_video_frames_per_chunk": 121,
        },
        "resolution": "720_16_9",
        "num_frames": 121,
        "fps": 30.0,
        "num_inference_steps": 50,
        "guidance_scale": 3.0,
        "flow_shift": 10.0,
        "seed": 0,
    },
    "transfer_precomputed_seg": {
        "model_mode": "video2video",
        "prompt": PRECOMPUTED_PROMPTS["seg"],
        "transfer": {
            "seg": {"video": _precomputed_control_url("seg")},
            "control_guidance": 2.0,
            "num_conditional_frames": 1,
            "num_first_chunk_conditional_frames": 0,
            "num_video_frames_per_chunk": 121,
        },
        "resolution": "720_16_9",
        "num_frames": 121,
        "fps": 30.0,
        "num_inference_steps": 50,
        "guidance_scale": 3.0,
        "flow_shift": 10.0,
        "seed": 0,
    },
    "transfer_precomputed_wsm": {
        "model_mode": "video2video",
        "prompt": PRECOMPUTED_PROMPTS["wsm"],
        "transfer": {
            "wsm": {"video": _precomputed_control_url("wsm")},
            "control_guidance": 3.0,
            "num_conditional_frames": 1,
            "num_first_chunk_conditional_frames": 0,
            "num_video_frames_per_chunk": 121,
        },
        "resolution": "720_16_9",
        "num_frames": 101,
        "fps": 10.0,
        "num_inference_steps": 50,
        "guidance_scale": 1.0,
        "flow_shift": 10.0,
        "seed": 0,
    },
    "transfer_derived_edge_robot": {
        "model_mode": "video2video",
        "prompt": ROBOT_PROMPT,
        "input_reference": ROBOT_VIDEO_URL,
        "transfer": {
            "edge": {"preset_edge_threshold": "medium"},
            "control_guidance": 1.5,
            "num_conditional_frames": 1,
            "num_first_chunk_conditional_frames": 0,
            "num_video_frames_per_chunk": 121,
        },
        "resolution": "720_4_3",
        "num_frames": 121,
        "fps": 30.0,
        "num_inference_steps": 50,
        "guidance_scale": 3.0,
        "flow_shift": 10.0,
        "seed": 0,
    },
    "transfer_derived_blur_robot": {
        "model_mode": "video2video",
        "prompt": ROBOT_PROMPT,
        "input_reference": ROBOT_VIDEO_URL,
        "transfer": {
            "blur": {"preset_blur_strength": "medium"},
            "control_guidance": 1.5,
            "num_conditional_frames": 1,
            "num_first_chunk_conditional_frames": 0,
            "num_video_frames_per_chunk": 121,
        },
        "resolution": "720_4_3",
        "num_frames": 121,
        "fps": 30.0,
        "num_inference_steps": 50,
        "guidance_scale": 3.0,
        "flow_shift": 10.0,
        "seed": 0,
    },
    "transfer_multi_edge_depth_seg": {
        "model_mode": "video2video",
        "prompt": PRECOMPUTED_PROMPTS[MULTI_CONTROL_FIXTURE],
        "transfer": {
            "edge": {"video": _precomputed_control_url(MULTI_CONTROL_FIXTURE)},
            "depth": {"video": _precomputed_control_url(MULTI_CONTROL_FIXTURE)},
            "seg": {"video": _precomputed_control_url(MULTI_CONTROL_FIXTURE)},
            "control_guidance": 1.5,
            "num_conditional_frames": 1,
            "num_first_chunk_conditional_frames": 0,
            "num_video_frames_per_chunk": 121,
        },
        "resolution": "720_16_9",
        "num_frames": 121,
        "fps": 30.0,
        "num_inference_steps": 50,
        "guidance_scale": 3.0,
        "flow_shift": 10.0,
        "seed": 0,
    },
}

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""DROID policy request contract and vLLM-Omni RoboLab mapping."""

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from .requests import PolicyRequest

POLICY_DROID_ACTION_CHUNK_SIZE = 32
POLICY_DROID_RAW_ACTION_DIM = 8
POLICY_DROID_IMAGE_WIDTH = 640
POLICY_DROID_IMAGE_HEIGHT = 540
POLICY_DROID_RESOLUTION = "480"
POLICY_DROID_FPS = 15.0
POLICY_DROID_STEPS = 4
POLICY_DROID_GUIDANCE_SCALE = 3.0
POLICY_DROID_FLOW_SHIFT = 5.0
DROID_MODEL_VARIANTS = frozenset({"edge-droid", "nano-droid"})

_PROFILE_OWNED_ACTION_FIELDS = {
    "raw_action_dim",
    "action_space",
    "image_size",
    "action_fps",
    "history_length",
    "use_state",
}


class PolicyDroidObservation(BaseModel):
    """Single current-state observation accepted by the API."""

    model_config = ConfigDict(extra="forbid")

    joint_position: Annotated[list[FiniteFloat], Field(min_length=7, max_length=7)] = (
        Field(alias="observation/joint_position")
    )
    gripper_position: FiniteFloat = Field(alias="observation/gripper_position")


def apply_policy_droid_contract(request: PolicyRequest, model_variant: str) -> None:
    """Apply the restricted DROID policy contract and defaults."""
    if model_variant not in DROID_MODEL_VARIANTS:
        raise ValueError(f"Unsupported DROID model variant: {model_variant!r}")
    params = request.action_params
    if params is None:
        raise ValueError(f"Selected model variant {model_variant!r} requires action_params.")
    if not request.prompt or not request.prompt.strip():
        raise ValueError(
            f"Selected model variant {model_variant!r} requires a non-empty prompt."
        )

    if request.model_mode != "policy":
        raise ValueError(
            f"Selected model variant {model_variant!r} requires model_mode='policy'."
        )
    required = {
        "domain_name": "droid_lerobot",
        "action_chunk_size": POLICY_DROID_ACTION_CHUNK_SIZE,
    }
    for field, expected in required.items():
        if getattr(params, field) != expected:
            raise ValueError(
                f"Selected model variant {model_variant!r} requires "
                f"action_params.{field}={expected!r}."
            )

    forbidden = sorted(
        field for field in _PROFILE_OWNED_ACTION_FIELDS if field in params.model_fields_set
    )
    forbidden.extend(
        field
        for field in ("fps", "num_frames", "negative_prompt")
        if field in request.model_fields_set
    )
    if forbidden:
        raise ValueError(
            f"Selected model variant {model_variant!r} supplies these fixed fields; "
            f"omit: {', '.join(forbidden)}."
        )

    observation = PolicyDroidObservation.model_validate(params.observation)
    params.raw_action_dim = POLICY_DROID_RAW_ACTION_DIM
    params.action_space = "joint_pos"
    params.image_size = POLICY_DROID_RESOLUTION
    params.action_fps = POLICY_DROID_FPS
    params.history_length = 1
    params.use_state = True
    params.observation = {
        **observation.model_dump(by_alias=True),
        "prompt": request.prompt,
    }

    defaults = {
        "num_inference_steps": POLICY_DROID_STEPS,
        "guidance_scale": POLICY_DROID_GUIDANCE_SCALE,
        "flow_shift": POLICY_DROID_FLOW_SHIFT,
    }
    for field, value in defaults.items():
        if field not in request.model_fields_set:
            setattr(request, field, value)
    request.fps = POLICY_DROID_FPS
    request.negative_prompt = None


def build_policy_droid_extra_args(request: PolicyRequest) -> dict[str, Any]:
    """Build the explicit extras consumed by pinned vLLM-Omni RoboLab."""
    assert request.action_params is not None
    return {
        **request.action_params.to_omni_extra_args(request.model_mode),
        "resolution": POLICY_DROID_RESOLUTION,
        "image_height": POLICY_DROID_IMAGE_HEIGHT,
        "image_width": POLICY_DROID_IMAGE_WIDTH,
        "conditioning_fps": POLICY_DROID_FPS,
        "action_fps": POLICY_DROID_FPS,
        "num_inference_steps": request.num_inference_steps,
        "guidance_scale": request.guidance_scale,
        "flow_shift": request.flow_shift,
        "seed": request.seed,
    }

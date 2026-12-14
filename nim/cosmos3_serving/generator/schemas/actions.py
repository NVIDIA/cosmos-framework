# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Typed robot-action controls and model-facing serialization."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .shapes import TEMPORAL_COMPRESSION_FACTOR

ACTION_DOMAIN_ID: dict[str, int] = {
    "av": 1,
    "umi": 6,
    "bridge_orig_lerobot": 7,
    "droid_lerobot": 8,
}
DEFAULT_RAW_ACTION_DIM: dict[str, int] = {
    "av": 9,
    "bridge_orig_lerobot": 10,
    "droid_lerobot": 10,
    "umi": 10,
}
ACTION_DEFAULT_STEPS = 30
ACTION_DEFAULT_GUIDANCE_SCALE = 1.0
ACTION_DEFAULT_FPS = 10.0
ActionMode = Literal["forward_dynamics", "policy", "inverse_dynamics"]


class ActionParamsBase(BaseModel):
    """Controls shared by all action modes.

    ``model_mode`` is deliberately top-level.  Each request mode selects one of
    the concrete parameter models below, so inapplicable fields are rejected by
    normal ``extra='forbid'`` validation.
    """

    model_config = ConfigDict(extra="forbid")

    domain_name: Literal[
        "av", "bridge_orig_lerobot", "droid_lerobot", "umi"
    ]
    action_chunk_size: int = Field(
        description=(
            "Number of action steps. The output frame count is always "
            "action_chunk_size + 1."
        )
    )
    raw_action_dim: int | None = None
    action_space: Literal["joint_pos", "midtrain"] = "joint_pos"
    image_size: Literal["256", "480", "704", "720"] = "480"
    action_fps: float | None = Field(default=None, ge=1.0, le=60.0)

    @field_validator("action_chunk_size", "raw_action_dim", mode="before")
    @classmethod
    def _strict_integer(cls, value: Any, info):
        if value is None and info.field_name == "raw_action_dim":
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{info.field_name} must be an integer value.")
        return value

    @field_validator("image_size", mode="before")
    @classmethod
    def _normalize_image_size(cls, value: Any) -> Any:
        return str(value) if isinstance(value, int) and not isinstance(value, bool) else value

    @field_validator("action_chunk_size")
    @classmethod
    def _valid_chunk(cls, value: int) -> int:
        if value <= 0 or value % TEMPORAL_COMPRESSION_FACTOR:
            raise ValueError(
                "action_chunk_size must be a positive multiple of "
                f"{TEMPORAL_COMPRESSION_FACTOR}."
            )
        return value

    @model_validator(mode="after")
    def _default_action_width(self):
        expected = DEFAULT_RAW_ACTION_DIM[self.domain_name]
        if self.raw_action_dim is None:
            object.__setattr__(self, "raw_action_dim", expected)
        elif self.raw_action_dim != expected:
            raise ValueError(
                f"raw_action_dim={self.raw_action_dim} does not match the "
                f"default {expected} for domain '{self.domain_name}'."
            )
        return self

    def to_omni_extra_args(self, mode: ActionMode) -> dict[str, Any]:
        values = self.model_dump(exclude_none=True)
        values["action_mode"] = mode
        values["domain_id"] = ACTION_DOMAIN_ID[self.domain_name]
        # DROID checkpoints were trained on JSON-formatted prompts.
        values["format_prompt_as_json"] = self.domain_name == "droid_lerobot"
        return values


class ForwardDynamicsParams(ActionParamsBase):
    action: list[list[float]]

    @model_validator(mode="after")
    def _validate_trajectory(self):
        assert self.raw_action_dim is not None
        if len(self.action) != self.action_chunk_size:
            raise ValueError(
                f"action has {len(self.action)} steps but "
                f"action_chunk_size={self.action_chunk_size}."
            )
        for index, row in enumerate(self.action):
            if len(row) != self.raw_action_dim:
                raise ValueError(
                    f"action row {index} has width {len(row)} but "
                    f"raw_action_dim={self.raw_action_dim}."
                )
        return self


class PolicyParams(ActionParamsBase):
    history_length: int | None = Field(default=None, ge=1)
    use_state: bool | None = None
    observation: dict[str, Any] | None = None


class InverseDynamicsParams(ActionParamsBase):
    pass


ActionParams = ForwardDynamicsParams | PolicyParams | InverseDynamicsParams


class Cosmos3ActionOutput(BaseModel):
    """Predicted action trajectory and interpretation metadata."""

    model_config = ConfigDict(extra="forbid")

    data: list[list[float]]
    shape: list[int] = Field(min_length=2, max_length=2)
    dtype: Literal["float32"] = "float32"
    raw_action_dim: int
    action_mode: Literal["policy", "inverse_dynamics"] = "policy"
    domain_id: int

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Explicit, mode-discriminated Cosmos3 Generator requests."""

import json
import math
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    ValidationInfo,
    field_validator,
    model_validator,
)

from .actions import (
    ACTION_DEFAULT_FPS,
    ACTION_DEFAULT_GUIDANCE_SCALE,
    ACTION_DEFAULT_STEPS,
    ForwardDynamicsParams,
    InverseDynamicsParams,
    PolicyParams,
)
from .shapes import (
    MAX_IMAGE_INPUT_BYTES,
    MAX_NUM_FRAMES,
    MAX_NUM_FRAMES_BY_TIER,
    MAX_VIDEO_INPUT_BYTES,
    SUPPORTED_RESOLUTIONS,
    TEMPORAL_COMPRESSION_FACTOR,
    base64_length,
    model_frame_count,
)
from .transfer import TRANSFER_DEFAULT_STEPS, TransferParams

# Covers the structured default negative prompt with margin.
PROMPT_MAX_LENGTH = 20_000
DEFAULT_NEGATIVE_PROMPT = json.dumps(
    json.loads((Path(__file__).parent / "negative_prompt.json").read_text(encoding="utf-8"))
)

ModelMode = Literal[
    "text2image",
    "text2video",
    "image2video",
    "video2video",
    "forward_dynamics",
    "policy",
    "inverse_dynamics",
]
Resolution = Literal[tuple(SUPPORTED_RESOLUTIONS)]
ImageReference = Annotated[str, Field(max_length=base64_length(MAX_IMAGE_INPUT_BYTES))]
VideoReference = Annotated[str, Field(max_length=base64_length(MAX_VIDEO_INPUT_BYTES))]


class _RequestBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_mode: ModelMode
    prompt: str | None = Field(default=None, max_length=PROMPT_MAX_LENGTH)
    negative_prompt: str | None = Field(default=None, max_length=PROMPT_MAX_LENGTH)
    seed: int | None = Field(default=None, ge=0)
    num_inference_steps: int = Field(default=35, ge=1, le=100)
    guidance_scale: float = Field(default=6.0, ge=1.0, le=7.0)
    flow_shift: float = Field(default=10.0, gt=0)
    fps: float = Field(default=24.0, ge=1.0, le=60.0)

    @field_validator("guidance_scale", "flow_shift", "fps", mode="before")
    @classmethod
    def _finite_number(cls, value: Any, info: ValidationInfo):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{info.field_name} must be a numeric value.")
        if not math.isfinite(value):
            raise ValueError(f"{info.field_name} must be finite.")
        return value

    @field_validator("seed", "num_inference_steps", mode="before")
    @classmethod
    def _strict_integer(cls, value: Any, info: ValidationInfo):
        if value is None and info.field_name == "seed":
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{info.field_name} must be an integer value.")
        return value

    @model_validator(mode="after")
    def _normalize_prompts(self):
        if self.prompt is None:
            object.__setattr__(self, "prompt", "")
        if self.negative_prompt is None:
            default = "" if self.model_mode == "text2image" else DEFAULT_NEGATIVE_PROMPT
            object.__setattr__(self, "negative_prompt", default)
        return self


def num_frames_field(maximum: int = MAX_NUM_FRAMES) -> Any:
    return Field(
        default=189,
        ge=1,
        le=maximum,
        description=(
            "Exact number of output frames. Video requests accept any integer "
            "within the mode and resolution limits."
        ),
    )


class _GenerationRequest(_RequestBase):
    resolution: Resolution = "720"
    num_frames: int = num_frames_field()

    @field_validator("num_frames", mode="before")
    @classmethod
    def _strict_frames(cls, value: Any):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("num_frames must be an integer value.")
        return value

    @model_validator(mode="after")
    def _frame_range(self):
        if self.model_mode != "text2image" and self.num_frames < 25:
            raise ValueError("num_frames must be at least 25 for video generation.")
        tier = self.resolution.split("_", 1)[0]
        maximum = MAX_NUM_FRAMES_BY_TIER[tier]
        # Multiview checkpoints are trained for longer clips than the tier caps.
        if getattr(self, "multiview", None) is None and self.num_frames > maximum:
            raise ValueError(
                f"num_frames={self.num_frames} exceeds the maximum of {maximum} "
                f"for resolution tier '{tier}'."
            )
        return self


class _TextRequest(_GenerationRequest):
    prompt: str = Field(max_length=PROMPT_MAX_LENGTH)

    @field_validator("prompt")
    @classmethod
    def _prompt_required(cls, value: str, info: ValidationInfo):
        if not value.strip():
            raise ValueError(f"prompt must be non-empty for {info.data['model_mode']}.")
        return value


class TextToImageRequest(_TextRequest):
    model_mode: Literal["text2image"]
    resolution: Resolution = "720_1_1"
    num_frames: Literal[1] = 1
    num_inference_steps: int = Field(default=50, ge=1, le=100)
    guidance_scale: float = Field(default=4.0, ge=1.0, le=7.0)
    flow_shift: float = Field(default=3.0, gt=0)


class TextToVideoRequest(_TextRequest):
    model_mode: Literal["text2video"]


class ImageToVideoRequest(_GenerationRequest):
    model_mode: Literal["image2video"]
    input_reference: ImageReference

    @field_validator("input_reference")
    @classmethod
    def _nonempty_image(cls, value: str):
        if not value.strip():
            raise ValueError("input_reference must contain an image.")
        return value.strip()


class VideoToVideoRequest(_GenerationRequest):
    model_mode: Literal["video2video"]
    input_reference: VideoReference | None = None
    condition_frame_indexes_vision: list[int] | None = None
    condition_video_keep: Literal["first", "last"] | None = None
    transfer: TransferParams | None = None

    @field_validator("input_reference")
    @classmethod
    def _normalize_video(cls, value: str | None):
        value = value.strip() if value is not None else None
        return value or None

    @field_validator("condition_frame_indexes_vision", mode="before")
    @classmethod
    def _strict_indexes(cls, value: Any):
        if value is None:
            return None
        if not isinstance(value, list) or any(
            isinstance(index, bool) or not isinstance(index, int) for index in value
        ):
            raise ValueError("condition_frame_indexes_vision must contain integers.")
        return value

    @model_validator(mode="after")
    def _video_contract(self):
        if self.transfer is None:
            return self._conditioning_contract()
        return self._transfer_contract()

    def _conditioning_contract(self):
        if self.input_reference is None:
            raise ValueError("video2video requires input_reference.")
        indexes = (
            [0, 1]
            if self.condition_frame_indexes_vision is None
            else sorted(set(self.condition_frame_indexes_vision))
        )
        if not indexes or indexes[0] < 0:
            raise ValueError("condition_frame_indexes_vision requires non-negative indexes.")
        latent_frames = (model_frame_count(self.num_frames) - 1) // TEMPORAL_COMPRESSION_FACTOR + 1
        if indexes[-1] >= latent_frames:
            raise ValueError(
                "condition_frame_indexes_vision contains an index outside "
                "the requested output latent-frame range."
            )
        self.condition_frame_indexes_vision = indexes
        self.condition_video_keep = self.condition_video_keep or "first"
        return self

    def _transfer_contract(self):
        transfer = self.transfer
        if self.condition_frame_indexes_vision is not None or self.condition_video_keep is not None:
            raise ValueError("V2V conditioning indexes cannot be used with transfer.")
        if transfer.derives_controls and self.input_reference is None:
            raise ValueError("Derived transfer edge/blur requires input_reference.")

        defaults = transfer.sampling_defaults
        for field in ("num_frames", "fps", "guidance_scale", "flow_shift"):
            if field not in self.model_fields_set:
                setattr(self, field, defaults[field])
        if "num_inference_steps" not in self.model_fields_set:
            self.num_inference_steps = TRANSFER_DEFAULT_STEPS
        if transfer.control_guidance is None:
            transfer.control_guidance = defaults["control_guidance"]
        if "num_video_frames_per_chunk" not in transfer.model_fields_set:
            transfer.num_video_frames_per_chunk = defaults["num_video_frames_per_chunk"]

        chunk = transfer.num_video_frames_per_chunk
        if transfer.num_conditional_frames >= chunk:
            raise ValueError("transfer.num_conditional_frames must be smaller than chunk size.")
        first = transfer.num_first_chunk_conditional_frames
        if first > chunk or first > self.num_frames:
            raise ValueError("transfer.num_first_chunk_conditional_frames exceeds the request.")
        if first and self.input_reference is None:
            raise ValueError(
                "transfer.num_first_chunk_conditional_frames > 0 requires input_reference."
            )
        return self


class _ActionRequest(_RequestBase):
    num_inference_steps: int = Field(default=ACTION_DEFAULT_STEPS, ge=1, le=100)
    guidance_scale: float = Field(default=ACTION_DEFAULT_GUIDANCE_SCALE, ge=1.0, le=7.0)
    fps: float = Field(default=ACTION_DEFAULT_FPS, ge=1.0, le=60.0)

    @field_validator("input_reference", check_fields=False)
    @classmethod
    def _normalize_action_reference(cls, value: str):
        value = value.strip()
        if not value:
            raise ValueError("input_reference must contain conditioning media.")
        return value

    @property
    def num_frames(self) -> int:
        return self.action_params.action_chunk_size + 1


class ForwardDynamicsRequest(_ActionRequest):
    model_mode: Literal["forward_dynamics"]
    input_reference: ImageReference
    action_params: ForwardDynamicsParams


class PolicyRequest(_ActionRequest):
    model_mode: Literal["policy"]
    input_reference: ImageReference
    action_params: PolicyParams


class InverseDynamicsRequest(_ActionRequest):
    model_mode: Literal["inverse_dynamics"]
    input_reference: VideoReference
    action_params: InverseDynamicsParams


GeneratorRequest = Annotated[
    TextToImageRequest
    | TextToVideoRequest
    | ImageToVideoRequest
    | VideoToVideoRequest
    | ForwardDynamicsRequest
    | PolicyRequest
    | InverseDynamicsRequest,
    Field(discriminator="model_mode"),
]


class Cosmos3Request(RootModel[GeneratorRequest]):
    """Unwrapped discriminated request union accepted by ``POST /v1/infer``."""

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Cosmos3 Multiview-AV request and response contracts."""

import json
import logging
from typing import Annotated, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from .requests import (
    PROMPT_MAX_LENGTH,
    Cosmos3Request,
    ImageReference,
    VideoReference,
    _GenerationRequest,
)
from .responses import Cosmos3Response
from .shapes import MAX_LIDAR_INPUT_BYTES, SUPPORTED_RESOLUTIONS, base64_length

logger = logging.getLogger(__name__)

# A bare tier lets vLLM-Omni pick the aspect ratio from the first WSM control;
# a "<tier>_<w>_<h>" key pins it.
MULTIVIEW_DEFAULT_RESOLUTION = "480"
MULTIVIEW_ALLOWED_RESOLUTIONS = tuple(
    key for key in SUPPORTED_RESOLUTIONS if key.split("_", 1)[0] in {"480", "720"}
)
MultiviewResolution = Literal[MULTIVIEW_ALLOWED_RESOLUTIONS]
MULTIVIEW_DEFAULT_NUM_FRAMES = 201
# Minimum matches vLLM-Omni; the maximum also caps transfer media decode.
MULTIVIEW_MIN_NUM_FRAMES = 2
MULTIVIEW_RECOMMENDED_MIN_NUM_FRAMES = 24
# Above the base request field's cap, which the multiview models override.
MULTIVIEW_MAX_NUM_FRAMES = 401
# Fixed camera rate, not a request field: the Auto checkpoint is trained and
# conditioned on 30 FPS only. LiDAR keeps its own 10 Hz clock.
MULTIVIEW_DEFAULT_FPS = 30.0
# The only accepted step count.
MULTIVIEW_DEFAULT_STEPS = 35
# Follows the Imaginaire4 720p297f-transfer sampler recipe; the checkpoint default is 6.0.
# Explicit values are accepted within the base request bounds.
MULTIVIEW_DEFAULT_GUIDANCE_SCALE = 1.5
MULTIVIEW_DEFAULT_FLOW_SHIFT = 10.0

MultiviewCameraKey = Literal[
    "camera_front_wide_120fov",
    "camera_cross_right_120fov",
    "camera_rear_right_70fov",
    "camera_rear_tele_30fov",
    "camera_rear_left_70fov",
    "camera_cross_left_120fov",
    "camera_front_tele_30fov",
    "camera_front_fisheye_200fov",
    "camera_left_fisheye_200fov",
    "camera_right_fisheye_200fov",
    "camera_rear_fisheye_200fov",
]
MULTIVIEW_CAMERA_KEYS: tuple[str, ...] = get_args(MultiviewCameraKey)
LidarReference = Annotated[str, Field(max_length=base64_length(MAX_LIDAR_INPUT_BYTES))]

MultiviewControlModality = Literal["wsm"]
MultiviewOutputModality = Literal["camera", "camera_lidar"]

(MULTIVIEW_CONTROL_MODALITY,) = get_args(MultiviewControlModality)
MULTIVIEW_OUTPUT_MODALITIES: tuple[str, ...] = get_args(MultiviewOutputModality)


class MultiviewLidarParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    control: LidarReference = Field(
        description=(
            "Numeric LiDAR control sweeps as a base64 safetensors file holding one F32 "
            "tensor 'frames' of shape [3, sweeps, 128, 1800]: range in metres (>= 0), "
            "intensity in [0, 1], and validity in [0, 1] (>= 0.5 is valid), all finite. It needs "
            "at least round(num_frames * 10 / fps) sweeps at 10 Hz, with num_frames rounded up to "
            "4k+1; only those leading sweeps are read."
        )
    )

    condition: LidarReference | None = Field(
        default=None,
        description="Measured LiDAR sweeps in the control's format; the prefix conditions generation.",
    )
    num_conditional_sweeps: Annotated[int, Field(strict=True, ge=1)] | None = Field(
        default=None,
        description=(
            "Measured sweeps taken from condition (default 1); must be fewer than the "
            "request's LiDAR sweeps so at least one is generated."
        ),
    )

    @model_validator(mode="after")
    def _conditioning_contract(self):
        if self.num_conditional_sweeps is not None and self.condition is None:
            raise ValueError("multiview.lidar.num_conditional_sweeps requires condition.")
        return self

    @field_validator("control", "condition")
    @classmethod
    def _nonempty_control(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("multiview.lidar media must be non-empty.")
        return value


# Match upstream 576cc027c caption admission before staging media.
def validate_camera_caption(caption: str) -> None:
    """Inline captions are raw dataset text; the runtime owns camera labels and framing."""
    if not isinstance(caption, str):
        raise ValueError("Camera prompt must be a string.")
    reserved = (
        "camera_view",
        "the video is captured from",
        "follow the wsm",
        "follow the lidar",
        "control video precisely:",
        "this multiview driving sequence contains",
        "<|",
        "<camera",
        "the video has a resolution",
        "the video is of resolution",
        "the video has a duration",
        "this video is of",
        "seconds long and is of",
    )
    lowered = caption.lower()
    try:
        payload = json.loads(caption)
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        raise ValueError(
            "JSON-object camera prompts are not supported; supply plain text without runtime camera labels or metadata."
        )
    found = next((part for part in reserved if part in lowered), None) or next(
        (key for key in MULTIVIEW_CAMERA_KEYS if key in caption), None
    )
    if found is not None:
        raise ValueError(
            "Camera prompt must not contain runtime camera labels, metadata templates, or control "
            f"emphasis; found {found!r}."
        )


class MultiviewView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    camera_key: MultiviewCameraKey
    control: VideoReference
    vision: ImageReference | VideoReference | None = None
    prompt: Annotated[str, Field(min_length=1, max_length=20_000)] = Field(
        description="Required plain-text per-camera caption; no shared prompt fallback.",
    )

    @field_validator("prompt")
    @classmethod
    def _nonempty_caption(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Each camera requires a non-empty prompt.")
        validate_camera_caption(value)
        return value

    @field_validator("control", "vision")
    @classmethod
    def _nonempty_media(cls, value: str | None):
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("multiview media fields must be non-empty.")
        return value


class MultiviewParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    views: Annotated[list[MultiviewView], Field(min_length=1, max_length=11)]
    per_view_negative_prompt: Annotated[str, Field(max_length=20_000)]
    control_modality: MultiviewControlModality = Field(
        default=MULTIVIEW_CONTROL_MODALITY,
        description="Per-camera conditioning modality; only world scenario maps are accepted.",
    )
    output_modality: MultiviewOutputModality = Field(
        default="camera",
        description="Generated modalities: cameras alone, or cameras jointly with numeric LiDAR.",
    )
    lidar: MultiviewLidarParams | None = None

    @model_validator(mode="after")
    def _output_modality_contract(self):
        # Joint generation is a single denoising layout: the model needs the
        # LiDAR control to produce a LiDAR target alongside the cameras.
        if self.output_modality == "camera_lidar" and self.lidar is None:
            raise ValueError(
                "multiview output_modality 'camera_lidar' requires multiview.lidar.control."
            )
        if self.output_modality == "camera" and self.lidar is not None:
            raise ValueError(
                "multiview.lidar is accepted only with output_modality 'camera_lidar'."
            )
        return self

    @field_validator("views")
    @classmethod
    def _unique_cameras(cls, value: list[MultiviewView]):
        cameras = [view.camera_key for view in value]
        if len(set(cameras)) != len(cameras):
            raise ValueError("multiview.views camera_key values must be unique.")
        return value


def validate_multiview_request(request) -> None:
    """Multiview checks the field schema cannot express."""
    if "prompt" in request.model_fields_set:
        raise ValueError("Multiview rejects prompt; supply a caption in every multiview.views[].prompt.")
    if "negative_prompt" in request.model_fields_set:
        raise ValueError("Multiview rejects negative_prompt; supply multiview.per_view_negative_prompt explicitly.")
    n = request.num_frames
    if n < MULTIVIEW_RECOMMENDED_MIN_NUM_FRAMES:
        logger.warning(
            "num_frames=%d is below the recommended minimum of %d; quality may be degraded.",
            n,
            MULTIVIEW_RECOMMENDED_MIN_NUM_FRAMES,
        )
    if (n - 1) % 4:
        # Omni rounds to 4k+1 and the serving adapter trims each camera to the public count.
        generated = 4 * -(-(n - 1) // 4) + 1
        logger.warning(
            "num_frames=%d is not 4k+1; generating %d frames per camera and trimming to %d.",
            n,
            generated,
            n,
        )
    object.__setattr__(request, "negative_prompt", "")


class MultiviewCameraVideo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    camera_key: MultiviewCameraKey
    b64_video: str = Field(
        description="Generated per-camera MP4 video, encoded in base64."
    )


class MultiviewLidarOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    b64_frames: str = Field(
        description="Generated LiDAR range image as a base64 safetensors file with a 'frames' tensor."
    )
    fps: float = Field(gt=0)
    num_frames: int = Field(ge=1)
    shape: list[int] = Field(min_length=4, max_length=5)
    channels: list[str] = Field(min_length=1)
    units: list[str] = Field(min_length=1)
    apply_validity_mask: bool
    validity_threshold: float


class MultiviewOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    videos: list[MultiviewCameraVideo] = Field(min_length=1, max_length=11)
    camera_order: list[MultiviewCameraKey] = Field(min_length=1, max_length=11)
    frames_per_view: int = Field(ge=1)
    fps: float = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    lidar: MultiviewLidarOutput | None = Field(
        default=None,
        description="Present only for joint camera + LiDAR requests.",
    )

    @model_validator(mode="after")
    def _camera_order_matches_videos(self):
        video_order = [video.camera_key for video in self.videos]
        if len(set(self.camera_order)) != len(self.camera_order):
            raise ValueError("multiview camera_order values must be unique.")
        if self.camera_order != video_order:
            raise ValueError(
                "multiview camera_order must match videos[].camera_key order."
            )
        return self


class _MultiviewGenerationRequest(_GenerationRequest):
    """Generation request without the fps field; multiview always runs at 30 FPS."""

    # Declared only so validate_multiview_request() can reject them by name; hidden like fps.
    prompt: SkipJsonSchema[str | None] = Field(default=None, max_length=PROMPT_MAX_LENGTH)
    negative_prompt: SkipJsonSchema[str | None] = Field(default=None, max_length=PROMPT_MAX_LENGTH)
    resolution: MultiviewResolution = Field(
        default=MULTIVIEW_DEFAULT_RESOLUTION,
        description=(
            "Output resolution key. A bare tier takes the aspect ratio of the "
            "first WSM control; '<tier>_<w>_<h>' pins it."
        ),
    )
    num_frames: int = Field(
        default=MULTIVIEW_DEFAULT_NUM_FRAMES,
        ge=MULTIVIEW_MIN_NUM_FRAMES,
        le=MULTIVIEW_MAX_NUM_FRAMES,
        description="Exact number of output frames per camera; at least 24 is recommended.",
    )
    num_inference_steps: Literal[MULTIVIEW_DEFAULT_STEPS] = MULTIVIEW_DEFAULT_STEPS
    guidance_scale: float = Field(default=MULTIVIEW_DEFAULT_GUIDANCE_SCALE, ge=1.0, le=7.0)
    flow_shift: float = Field(default=MULTIVIEW_DEFAULT_FLOW_SHIFT, gt=0)
    fps: SkipJsonSchema[float] = MULTIVIEW_DEFAULT_FPS
    multiview: MultiviewParams

    # Replaces the base validator of the same name: the field bounds are the only frame bounds.
    @model_validator(mode="after")
    def _frame_range(self):
        return self

    @model_validator(mode="before")
    @classmethod
    def _reject_fps(cls, data: Any) -> Any:
        if isinstance(data, dict) and "fps" in data:
            raise ValueError(
                f"Cosmos3 multiview runs at a fixed {MULTIVIEW_DEFAULT_FPS:g} FPS; remove fps from the request."
            )
        return data


# The multiview variant swaps in these models so other variants keep the base API.
class MultiviewTextToVideoRequest(_MultiviewGenerationRequest):
    model_mode: Literal["text2video"]

    @model_validator(mode="after")
    def _multiview_t2v_contract(self):
        validate_multiview_request(self)
        if any(view.vision is not None for view in self.multiview.views):
            raise ValueError("text2video multiview requests do not accept vision inputs.")
        return self


class MultiviewImageToVideoRequest(_MultiviewGenerationRequest):
    model_mode: Literal["image2video"]
    # Declared only so _i2v_contract can reject it by name; hidden from the schema.
    input_reference: SkipJsonSchema[ImageReference | None] = None

    @model_validator(mode="after")
    def _i2v_contract(self):
        validate_multiview_request(self)
        if self.input_reference is not None:
            raise ValueError("multiview image2video does not accept top-level input_reference.")
        if any(view.vision is None for view in self.multiview.views):
            raise ValueError("image2video multiview requires vision for every view.")
        return self


MultiviewGeneratorRequest = Annotated[
    MultiviewTextToVideoRequest | MultiviewImageToVideoRequest,
    Field(discriminator="model_mode"),
]


# Served by the multiview variant; the docstring is the public schema description.
class MultiviewCosmos3Request(Cosmos3Request):
    """Unwrapped discriminated request union accepted by ``POST /v1/infer``."""

    root: MultiviewGeneratorRequest


# Adds per-camera output; the docstring is the public schema description.
class MultiviewCosmos3Response(Cosmos3Response):
    """Response model for Cosmos3 image or video generation."""

    model_config = ConfigDict(
        json_schema_extra={
            "oneOf": [
                {
                    "required": ["b64_video"],
                    "properties": {
                        "b64_video": {"type": "string"},
                        "b64_image": {"type": "null"},
                        "multiview": {"type": "null"},
                    },
                },
                {
                    "required": ["b64_image"],
                    "properties": {
                        "b64_image": {"type": "string"},
                        "b64_video": {"type": "null"},
                        "action": {"type": "null"},
                        "multiview": {"type": "null"},
                    },
                },
                {
                    "required": ["action"],
                    "properties": {
                        "b64_image": {"type": "null"},
                        "b64_video": {"type": "null"},
                        "action": {"type": "object"},
                        "multiview": {"type": "null"},
                    },
                },
                {
                    "required": ["multiview"],
                    "properties": {
                        "b64_image": {"type": "null"},
                        "b64_video": {"type": "null"},
                        "action": {"type": "null"},
                        "multiview": {"type": "object"},
                    },
                },
            ]
        },
    )

    multiview: MultiviewOutput | None = Field(
        default=None,
        description="Per-camera videos and metadata for Multiview-AV requests.",
    )

    # Replaces the base validator of the same name.
    @model_validator(mode="after")
    def _validate_output_modality(self):
        has_video = self.b64_video is not None
        has_image = self.b64_image is not None
        has_multiview = self.multiview is not None
        if has_video and has_image:
            raise ValueError(
                "At most one of 'b64_video' or 'b64_image' may be provided."
            )
        if has_image and self.action is not None:
            raise ValueError("'action' is only valid with a video response.")
        if has_multiview and (has_video or has_image or self.action is not None):
            raise ValueError(
                "'multiview' cannot be combined with b64_video, b64_image, or action."
            )
        if not has_video and not has_image and self.action is None and not has_multiview:
            raise ValueError(
                "A response requires one of b64_video, b64_image, action, or multiview."
            )
        return self


def generator_api_models(
    model_variant: str,
) -> tuple[type[Cosmos3Request], type[Cosmos3Response]]:
    """Return the ``/v1/infer`` request and response models for a variant."""
    if model_variant == "multiview":
        return MultiviewCosmos3Request, MultiviewCosmos3Response
    return Cosmos3Request, Cosmos3Response

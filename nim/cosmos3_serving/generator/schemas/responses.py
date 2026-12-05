# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Cosmos3 API response models."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .actions import Cosmos3ActionOutput


class Cosmos3Response(BaseModel):
    """Response model for Cosmos3 image or video generation."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "oneOf": [
                {
                    "required": ["b64_video"],
                    "properties": {
                        "b64_video": {"type": "string"},
                        "b64_image": {"type": "null"},
                    },
                },
                {
                    "required": ["b64_image"],
                    "properties": {
                        "b64_image": {"type": "string"},
                        "b64_video": {"type": "null"},
                        "action": {"type": "null"},
                    },
                },
                {
                    "required": ["action"],
                    "properties": {
                        "b64_image": {"type": "null"},
                        "b64_video": {"type": "null"},
                        "action": {"type": "object"},
                    },
                },
            ]
        },
    )

    b64_video: str | None = Field(
        default=None,
        description="The generated video as MP4, encoded in base64.",
    )
    b64_image: str | None = Field(
        default=None,
        description="The generated image as JPEG, encoded in base64.",
    )
    action: Cosmos3ActionOutput | None = Field(
        default=None,
        description=(
            "The predicted action trajectory and interpretation metadata for "
            "'policy' and 'inverse_dynamics' action requests. Dedicated "
            "action-only policy profiles return this with both media fields "
            "set to None. None for "
            "text-to-image, forward_dynamics, and ordinary video-generation "
            "responses."
        ),
    )

    @model_validator(mode="after")
    def _validate_output_modality(self):
        has_video = self.b64_video is not None
        has_image = self.b64_image is not None
        if has_video and has_image:
            raise ValueError(
                "At most one of 'b64_video' or 'b64_image' may be provided."
            )
        if has_image and self.action is not None:
            raise ValueError("'action' is only valid with a video response.")
        if not has_video and not has_image and self.action is None:
            raise ValueError("An action-only response requires a non-null 'action'.")
        return self

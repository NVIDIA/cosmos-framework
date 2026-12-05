# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Typed spatial-control Transfer inputs."""

import math
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)

TRANSFER_HINT_KEYS: tuple[str, ...] = ("edge", "blur", "depth", "seg", "wsm")
TRANSFER_DEFAULT_STEPS = 50
# Sampling defaults for requests that leave them unset, by enabled hints:
# segmentation alone, world-scenario map alone, or any other combination.
_EDGE_DEFAULTS: dict[str, Any] = {
    "num_frames": 121,
    "fps": 30.0,
    "guidance_scale": 3.0,
    "flow_shift": 10.0,
    "control_guidance": 1.5,
    "num_video_frames_per_chunk": 93,
}
TRANSFER_DEFAULTS: dict[str, dict[str, Any]] = {
    "edge": _EDGE_DEFAULTS,
    "seg": {**_EDGE_DEFAULTS, "control_guidance": 2.0},
    "wsm": {
        **_EDGE_DEFAULTS,
        "num_frames": 101,
        "fps": 10.0,
        "guidance_scale": 1.0,
        "control_guidance": 3.0,
        "num_video_frames_per_chunk": 101,
    },
}

TransferVideo = Annotated[
    str,
    Field(
        max_length=100_000_000,
        description="Base64, data URL, or public HTTP(S) control video.",
    ),
]


class _TransferVideoBase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    video: TransferVideo | None = None
    control_weight: float = Field(
        default=1.0,
        ge=0.0,
        allow_inf_nan=False,
        description="Relative control weight, normalized across enabled hints; their sum must be positive.",
    )

    @field_validator("video")
    @classmethod
    def _normalize_video(cls, value: str | None) -> str | None:
        value = value.strip() if value is not None else None
        return value or None


class EdgeTransferCondition(_TransferVideoBase):
    preset_edge_threshold: Literal[
        "very_low", "low", "medium", "high", "very_high"
    ] | None = None

    @model_validator(mode="after")
    def _exclusive_source(self):
        if self.video is not None and "preset_edge_threshold" in self.model_fields_set:
            raise ValueError(
                "transfer.edge cannot combine video with preset_edge_threshold."
            )
        return self


class BlurTransferCondition(_TransferVideoBase):
    preset_blur_strength: Literal[
        "none", "very_low", "low", "medium", "high", "very_high"
    ] | None = None

    @model_validator(mode="after")
    def _exclusive_source(self):
        if self.video is not None and "preset_blur_strength" in self.model_fields_set:
            raise ValueError(
                "transfer.blur cannot combine video with preset_blur_strength."
            )
        return self


class ProvidedTransferCondition(_TransferVideoBase):
    video: TransferVideo

    @field_validator("video")
    @classmethod
    def _require_video(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A non-empty transfer control video is required.")
        return value.strip()


class TransferParams(BaseModel):
    """Spatial controls; top-level source media remains ``input_reference``."""

    model_config = ConfigDict(extra="forbid")

    edge: StrictBool | EdgeTransferCondition | None = None
    blur: StrictBool | BlurTransferCondition | None = None
    depth: ProvidedTransferCondition | None = None
    seg: ProvidedTransferCondition | None = None
    wsm: ProvidedTransferCondition | None = None
    control_guidance: float | None = Field(default=None, ge=0.0, le=10.0)
    num_video_frames_per_chunk: int = Field(default=93, ge=1)
    num_conditional_frames: int = Field(default=1, ge=0)
    num_first_chunk_conditional_frames: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_hints(self):
        if self.edge is False:
            self.edge = None
        if self.blur is False:
            self.blur = None
        if not self.enabled_hints:
            raise ValueError("transfer must enable at least one control hint.")
        total_weight = sum(
            1.0 if (condition := getattr(self, key)) is True else condition.control_weight
            for key in self.enabled_hints
        )
        if not math.isfinite(total_weight) or total_weight <= 0.0:
            raise ValueError("transfer control weights must have a finite positive sum.")
        return self

    @property
    def enabled_hints(self) -> tuple[str, ...]:
        return tuple(key for key in TRANSFER_HINT_KEYS if getattr(self, key) is not None)

    @property
    def sampling_defaults(self) -> dict[str, Any]:
        hints = self.enabled_hints
        return TRANSFER_DEFAULTS[hints[0] if hints in {("seg",), ("wsm",)} else "edge"]

    @property
    def derives_controls(self) -> bool:
        """Whether edge or blur controls are computed from the source video."""
        return any(
            condition is True or condition is not None and condition.video is None
            for condition in (self.edge, self.blur)
        )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Explicit boundary adaptation for Cosmos3 LR-to-HR inference requests."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

ResolutionAdapterPolicy = Literal["cost_first", "quality_first"]
ResolutionAdapterRoute = Literal["exact", "cost_first", "quality_first"]
ResolutionAdapterMethod = Literal["none", "resize"]


class ResolutionCapabilityLike(Protocol):
    """Structural type needed to inspect a checkpoint's declared SR pairs."""

    modality: str
    hr_resolution: str
    num_frames: int
    lr_resolution: str


@dataclass(frozen=True, slots=True)
class ResolutionAdapterOperation:
    """One explicit spatial conversion performed outside the model."""

    stage: Literal["input", "output"]
    method: ResolutionAdapterMethod
    source_size: tuple[int, int]
    target_size: tuple[int, int]


@dataclass(frozen=True, slots=True)
class ResolutionAdapterPlan:
    """Selected checkpoint pair and its explicit boundary conversions.

    ``model_input_size`` and ``model_output_size`` are the declared LR and HR canvases. The content
    sizes are the top-left regions the request occupies in them; the rest of each canvas is the
    bottom/right padding of its bucket (e.g. 1920x1080 of the 1920x1088 1080p 16:9 canvas).
    """

    policy: ResolutionAdapterPolicy
    route: ResolutionAdapterRoute
    requested_input_size: tuple[int, int]
    requested_output_size: tuple[int, int]
    capability_lr_resolution: str
    capability_hr_resolution: str
    capability_aspect_ratio: str
    model_input_size: tuple[int, int]
    model_output_size: tuple[int, int]
    model_input_content_size: tuple[int, int]
    model_output_content_size: tuple[int, int]
    input_operation: ResolutionAdapterOperation
    output_operation: ResolutionAdapterOperation


def fit_super_resolution_content_size(source_size: tuple[int, int], bucket_size: tuple[int, int]) -> tuple[int, int]:
    """Return the aspect-preserving width and height that fit ``source_size`` inside ``bucket_size``.

    Uses the rounding of the training ``ResizeLargestSideAspectPreserving`` stage, so supplied LR
    content occupies the same top-left region of its bucket as training LR does.
    """
    source_width, source_height = source_size
    bucket_width, bucket_height = bucket_size
    scale = min(bucket_width / source_width, bucket_height / source_height)
    return int(scale * source_width + 0.5), int(scale * source_height + 0.5)


def scale_super_resolution_content_size(
    lr_content_size: tuple[int, int],
    lr_bucket_size: tuple[int, int],
    hr_bucket_size: tuple[int, int],
) -> tuple[int, int]:
    """Return the HR region generated from ``lr_content_size``, scaled from the LR bucket to the HR bucket."""
    return (
        round(lr_content_size[0] * hr_bucket_size[0] / lr_bucket_size[0]),
        round(lr_content_size[1] * hr_bucket_size[1] / lr_bucket_size[1]),
    )


def _orientation(size: tuple[int, int]) -> Literal["landscape", "portrait", "square"]:
    width, height = size
    if width > height:
        return "landscape"
    if width < height:
        return "portrait"
    return "square"


def _validate_size(size: tuple[int, int], *, name: str) -> None:
    if len(size) != 2 or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in size):
        raise ValueError(f"{name} must contain two positive integer dimensions, got {size!r}.")


def _same_aspect_ratio(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return left[0] * right[1] == right[0] * left[1]


def _operation(
    *,
    stage: Literal["input", "output"],
    source_size: tuple[int, int],
    target_size: tuple[int, int],
) -> ResolutionAdapterOperation:
    if not _same_aspect_ratio(source_size, target_size):
        raise ValueError(f"Resolution adaptation cannot change aspect ratio from {source_size} to {target_size}.")
    if source_size == target_size:
        method: ResolutionAdapterMethod = "none"
    else:
        method = "resize"
    return ResolutionAdapterOperation(
        stage=stage,
        method=method,
        source_size=source_size,
        target_size=target_size,
    )


def build_resolution_adapter_plan(
    *,
    policy: ResolutionAdapterPolicy,
    capabilities: Sequence[ResolutionCapabilityLike],
    resolution_sizes: Mapping[str, Mapping[str, tuple[int, int]]],
    modality: str,
    num_frames: int,
    aspect_ratio: str,
    requested_input_size: tuple[int, int],
    requested_output_size: tuple[int, int],
) -> ResolutionAdapterPlan:
    """Map an unsupported boundary request onto one declared LR-to-HR pair.

    The returned plan never changes the model contract. It selects one exact
    capability and records any spatial conversion needed before or after that
    model invocation.
    """

    if policy not in ("cost_first", "quality_first"):
        raise ValueError(f"Unsupported resolution-adapter policy {policy!r}.")
    _validate_size(requested_input_size, name="requested_input_size")
    _validate_size(requested_output_size, name="requested_output_size")
    if num_frames > 1 and any(dimension % 2 for dimension in requested_output_size):
        raise ValueError(
            "Video resolution-adapter output dimensions must both be even so the encoded file preserves the "
            f"requested size exactly, got {requested_output_size}."
        )
    input_orientation = _orientation(requested_input_size)
    output_orientation = _orientation(requested_output_size)
    if input_orientation != output_orientation:
        raise ValueError(
            "Resolution adaptation does not rotate or transpose media: "
            f"input is {input_orientation} and output is {output_orientation}."
        )
    if not _same_aspect_ratio(requested_input_size, requested_output_size):
        raise ValueError(
            "Resolution adaptation requires matching input and output aspect ratios: "
            f"got {requested_input_size} and {requested_output_size}."
        )

    # (capability, LR canvas, HR canvas, LR content, HR content)
    candidates: list[
        tuple[ResolutionCapabilityLike, tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]
    ] = []
    for capability in capabilities:
        if capability.modality != modality or capability.num_frames != num_frames:
            continue
        lr_sizes = resolution_sizes.get(capability.lr_resolution)
        hr_sizes = resolution_sizes.get(capability.hr_resolution)
        if lr_sizes is None or hr_sizes is None or aspect_ratio not in lr_sizes or aspect_ratio not in hr_sizes:
            continue
        model_input_size = lr_sizes[aspect_ratio]
        model_output_size = hr_sizes[aspect_ratio]
        # Buckets are padded to VAE-aligned canvases, so match the request against the content region it
        # occupies, as inference fits and pads the LR and crops the HR without an adapter.
        input_content_size = fit_super_resolution_content_size(requested_input_size, model_input_size)
        output_content_size = scale_super_resolution_content_size(
            input_content_size, model_input_size, model_output_size
        )
        if not _same_aspect_ratio(input_content_size, requested_input_size):
            continue
        if not _same_aspect_ratio(output_content_size, requested_output_size):
            continue
        # Postprocessing may retain or reduce spatial detail, but must never
        # manufacture a larger final output than the model generated.
        if output_content_size[0] < requested_output_size[0] or output_content_size[1] < requested_output_size[1]:
            continue
        candidates.append((capability, model_input_size, model_output_size, input_content_size, output_content_size))

    exact = [
        candidate
        for candidate in candidates
        if candidate[3] == requested_input_size and candidate[4] == requested_output_size
    ]
    if exact:
        eligible = exact
        route: ResolutionAdapterRoute = "exact"
    elif policy == "quality_first":
        # Preserve every source pixel and choose the smallest declared HR
        # content that can be safely down-resized to the request.
        eligible = [candidate for candidate in candidates if candidate[3] == requested_input_size]
        route = "quality_first"
    else:
        # Cost-first may down-resize the source before SR, but must not upscale
        # it into a higher-information LR input.
        eligible = [
            candidate
            for candidate in candidates
            if candidate[3][0] <= requested_input_size[0] and candidate[3][1] <= requested_input_size[1]
        ]
        route = "cost_first"

    if not eligible:
        declared_pairs = sorted(
            (
                capability.lr_resolution,
                capability.hr_resolution,
                input_content_size,
                output_content_size,
            )
            for capability, _, _, input_content_size, output_content_size in candidates
        )
        raise ValueError(
            f"No {policy!r} resolution-adapter route can map {requested_input_size} to "
            f"{requested_output_size} for {modality} with {num_frames} frame(s), aspect ratio "
            f"{aspect_ratio!r}. Eligible declared pairs before policy filtering: {declared_pairs}."
        )

    if exact or policy == "quality_first":
        selected = min(
            eligible,
            key=lambda item: (
                item[4][0] * item[4][1],
                item[0].hr_resolution,
                item[0].lr_resolution or "",
            ),
        )
    else:
        selected = min(
            eligible,
            key=lambda item: (
                item[4][0] * item[4][1],
                item[3][0] * item[3][1],
                item[0].hr_resolution,
                item[0].lr_resolution or "",
            ),
        )

    capability, model_input_size, model_output_size, input_content_size, output_content_size = selected
    return ResolutionAdapterPlan(
        policy=policy,
        route=route,
        requested_input_size=requested_input_size,
        requested_output_size=requested_output_size,
        capability_lr_resolution=capability.lr_resolution,
        capability_hr_resolution=capability.hr_resolution,
        capability_aspect_ratio=aspect_ratio,
        model_input_size=model_input_size,
        model_output_size=model_output_size,
        model_input_content_size=input_content_size,
        model_output_content_size=output_content_size,
        input_operation=_operation(
            stage="input",
            source_size=requested_input_size,
            target_size=input_content_size,
        ),
        output_operation=_operation(
            stage="output",
            source_size=output_content_size,
            target_size=requested_output_size,
        ),
    )

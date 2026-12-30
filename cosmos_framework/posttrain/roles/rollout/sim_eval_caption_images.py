# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Caption request images without training, model-download or launcher dependencies.

Preserves JPEG encoding and resize behavior for Qwen3.5 image inputs.
The external VLM client only needs the image budget settings.
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from typing import Any

from PIL import Image

MAX_IMAGE_PIXELS = 16_777_216


@dataclass(frozen=True)
class CaptionImageConfig:
    """Image budget used by the existing simulation caption requests."""

    input_token_ceiling: int = 28_672
    text_token_reserve: int = 6_144
    image_patch_alignment: int = 32
    min_image_pixels: int = 65_536
    max_images_per_prompt: int = 68
    image_detail: str = "high"


DEFAULT_IMAGE_CONFIG = CaptionImageConfig()


@dataclass(frozen=True)
class ImageBudgetResult:
    """Observed image count and deterministic processor-aligned resize result."""

    image_count: int
    estimated_vision_tokens: int
    image_resize_scale: float


def _smart_resize_dimensions(
    width: int,
    height: int,
    *,
    alignment: int,
    min_pixels: int,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> tuple[int, int]:
    """Mirror Qwen's patch-aligned area bounds without preprocessing pixels."""
    if width < 1 or height < 1:
        raise ValueError(f"Image dimensions must be positive, got {width}x{height}")
    if alignment < 1 or min_pixels < alignment * alignment or max_pixels < min_pixels:
        raise ValueError("Invalid Qwen image resize bounds")
    if max(width, height) / min(width, height) > 200:
        raise ValueError(f"Image aspect ratio exceeds Qwen's supported limit: {width}x{height}")

    resized_width = max(alignment, round(width / alignment) * alignment)
    resized_height = max(alignment, round(height / alignment) * alignment)
    area = resized_width * resized_height
    if area > max_pixels:
        scale = math.sqrt(width * height / max_pixels)
        resized_width = max(alignment, math.floor(width / scale / alignment) * alignment)
        resized_height = max(alignment, math.floor(height / scale / alignment) * alignment)
    elif area < min_pixels:
        scale = math.sqrt(min_pixels / (width * height))
        resized_width = max(alignment, math.ceil(width * scale / alignment) * alignment)
        resized_height = max(alignment, math.ceil(height * scale / alignment) * alignment)
    return resized_width, resized_height


def decode_data_url(url: str) -> Image.Image:
    """Decode one JPEG data URL produced by the Action media reader."""
    prefix = "data:image/jpeg;base64,"
    if not url.startswith(prefix):
        raise ValueError("Action image payload must be a JPEG data URL")
    payload = base64.b64decode(url[len(prefix) :], validate=True)
    return Image.open(io.BytesIO(payload)).convert("RGB")


def encode_data_url(image: Image.Image) -> str:
    """Encode one RGB image as the endpoint's JPEG data URL transport."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def apply_image_token_budget(
    messages: list[dict[str, Any]],
    config: CaptionImageConfig,
) -> ImageBudgetResult:
    """Resize all separate images uniformly to a conservative aggregate budget."""
    image_items: list[tuple[dict[str, Any], Image.Image]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if item.get("type") != "image_url":
                continue
            image_url = item.get("image_url")
            if not isinstance(image_url, dict) or not isinstance(image_url.get("url"), str):
                raise ValueError("Action image item has no image_url.url")
            image_items.append((item, decode_data_url(image_url["url"])))
    if not image_items:
        raise ValueError("Action request contains no separate images")
    if len(image_items) > config.max_images_per_prompt:
        raise ValueError(
            f"Action request contains {len(image_items)} images; endpoint limit is {config.max_images_per_prompt}"
        )

    vision_budget = config.input_token_ceiling - config.text_token_reserve
    alignment = config.image_patch_alignment
    if len(image_items) * config.min_image_pixels // (alignment * alignment) > vision_budget:
        raise ValueError("Minimum Qwen image sizes cannot fit the configured aggregate vision budget")

    source_dimensions = [(image.width, image.height) for _, image in image_items]

    def dimensions_for_scale(scale: float) -> list[tuple[int, int]]:
        return [
            _smart_resize_dimensions(
                max(1, round(width * scale)),
                max(1, round(height * scale)),
                alignment=alignment,
                min_pixels=config.min_image_pixels,
            )
            for width, height in source_dimensions
        ]

    def vision_tokens(dimensions: list[tuple[int, int]]) -> int:
        return sum(width * height // (alignment * alignment) for width, height in dimensions)

    dimensions = dimensions_for_scale(1.0)
    estimated_tokens = vision_tokens(dimensions)
    scale = 1.0
    if estimated_tokens > vision_budget:
        scale = min(0.98, math.sqrt(vision_budget / estimated_tokens) * 0.98)
        for _ in range(12):
            dimensions = dimensions_for_scale(scale)
            estimated_tokens = vision_tokens(dimensions)
            if estimated_tokens <= vision_budget:
                break
            scale *= 0.95
        else:
            raise ValueError(f"Unable to fit {len(image_items)} images within the {vision_budget}-token vision budget")

    area_scales: list[float] = []
    for index, ((item, image), (width, height)) in enumerate(zip(image_items, dimensions, strict=True)):
        image_url = item["image_url"]
        assert isinstance(image_url, dict)
        if image.size != (width, height):
            resized_image = image.resize((width, height), Image.Resampling.LANCZOS)
            image_url["url"] = encode_data_url(resized_image)
        source_width, source_height = source_dimensions[index]
        area_scales.append(math.sqrt(width * height / (source_width * source_height)))

    return ImageBudgetResult(
        image_count=len(image_items),
        estimated_vision_tokens=estimated_tokens,
        image_resize_scale=round(min(area_scales), 6),
    )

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

"""Prompt upsampling client for Cosmos3 generation/evaluation scripts.

This module has two layers:

1. Prompt builders that turn a terse user prompt into a model-specific chat
   request for text-to-image, text-to-video, image-to-video, or video-to-video
   upsampling.
2. A small OpenAI-compatible HTTP client and CLI that send those requests to an
   external upsampler endpoint and write normalized JSON prompts to disk.

The code is intentionally endpoint-light: all prompt shape decisions live here,
while authentication, model choice, and endpoint URL are supplied by callers or
environment variables.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import mimetypes
import os
import re
import sys
import time
from base64 import b64decode, b64encode
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from string import Template
from typing import Any
from urllib.parse import unquote_to_bytes

import requests
import torch
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from cosmos_framework.data.generator.processors.data_utils import (
    IMAGE_RES_SIZE_INFO,
    VIDEO_RES_SIZE_INFO,
)
from cosmos_framework.inference.pipelines.reasoner_prompt_generation import generate_reasoner_text
from cosmos_framework.inference.services.prompts import build_messages, clean_response
from cosmos_framework.runtime.logging import log as sampling_log

# In Cosmos3 training, we used `json.dumps(...)` for converting dict-structured caption objects to string.
# This JSON-formatted string was then used as text caption input to the tokenizer.
# This has the side effect of converting non-ASCII characters to their ASCII equivalents.
# Although this is not ideal for languages like Chinese, it's how the model was trained.
# For the prompt upsampling client, we therefore ensure that JSON output is ASCII-only by default.
# If this JSON_ENSURE_ASCII environment variable is set to 0, we use `json.dumps(..., ensure_ascii=False)`
# instead and non-ASCII characters are preserved and tokenized as-is instead of as `\\uXXXX` escapes.
JSON_ENSURE_ASCII = bool(int(os.environ.get("JSON_ENSURE_ASCII", "1")))

SYSTEM_MESSAGE: dict[str, Any] = {
    "role": "system",
    "content": [{"type": "text", "text": "You are a helpful assistant."}],
}
DEFAULT_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
log = logging.getLogger(__name__)
PROMPT_UPSAMPLER_MODES = (
    "text2image",
    "text2video",
    "image2video",
    "video2video",
    "posttrain_image2video",
)

# Prompt templates are stored outside this Python file so teams can iterate on
# prompt wording/schema contracts without editing the request/CLI plumbing.
RESOLUTION_RATIO_DICT: dict[str, dict[str, dict[str, int]]] = {
    "256": {
        "1,1": {"W": 256, "H": 256},
        "4,3": {"W": 320, "H": 256},
        "3,4": {"W": 256, "H": 320},
        "16,9": {"W": 320, "H": 192},
        "9,16": {"W": 192, "H": 320},
    },
    "480": {
        "1,1": {"W": 640, "H": 640},
        "4,3": {"W": 736, "H": 544},
        "3,4": {"W": 544, "H": 736},
        "16,9": {"W": 832, "H": 480},
        "9,16": {"W": 480, "H": 832},
    },
    "720": {
        "1,1": {"W": 960, "H": 960},
        "4,3": {"W": 1104, "H": 832},
        "3,4": {"W": 832, "H": 1104},
        "16,9": {"W": 1280, "H": 720},
        "9,16": {"W": 720, "H": 1280},
    },
    "768": {
        "1,1": {"W": 1024, "H": 1024},
        "4,3": {"W": 1184, "H": 880},
        "3,4": {"W": 880, "H": 1184},
        "16,9": {"W": 1360, "H": 768},
        "9,16": {"W": 768, "H": 1360},
    },
}

PROMPTING_TEMPLATES_DIR = Path(__file__).with_name("prompting_templates") / "external_api"


@lru_cache(maxsize=None)
def _load_prompting_template(filename: str) -> str:
    """Load a built-in template once and strip the trailing newline.

    ``Template.substitute`` is used later, so template files should use
    ``$json_template``, ``$nl_description``, and ``$resolution_ratio_dict``
    placeholders rather than Python ``str.format`` braces.
    """
    return (PROMPTING_TEMPLATES_DIR / filename).read_text(encoding="utf-8").rstrip("\n")


T2I_JSON_TEMPLATE = _load_prompting_template("t2i_json_schema.json")
T2V_JSON_TEMPLATE = _load_prompting_template("video_json_schema.json")
V2V_JSON_TEMPLATE = _load_prompting_template("v2v_json_schema.json")
T2I_PROMPT_TEMPLATE = Template(_load_prompting_template("t2i_prompt.txt"))
T2V_PROMPT_TEMPLATE = Template(_load_prompting_template("video_prompt.txt"))
V2V_PROMPT_TEMPLATE = Template(_load_prompting_template("v2v_prompt.txt"))
POSTTRAIN_I2V_JSON_TEMPLATE = _load_prompting_template("posttrained_i2v_json_schema.json")
POSTTRAIN_I2V_PROMPT_TEMPLATE = Template(_load_prompting_template("posttrained_i2v_prompt.txt"))


def _resolution_ratio_dict_text() -> str:
    """Return the valid output resolution table rendered for prompt injection."""
    resolution_ratio_dict = {
        resolution: {aspect_ratio: {"H": size["H"], "W": size["W"]} for aspect_ratio, size in aspect_ratio_dict.items()}
        for resolution, aspect_ratio_dict in RESOLUTION_RATIO_DICT.items()
    }
    return json.dumps(resolution_ratio_dict, indent=2)


def build_nl_description(
    prompt: str,
    *,
    resolution: str,
    aspect_ratio: str,
    duration: str | None = None,
    fps: int | None = None,
) -> str:
    """Append literal output parameters to the user prompt.

    The external upsampler receives one text field, so we make generation
    metadata explicit in prose. The templates instruct the model to copy these
    values back into the JSON output.
    """
    params = [f"resolution {resolution}", f"aspect_ratio {aspect_ratio}"]
    if duration is not None:
        params.append(f"duration {duration}")
    if fps is not None:
        params.append(f"fps {fps}")
    return f"{prompt.strip()}\n\nOutput parameters: {', '.join(params)}."


def derive_duration_label(num_frames: int, fps: int) -> str:
    """Convert frame count and FPS to the compact duration label used by inference."""
    if fps <= 0:
        raise ValueError("fps must be positive.")
    seconds = int(num_frames / fps)
    return f"{seconds}s"


def _normalize_v2v_duration_label(duration: str) -> str:
    """Normalize compact second labels to the M:SS format used by V2V prompts."""
    stripped = duration.strip()
    seconds_match = re.fullmatch(r"(\d+)s", stripped)
    if seconds_match:
        total_seconds = int(seconds_match.group(1))
        return f"{total_seconds // 60}:{total_seconds % 60:02d}"
    if stripped.isdigit():
        total_seconds = int(stripped)
        return f"{total_seconds // 60}:{total_seconds % 60:02d}"
    return stripped


def build_t2i_prompt_text(prompt: str, *, resolution: str, aspect_ratio: str) -> str:
    """Render the complete text-to-image upsampler prompt."""
    nl_description = build_nl_description(prompt, resolution=resolution, aspect_ratio=aspect_ratio)
    return T2I_PROMPT_TEMPLATE.substitute(
        json_template=T2I_JSON_TEMPLATE,
        nl_description=nl_description,
        resolution_ratio_dict=_resolution_ratio_dict_text(),
    )


def build_t2v_prompt_text(
    prompt: str,
    *,
    resolution: str,
    aspect_ratio: str,
    duration: str,
    fps: int,
    image_conditioned: bool = False,
) -> str:
    """Render the complete video upsampler prompt.

    ``image_conditioned`` keeps I2V on the same JSON schema as T2V while adding
    instructions that the attached image is visual ground truth for frame 0.
    """
    nl_description = build_nl_description(
        prompt,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        duration=duration,
        fps=fps,
    )
    intro = "Given the user's natural-language request below"
    image_note = ""
    if image_conditioned:
        intro = "Given the attached starting frame image and the user's natural-language request below"
        image_note = "\nIMPORTANT - IMAGE INPUT: The attached image is the first frame of the video. Use it as visual ground truth for subject appearance, setting, lighting, and colors. The natural-language request primarily describes temporal/action intent. Your JSON must be consistent with what is visible in the image.\n"
    return T2V_PROMPT_TEMPLATE.substitute(
        image_note=image_note,
        intro=intro,
        json_template=T2V_JSON_TEMPLATE,
        nl_description=nl_description,
        resolution_ratio_dict=_resolution_ratio_dict_text(),
    )


def build_v2v_prompt_text(
    prompt: str,
    *,
    frame_context: str,
    resolution: str,
    aspect_ratio: str,
    duration: str,
    fps: int,
) -> str:
    """Render the complete video-to-video upsampler prompt."""
    nl_description = build_nl_description(
        prompt,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        duration=_normalize_v2v_duration_label(duration),
        fps=fps,
    )
    return V2V_PROMPT_TEMPLATE.substitute(
        frame_context=frame_context,
        json_template=V2V_JSON_TEMPLATE,
        nl_description=nl_description,
        resolution_ratio_dict=_resolution_ratio_dict_text(),
    )


def build_posttrain_i2v_prompt_text(prompt: str) -> str:
    """Render the posttrained image-to-video upsampler prompt.

    Unlike the external-API video template, the posttrained template fills the
    output-parameter fields (resolution/aspect_ratio/duration/fps) post-hoc, so
    the raw user instruction is passed through verbatim without an appended
    ``Output parameters`` summary.
    """
    return POSTTRAIN_I2V_PROMPT_TEMPLATE.substitute(
        json_template=POSTTRAIN_I2V_JSON_TEMPLATE,
        nl_description=prompt.strip(),
    )


def build_t2i_messages(
    prompt: str,
    *,
    resolution: str,
    aspect_ratio: str,
    user_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible chat messages for text-to-image upsampling."""
    message_text = user_prompt or build_t2i_prompt_text(prompt, resolution=resolution, aspect_ratio=aspect_ratio)
    return [
        SYSTEM_MESSAGE,
        {
            "role": "user",
            "content": [{"type": "text", "text": message_text}],
        },
    ]


def build_t2v_messages(
    prompt: str,
    *,
    resolution: str,
    aspect_ratio: str,
    duration: str,
    fps: int,
    user_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible chat messages for text-to-video upsampling."""
    message_text = user_prompt or build_t2v_prompt_text(
        prompt,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        duration=duration,
        fps=fps,
    )
    return [
        SYSTEM_MESSAGE,
        {
            "role": "user",
            "content": [{"type": "text", "text": message_text}],
        },
    ]


def build_i2v_messages(
    prompt: str,
    *,
    image_url: str,
    resolution: str,
    aspect_ratio: str,
    duration: str,
    fps: int,
    user_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible chat messages for image-to-video upsampling.

    ``image_url`` may be a remote URL, a data URL, or a gateway-specific raw
    base64 string. The caller owns converting local files to a supported form.
    """
    message_text = user_prompt or build_t2v_prompt_text(
        prompt,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        duration=duration,
        fps=fps,
        image_conditioned=True,
    )
    return [
        SYSTEM_MESSAGE,
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": message_text},
            ],
        },
    ]


def build_v2v_messages(
    prompt: str,
    *,
    image_urls: list[str],
    frame_context: str,
    resolution: str,
    aspect_ratio: str,
    duration: str,
    fps: int,
    user_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible chat messages for video-to-video upsampling."""
    if not image_urls:
        raise ValueError("video2video upsampling requires at least one sampled video frame.")
    message_text = user_prompt or build_v2v_prompt_text(
        prompt,
        frame_context=frame_context,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        duration=duration,
        fps=fps,
    )
    return [
        SYSTEM_MESSAGE,
        {
            "role": "user",
            "content": [
                *[{"type": "image_url", "image_url": {"url": image_url}} for image_url in image_urls],
                {"type": "text", "text": message_text},
            ],
        },
    ]


def build_posttrain_i2v_messages(
    prompt: str,
    *,
    image_url: str,
    user_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible chat messages for posttrained image-to-video upsampling.

    ``image_url`` may be a remote URL, a data URL, or a gateway-specific raw
    base64 string. The caller owns converting local files to a supported form.
    """
    message_text = user_prompt or build_posttrain_i2v_prompt_text(prompt)
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": message_text},
            ],
        },
    ]


def _extract_xml_tag(text: str, tag: str) -> str | None:
    """Return the stripped inner text of the first ``<tag>...</tag>`` block, if present."""
    match = re.search(rf"<{re.escape(tag)}>(.*?)</{re.escape(tag)}>", text, flags=re.DOTALL)
    if match is None:
        return None
    inner = match.group(1).strip()
    return inner or None


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from a raw model response.

    Upsamplers may return either a bare JSON object or a fenced `````json```
    block. This helper normalizes both forms and rejects non-object payloads.
    """
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Upsampler response JSON must be an object.")
    return parsed


def extract_json_object_text(text: str) -> str:
    """Extract and normalize a JSON object from a raw model response."""
    parsed = extract_json_object(text)
    return json.dumps(parsed, ensure_ascii=JSON_ENSURE_ASCII)


def image_path_to_data_url(path: str | Path) -> str:
    """Encode a local image path as a data URL for OpenAI-compatible VLM requests."""
    image_path = Path(path)
    mime_type = mimetypes.guess_type(str(image_path))[0] or "image/png"
    encoded = b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def image_path_to_base64(path: str | Path) -> str:
    """Encode a local image path as raw base64 for gateways that do not accept data URLs."""
    return b64encode(Path(path).read_bytes()).decode("ascii")


@dataclass(slots=True)
class SampledVideoFrame:
    """A decoded video frame selected for a video-to-video VLM prompt."""

    frame_index: int
    timestamp_secs: float | None
    image: Any


def _data_url_to_bytes(data_url: str) -> bytes:
    """Decode a data URL into bytes."""
    header, separator, payload = data_url.partition(",")
    if not separator:
        raise ValueError("Invalid data URL: missing comma separator.")
    if ";base64" in header.lower():
        return b64decode(payload)
    return unquote_to_bytes(payload)


def read_video_source_bytes(source: str | Path, *, timeout_s: float = 300.0) -> bytes:
    """Read a local, HTTP(S), or data-URL video source into memory."""
    source_text = str(source)
    if source_text.startswith("data:"):
        return _data_url_to_bytes(source_text)
    if source_text.startswith(("http://", "https://")):
        response = requests.get(
            source_text,
            headers={"User-Agent": DEFAULT_USER_AGENT},
            timeout=timeout_s,
        )
        if not response.ok:
            raise RuntimeError(f"HTTP {response.status_code} while reading video source {source_text!r}.")
        return response.content
    if "://" in source_text:
        raise ValueError(f"Unsupported video source {source_text!r}. Use a local path, HTTP(S) URL, or data URL.")
    return Path(source_text).read_bytes()


def _fraction_to_float(value: Any) -> float | None:
    """Convert PyAV fraction-like metadata to a float when possible."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _stream_frame_count(stream: Any) -> int | None:
    """Return exact frame count metadata when available."""
    frame_count = getattr(stream, "frames", 0)
    if isinstance(frame_count, int) and frame_count > 0:
        return frame_count
    return None


def _uniform_frame_indices(num_frames: int, sample_count: int) -> list[int]:
    """Choose uniformly spaced frame indices, always including the first and last frame."""
    if sample_count <= 0:
        raise ValueError("sample_count must be positive.")
    if num_frames <= 0:
        raise ValueError("num_frames must be positive.")

    actual_count = min(sample_count, num_frames)
    if actual_count == 1:
        return [0]

    indices: list[int] = []
    seen: set[int] = set()
    for sample_idx in range(actual_count):
        frame_index = round(sample_idx * (num_frames - 1) / (actual_count - 1))
        if frame_index not in seen:
            indices.append(frame_index)
            seen.add(frame_index)
    return indices


def _frame_timestamp_secs(frame: Any, frame_index: int, fps: float | None) -> float | None:
    """Return frame timestamp metadata or an FPS-derived fallback."""
    frame_time = getattr(frame, "time", None)
    if frame_time is not None:
        try:
            return float(frame_time)
        except (TypeError, ValueError):
            pass
    if fps is None or fps <= 0:
        return None
    return frame_index / fps


def _sampled_frame_from_av_frame(frame_index: int, frame: Any, fps: float | None) -> SampledVideoFrame:
    """Convert a decoded PyAV frame into the sampled-frame representation."""
    image = frame.to_image().convert("RGB")
    return SampledVideoFrame(
        frame_index=frame_index,
        timestamp_secs=_frame_timestamp_secs(frame, frame_index, fps),
        image=image,
    )


def decode_sampled_video_frames(
    video_bytes: bytes, sample_count: int
) -> tuple[list[SampledVideoFrame], float | None, int]:
    """Decode a video and return uniformly sampled frames."""
    import av

    with av.open(io.BytesIO(video_bytes), mode="r") as container:
        if not container.streams.video:
            raise ValueError("Video source does not contain a video stream.")

        stream = container.streams.video[0]
        fps = _fraction_to_float(getattr(stream, "average_rate", None))
        frame_count = _stream_frame_count(stream)

        if frame_count is not None:
            target_indices = _uniform_frame_indices(frame_count, sample_count)
            target_set = set(target_indices)
            sampled_frames: list[SampledVideoFrame] = []
            last_target = target_indices[-1]
            decoded_count = 0
            for frame_index, frame in enumerate(container.decode(video=0)):
                decoded_count = frame_index + 1
                if frame_index in target_set:
                    sampled_frames.append(_sampled_frame_from_av_frame(frame_index, frame, fps))
                if frame_index >= last_target:
                    break
            if sampled_frames:
                return sampled_frames, fps, max(decoded_count, frame_count)
            raise ValueError("No frames could be decoded from video source.")

        decoded_frames: list[SampledVideoFrame] = []
        for frame_index, frame in enumerate(container.decode(video=0)):
            decoded_frames.append(_sampled_frame_from_av_frame(frame_index, frame, fps))

    if not decoded_frames:
        raise ValueError("No frames could be decoded from video source.")

    target_indices = _uniform_frame_indices(len(decoded_frames), sample_count)
    return [decoded_frames[index] for index in target_indices], fps, len(decoded_frames)


def _resize_for_payload(image: Any, max_side: int) -> Any:
    """Resize a PIL image so the longest side is bounded before request encoding."""
    if max_side <= 0 or max(image.size) <= max_side:
        return image
    from PIL import Image

    resized = image.copy()
    resized.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return resized


def encode_frame_as_data_url(image: Any, *, jpeg_quality: int, frame_max_side: int) -> str:
    """Encode a sampled video frame as an inline JPEG data URL."""
    image = _resize_for_payload(image, frame_max_side)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=jpeg_quality)
    encoded = b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _format_timestamp(timestamp_secs: float | None) -> str:
    """Format optional source-frame timestamps for prompt context."""
    if timestamp_secs is None:
        return "unknown timestamp"
    return f"t={timestamp_secs:.2f}s"


def format_frame_context(frames: list[SampledVideoFrame], *, fps: float | None, total_frames: int) -> str:
    """Render ordered sampled-frame metadata for the V2V prompt."""
    fps_text = f"{fps:.3f}" if fps is not None else "unknown"
    lines = [
        "The attached images are ordered sampled frames from the conditioning video.",
        f"Decoded video metadata: total_frames={total_frames}, source_fps={fps_text}.",
    ]
    for sample_idx, frame in enumerate(frames):
        lines.append(
            f"- attached image {sample_idx}: source frame index {frame.frame_index}, "
            f"{_format_timestamp(frame.timestamp_secs)}"
        )
    return "\n".join(lines)


def sampled_video_frames_as_data_urls(
    video_source: str | Path,
    *,
    sample_count: int,
    jpeg_quality: int,
    frame_max_side: int,
    timeout_s: float = 300.0,
) -> tuple[list[str], str]:
    """Read a video source and return sampled frame data URLs plus frame context."""
    if sample_count <= 0:
        raise ValueError("sample_count must be positive.")
    if jpeg_quality < 1 or jpeg_quality > 100:
        raise ValueError("jpeg_quality must be in [1, 100].")

    raw_video = read_video_source_bytes(video_source, timeout_s=timeout_s)
    sampled_frames, fps, total_frames = decode_sampled_video_frames(raw_video, sample_count)
    image_urls = [
        encode_frame_as_data_url(frame.image, jpeg_quality=jpeg_quality, frame_max_side=frame_max_side)
        for frame in sampled_frames
    ]
    frame_context = format_frame_context(sampled_frames, fps=fps, total_frames=total_frames)
    return image_urls, frame_context


def _compact_json_object(data: dict[str, Any]) -> str:
    """Serialize a JSON object in the compact format expected by inference."""
    return json.dumps(data, ensure_ascii=JSON_ENSURE_ASCII)


def _apply_t2i_output_parameters(data: dict[str, Any], *, resolution: str, aspect_ratio: str) -> dict[str, Any]:
    """Force canonical image metadata into an upsampled T2I JSON object."""
    if resolution not in RESOLUTION_RATIO_DICT:
        raise ValueError(f"Unsupported upsampler resolution {resolution!r}.")
    if aspect_ratio not in RESOLUTION_RATIO_DICT[resolution]:
        raise ValueError(f"Unsupported upsampler aspect_ratio {aspect_ratio!r} for resolution {resolution!r}.")
    resolution_pair = RESOLUTION_RATIO_DICT[resolution][aspect_ratio]
    data["resolution"] = {"H": resolution_pair["H"], "W": resolution_pair["W"]}
    data["aspect_ratio"] = aspect_ratio
    return data


def _apply_t2v_output_parameters(
    data: dict[str, Any],
    *,
    resolution: str,
    aspect_ratio: str,
    duration: str,
    fps: int,
) -> dict[str, Any]:
    """Force canonical video metadata into an upsampled T2V/I2V/V2V JSON object."""
    data = _apply_t2i_output_parameters(data, resolution=resolution, aspect_ratio=aspect_ratio)
    data["duration"] = duration
    data["fps"] = fps
    return data


@dataclass(slots=True)
class PromptUpsamplerConfig:
    """Connection and sampling settings for ``PromptUpsamplerClient``.

    ``endpoint_url`` may be a bare host, a ``/v1`` base URL, or a full
    ``/chat/completions`` URL; it is normalized by the client. Sampling
    parameters set to ``None`` are omitted from the request payload so the same
    client can work across gateways with different accepted knobs.
    """

    endpoint_url: str
    model: str | None = None
    api_token: str | None = None
    timeout_s: float = 300.0
    max_tokens: int = 8192
    max_retries: int = 5
    retry_base_delay_s: float = 1.0
    temperature: float | None = 0.7
    top_p: float | None = 0.8
    top_k: int | None = 20
    min_p: float | None = None
    connection_max_retries: int = 2
    connection_pool_size: int = 4


class PromptUpsamplerClient:
    """Small OpenAI-compatible chat-completions client with explicit retries.

    The client deliberately avoids depending on the OpenAI SDK so it can be
    used in lightweight eval scripts.
    """

    def __init__(
        self,
        config: PromptUpsamplerConfig,
        *,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._base_url = _normalize_openai_base_url(config.endpoint_url)
        self._session = _make_session(config) if session is None else session
        self._sleep = sleep

    def list_models(self) -> list[str]:
        """Fetch model ids from an OpenAI-compatible ``/models`` endpoint."""
        payload = self._with_retries("list models", lambda: self._request_json("GET", f"{self._base_url}/models"))
        data = payload.get("data")
        if not isinstance(data, list):
            raise ValueError("Model list response missing 'data' list.")
        models: list[str] = []
        for item in data:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                models.append(item["id"])
        if not models:
            raise ValueError("Model list response did not include any model ids.")
        return models

    def upsample_t2i(
        self,
        prompt: str,
        *,
        resolution: str,
        aspect_ratio: str,
        user_prompt: str | None = None,
    ) -> str:
        """Upsample a text-to-image prompt and return a compact JSON string."""
        messages = build_t2i_messages(
            prompt,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            user_prompt=user_prompt,
        )
        return self._upsample_messages_with_parameters(
            messages,
            lambda data: _apply_t2i_output_parameters(data, resolution=resolution, aspect_ratio=aspect_ratio),
        )

    def upsample_t2v(
        self,
        prompt: str,
        *,
        resolution: str,
        aspect_ratio: str,
        duration: str,
        fps: int,
        user_prompt: str | None = None,
    ) -> str:
        """Upsample a text-to-video prompt and return a compact JSON string."""
        messages = build_t2v_messages(
            prompt,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            duration=duration,
            fps=fps,
            user_prompt=user_prompt,
        )
        return self._upsample_messages_with_parameters(
            messages,
            lambda data: _apply_t2v_output_parameters(
                data,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                duration=duration,
                fps=fps,
            ),
        )

    def upsample_i2v(
        self,
        prompt: str,
        *,
        image_url: str,
        resolution: str,
        aspect_ratio: str,
        duration: str,
        fps: int,
        user_prompt: str | None = None,
    ) -> str:
        """Upsample an image-to-video prompt and return a compact JSON string."""
        messages = build_i2v_messages(
            prompt,
            image_url=image_url,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            duration=duration,
            fps=fps,
            user_prompt=user_prompt,
        )
        return self._upsample_messages_with_parameters(
            messages,
            lambda data: _apply_t2v_output_parameters(
                data,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                duration=duration,
                fps=fps,
            ),
        )

    def upsample_v2v(
        self,
        prompt: str,
        *,
        video_url: str,
        resolution: str,
        aspect_ratio: str,
        duration: str,
        fps: int,
        num_sampled_frames: int = 5,
        frame_max_side: int = 1024,
        jpeg_quality: int = 92,
        user_prompt: str | None = None,
    ) -> str:
        """Upsample a video-to-video prompt and return a compact JSON string."""
        image_urls, frame_context = sampled_video_frames_as_data_urls(
            video_url,
            sample_count=num_sampled_frames,
            jpeg_quality=jpeg_quality,
            frame_max_side=frame_max_side,
            timeout_s=self.config.timeout_s,
        )
        duration_label = _normalize_v2v_duration_label(duration)
        messages = build_v2v_messages(
            prompt,
            image_urls=image_urls,
            frame_context=frame_context,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            duration=duration_label,
            fps=fps,
            user_prompt=user_prompt,
        )
        return self._upsample_messages_with_parameters(
            messages,
            lambda data: _apply_t2v_output_parameters(
                data,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                duration=duration_label,
                fps=fps,
            ),
        )

    def upsample_posttrain_i2v(
        self,
        prompt: str,
        *,
        image_url: str,
        resolution: str,
        aspect_ratio: str,
        duration: str,
        fps: int,
        user_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Upsample a posttrained image-to-video prompt into a positive/negative record.

        The posttrained Cosmos3-Super-Image2Video contract emits a
        ``<final_prompt>`` JSON block plus a per-sample ``<negative_prompt>``
        block. The positive prompt is returned as a compact JSON string under
        ``prompt`` (with output parameters pinned post-hoc), and the negative
        prompt, when present, is returned as a sibling string.
        """
        messages = build_posttrain_i2v_messages(prompt, image_url=image_url, user_prompt=user_prompt)

        def _call() -> dict[str, Any]:
            content = self._chat_completion(messages)
            # The JSON description must live inside <final_prompt> tags; a
            # response without them violates the posttrained contract and is
            # retried rather than silently parsed from arbitrary text.
            final_prompt = _extract_xml_tag(content, "final_prompt")
            if final_prompt is None:
                raise ValueError("Posttrained upsampler response missing <final_prompt> block.")
            data = _apply_t2v_output_parameters(
                extract_json_object(final_prompt),
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                duration=duration,
                fps=fps,
            )
            record: dict[str, Any] = {"prompt": _compact_json_object(data)}
            negative = _extract_xml_tag(content, "negative_prompt")
            if negative is not None:
                record["negative_prompt"] = negative
            return record

        return self._with_retries("upsample prompt", _call)

    def upsample_messages(self, messages: list[dict[str, Any]]) -> str:
        """Upsample a pre-built chat message list without injecting metadata."""

        def _call() -> str:
            content = self._chat_completion(messages)
            return extract_json_object_text(content)

        return self._with_retries("upsample prompt", _call)

    def _upsample_messages_with_parameters(
        self,
        messages: list[dict[str, Any]],
        apply_parameters: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> str:
        """Call the model, parse the JSON object, and pin output parameters.

        Pinning metadata after the model response makes the output robust to
        small formatting/copy mistakes by the LLM and keeps inference metadata
        exactly aligned with CLI args.
        """

        def _call() -> str:
            content = self._chat_completion(messages)
            data = apply_parameters(extract_json_object(content))
            return _compact_json_object(data)

        return self._with_retries("upsample prompt", _call)

    def _get_model(self) -> str:
        """Resolve the model name from config, env, or endpoint discovery."""
        if self.config.model:
            return self.config.model
        env_model = os.environ.get("PROMPT_UPSAMPLER_MODEL")
        if env_model:
            self.config.model = env_model
            return env_model
        self.config.model = self.list_models()[0]
        return self.config.model

    def _chat_completion(self, messages: list[dict[str, Any]]) -> str:
        """Send messages to the configured endpoint and return assistant text."""
        model = self._get_model()
        log.debug(f"[prompt-upsampling] _chat_completion: model={model}, base_url={self._base_url}")

        # Keep provider-specific sampling params optional. Several gateways
        # reject unsupported keys instead of ignoring them.
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": self.config.max_tokens,
        }
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        if self.config.top_p is not None:
            payload["top_p"] = self.config.top_p
        if self.config.top_k is not None:
            payload["top_k"] = self.config.top_k
        if self.config.min_p is not None:
            payload["min_p"] = self.config.min_p
        response = self._request_json("POST", f"{self._base_url}/chat/completions", payload=payload)
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Chat completion response missing choices.")
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise ValueError("Chat completion choice must be an object.")
        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise ValueError("Chat completion choice missing message.")
        return _message_content_to_text(message.get("content"))

    def _request_json(self, method: str, url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Issue one HTTP request and parse a JSON object response."""
        headers = {"Accept": "application/json", "User-Agent": DEFAULT_USER_AGENT}
        if payload is not None:
            headers["Content-Type"] = "application/json"

        token = self.config.api_token
        if token:
            headers["Authorization"] = f"Bearer {token}"

        log.debug(
            f"[prompt-upsampling] _request_json: {method} {url} token={'***' + token[-4:] if token else '(none)'}"
        )
        try:
            response = self._session.request(
                method,
                url,
                json=payload,
                headers=headers,
                timeout=self.config.timeout_s,
            )
        except requests.RequestException as exc:
            log.debug(f"[prompt-upsampling] _request_json FAILED: {exc}")
            raise RuntimeError(f"Failed to reach {url}: {exc}") from exc

        log.debug(f"[prompt-upsampling] _request_json response: status={response.status_code}")
        if not response.ok:
            raise RuntimeError(f"HTTP {response.status_code} from {url}: {response.text[:1000]}")

        try:
            parsed = response.json()
        except ValueError as exc:
            raise RuntimeError(f"Response from {url} was not valid JSON: {response.text[:1000]}") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError(f"Response from {url} must be a JSON object.")
        return parsed

    def _with_retries(self, operation: str, fn: Callable[[], Any]) -> Any:
        """Retry transient endpoint/model failures with exponential backoff."""
        if self.config.max_retries < 1:
            raise ValueError("max_retries must be >= 1.")
        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                if attempt == self.config.max_retries - 1:
                    break
                self._sleep(self.config.retry_base_delay_s * (2**attempt))
        raise RuntimeError(
            f"Prompt upsampler failed to {operation} after {self.config.max_retries} attempts: {last_exc}"
        ) from last_exc


def _normalize_openai_base_url(url: str) -> str:
    """Normalize user-provided endpoint strings to a request base URL."""
    normalized = url.strip().rstrip("/")
    if not normalized:
        raise ValueError("endpoint_url cannot be empty.")
    if not normalized.startswith(("http://", "https://")):
        normalized = f"https://{normalized}"
    if normalized.endswith("/chat/completions"):
        normalized = normalized[: -len("/chat/completions")]
    if not normalized.endswith("/v1"):
        normalized = f"{normalized}/v1"
    return normalized


def _make_session(config: PromptUpsamplerConfig) -> requests.Session:
    """Create a requests session with connection-level retry behavior."""
    session = requests.Session()
    retry = Retry(
        total=config.connection_max_retries,
        connect=config.connection_max_retries,
        read=0,
        status=0,
        backoff_factor=0.25,
        allowed_methods=None,
    )
    adapter = HTTPAdapter(
        pool_connections=config.connection_pool_size,
        pool_maxsize=config.connection_pool_size,
        max_retries=retry,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _message_content_to_text(content: Any) -> str:
    """Convert OpenAI message content variants into plain assistant text."""
    if isinstance(content, str) and content.strip():
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
        text = "".join(parts).strip()
        if text:
            return text
    raise ValueError("Chat completion message content is empty or unsupported.")


def _normalize_prompt_upsampler_mode(mode: str) -> str:
    """Validate and normalize the CLI mode name."""
    normalized = mode.strip().lower().replace("-", "_")
    if normalized not in PROMPT_UPSAMPLER_MODES:
        valid_modes = ", ".join(PROMPT_UPSAMPLER_MODES)
        raise ValueError(f"Unsupported prompt upsampling mode {mode!r}. Valid modes: {valid_modes}.")
    return normalized


def _read_prompt_lines(path: str | Path) -> list[str]:
    """Read one prompt per non-empty line from a text file."""
    prompts = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return [prompt for prompt in prompts if prompt]


def _read_optional_image_lines(path: str | Path | None) -> list[str] | None:
    """Read optional one-image-per-prompt entries for I2V mode."""
    if path is None:
        return None
    image_lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return [image_line for image_line in image_lines if image_line]


def _read_optional_video_lines(path: str | Path | None) -> list[str] | None:
    """Read optional one-video-per-prompt entries for V2V mode."""
    if path is None:
        return None
    video_lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return [video_line for video_line in video_lines if video_line]


def _resolve_image_url(image: str) -> str:
    """Resolve an image-list entry into the form sent to the endpoint.

    Remote URLs and explicit data URLs pass through unchanged. Existing local
    files are encoded as data URLs to match the Streamlit/server I2V path. If a
    path-like string cannot be inspected, it is passed through so callers can
    provide gateway-specific references.
    """
    if image.startswith(("http://", "https://", "data:")):
        return image
    image_path = Path(image)
    try:
        if image_path.exists():
            return image_path_to_data_url(image_path)
    except OSError:
        return image
    return image


def _optional_float(value: str) -> float | None:
    """Parse a float CLI argument that can also be disabled with ``none``."""
    if value.strip().lower() in {"none", "null"}:
        return None
    return float(value)


def configure_prompting_templates(
    *,
    mode: str,
    prompt_template_path: str | Path | None = None,
    json_template_path: str | Path | None = None,
) -> None:
    """Override prompt upsampler templates for the selected mode.

    The default templates target the external API prompt format, but eval jobs
    sometimes need reasoner-style or experiment-specific prompts. This function
    swaps the in-memory templates before any prompt text is built. It is global
    by design because the module-level builders use cached ``Template``
    instances.
    """
    if prompt_template_path is None and json_template_path is None:
        return

    global T2I_JSON_TEMPLATE, T2I_PROMPT_TEMPLATE, T2V_JSON_TEMPLATE, T2V_PROMPT_TEMPLATE
    global V2V_JSON_TEMPLATE, V2V_PROMPT_TEMPLATE
    global POSTTRAIN_I2V_JSON_TEMPLATE, POSTTRAIN_I2V_PROMPT_TEMPLATE

    normalized_mode = _normalize_prompt_upsampler_mode(mode)
    if normalized_mode == "posttrain_image2video":
        # Posttrained I2V keeps its own template slots, fully separate from the
        # external-API T2V/I2V template so the two contracts never collide.
        if json_template_path is not None:
            POSTTRAIN_I2V_JSON_TEMPLATE = Path(json_template_path).read_text(encoding="utf-8").rstrip("\n")
        if prompt_template_path is not None:
            prompt_template = Path(prompt_template_path).read_text(encoding="utf-8").rstrip("\n")
            POSTTRAIN_I2V_PROMPT_TEMPLATE = Template(prompt_template)
        return

    if normalized_mode == "text2image":
        # T2I has its own schema and prompt contract.
        if json_template_path is not None:
            T2I_JSON_TEMPLATE = Path(json_template_path).read_text(encoding="utf-8").rstrip("\n")
        if prompt_template_path is not None:
            prompt_template = Path(prompt_template_path).read_text(encoding="utf-8").rstrip("\n")
            T2I_PROMPT_TEMPLATE = Template(prompt_template)
        return

    if normalized_mode in {"text2video", "image2video"}:
        # T2V and I2V both use the video template slots in this module. A
        # caller can still pass I2V-specific files through --prompt-template
        # and --json-template before any prompt text is rendered.
        if json_template_path is not None:
            T2V_JSON_TEMPLATE = Path(json_template_path).read_text(encoding="utf-8").rstrip("\n")
        if prompt_template_path is not None:
            prompt_template = Path(prompt_template_path).read_text(encoding="utf-8").rstrip("\n")
            T2V_PROMPT_TEMPLATE = Template(prompt_template)
        return

    if normalized_mode == "video2video":
        if json_template_path is not None:
            V2V_JSON_TEMPLATE = Path(json_template_path).read_text(encoding="utf-8").rstrip("\n")
        if prompt_template_path is not None:
            prompt_template = Path(prompt_template_path).read_text(encoding="utf-8").rstrip("\n")
            V2V_PROMPT_TEMPLATE = Template(prompt_template)
        return

    raise AssertionError(f"Unhandled prompt upsampling mode: {normalized_mode}")


def _prompt_record(upsampled_json: str) -> dict[str, Any]:
    """Wrap an upsampled JSON string into the unified record.

    The string is re-parsed through ``extract_json_object`` (validating it is a
    JSON object) and re-serialized to the compact form, so every mode emits a
    consistently-normalized ``prompt`` string.
    """
    return {"prompt": _compact_json_object(extract_json_object(upsampled_json))}


def _upsample_prompt_for_mode(
    client: PromptUpsamplerClient,
    prompt: str,
    *,
    mode: str,
    resolution: str,
    aspect_ratio: str,
    duration: str,
    fps: int,
    image_url: str | None = None,
    video_url: str | None = None,
    num_sampled_frames: int = 5,
    frame_max_side: int = 1024,
    jpeg_quality: int = 92,
) -> dict[str, Any]:
    """Dispatch one prompt to the modality-specific client method.

    Returns a unified JSON record for this prompt: every mode produces a compact
    JSON ``prompt`` string, and ``posttrain_image2video`` additionally includes
    a ``negative_prompt`` string when the model returns one.
    """
    normalized_mode = _normalize_prompt_upsampler_mode(mode)
    if normalized_mode == "text2image":
        return _prompt_record(client.upsample_t2i(prompt, resolution=resolution, aspect_ratio=aspect_ratio))
    if normalized_mode == "text2video":
        return _prompt_record(
            client.upsample_t2v(
                prompt,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                duration=duration,
                fps=fps,
            )
        )
    if normalized_mode == "image2video":
        if image_url is None:
            raise ValueError("image2video mode requires --image-url or --image-list.")
        return _prompt_record(
            client.upsample_i2v(
                prompt,
                image_url=_resolve_image_url(image_url),
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                duration=duration,
                fps=fps,
            )
        )
    if normalized_mode == "posttrain_image2video":
        if image_url is None:
            raise ValueError("posttrain_image2video mode requires --image-url or --image-list.")
        return client.upsample_posttrain_i2v(
            prompt,
            image_url=_resolve_image_url(image_url),
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            duration=duration,
            fps=fps,
        )
    if normalized_mode == "video2video":
        if video_url is None:
            raise ValueError("video2video mode requires --video-url or --video-list.")
        return _prompt_record(
            client.upsample_v2v(
                prompt,
                video_url=video_url,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                duration=duration,
                fps=fps,
                num_sampled_frames=num_sampled_frames,
                frame_max_side=frame_max_side,
                jpeg_quality=jpeg_quality,
            )
        )
    raise AssertionError(f"Unhandled prompt upsampling mode: {normalized_mode}")


def upsample_prompt_file(
    client: PromptUpsamplerClient,
    *,
    input_path: str | Path,
    output_path: str | Path,
    mode: str,
    resolution: str,
    aspect_ratio: str,
    duration: str,
    fps: int,
    image_url: str | None = None,
    image_list_path: str | Path | None = None,
    video_url: str | None = None,
    video_list_path: str | Path | None = None,
    num_sampled_frames: int = 5,
    frame_max_side: int = 1024,
    jpeg_quality: int = 92,
) -> list[dict[str, Any]]:
    """Upsample one prompt per input line and write JSON records to disk.

    Input is intentionally simple: one non-empty line per prompt. For I2V, the
    optional image list must have the same number of non-empty lines and is
    matched by index. For V2V, the optional video list follows the same
    convention. Output is a JSON array by default, or JSONL when the output
    suffix is ``.jsonl``.

    Every record has the same shape: a compact JSON ``prompt`` string, plus a
    ``negative_prompt`` string for ``posttrain_image2video`` when the model
    returns one.
    """
    prompts = _read_prompt_lines(input_path)
    if not prompts:
        raise ValueError(f"No prompts found in {input_path}.")

    image_urls = _read_optional_image_lines(image_list_path)
    if image_urls is not None and len(image_urls) != len(prompts):
        raise ValueError(f"Expected {len(prompts)} image entries in {image_list_path}, found {len(image_urls)}.")

    video_urls = _read_optional_video_lines(video_list_path)
    if video_urls is not None and len(video_urls) != len(prompts):
        raise ValueError(f"Expected {len(prompts)} video entries in {video_list_path}, found {len(video_urls)}.")

    results: list[dict[str, Any]] = []
    for index, prompt in enumerate(prompts):
        # ``current_image_url`` remains None for text-only modes and is
        # validated only if the selected mode actually needs it.
        current_image_url = image_urls[index] if image_urls is not None else image_url
        current_video_url = video_urls[index] if video_urls is not None else video_url
        record = _upsample_prompt_for_mode(
            client,
            prompt,
            mode=mode,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            duration=duration,
            fps=fps,
            image_url=current_image_url,
            video_url=current_video_url,
            num_sampled_frames=num_sampled_frames,
            frame_max_side=frame_max_side,
            jpeg_quality=jpeg_quality,
        )
        results.append(record)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == ".jsonl":
        lines = [json.dumps(result, ensure_ascii=JSON_ENSURE_ASCII) for result in results]
        output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        output.write_text(json.dumps(results, ensure_ascii=JSON_ENSURE_ASCII, indent=2) + "\n", encoding="utf-8")
    return results


def build_cli_parser() -> argparse.ArgumentParser:
    """Build the standalone CLI parser for batch prompt upsampling."""
    parser = argparse.ArgumentParser(description="Upsample a text file of prompts into Cosmos3 JSON prompts.")
    parser.add_argument("--input", required=True, help="Text file with one prompt per non-empty line.")
    parser.add_argument("--output", required=True, help="Output .json or .jsonl file for upsampled JSON prompts.")
    parser.add_argument(
        "--mode",
        required=True,
        choices=PROMPT_UPSAMPLER_MODES,
        help=(
            "Prompt upsampling mode, e.g. text2image, text2video, image2video, video2video, or posttrain_image2video."
        ),
    )
    parser.add_argument(
        "--endpoint-url",
        default=os.environ.get("PROMPT_UPSAMPLER_ENDPOINT_URL"),
        help="OpenAI-compatible endpoint URL. Defaults to PROMPT_UPSAMPLER_ENDPOINT_URL.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("PROMPT_UPSAMPLER_MODEL"),
        help="Model name. Defaults to PROMPT_UPSAMPLER_MODEL.",
    )
    parser.add_argument(
        "--api-token",
        default=os.environ.get("PROMPT_UPSAMPLER_API_TOKEN"),
        help="API token. Defaults to PROMPT_UPSAMPLER_API_TOKEN.",
    )
    parser.add_argument(
        "--prompt-template",
        default=os.environ.get("PROMPT_UPSAMPLER_PROMPT_TEMPLATE"),
        help=(
            "Prompt template path for the selected mode. Defaults to PROMPT_UPSAMPLER_PROMPT_TEMPLATE, "
            "then the built-in template."
        ),
    )
    parser.add_argument(
        "--json-template",
        default=os.environ.get("PROMPT_UPSAMPLER_JSON_TEMPLATE"),
        help=(
            "JSON schema template path for the selected mode. Defaults to PROMPT_UPSAMPLER_JSON_TEMPLATE, "
            "then the built-in template."
        ),
    )
    parser.add_argument("--resolution", default="480", choices=sorted(RESOLUTION_RATIO_DICT), help="Resolution tier.")
    parser.add_argument("--aspect-ratio", default="16,9", help="Aspect ratio key, e.g. 16,9, 9,16, or 1,1.")
    parser.add_argument("--duration", default="5s", help="Video duration metadata for video modes.")
    parser.add_argument("--fps", type=int, default=24, help="Video FPS metadata for video modes.")
    parser.add_argument(
        "--image-url", default=None, help="Shared image URL or local image path for all image2video prompts."
    )
    parser.add_argument(
        "--image-list",
        default=None,
        help="Text file with one image URL or local image path per prompt for image2video.",
    )
    parser.add_argument(
        "--video-url", default=None, help="Shared video URL or local video path for all video2video prompts."
    )
    parser.add_argument(
        "--video-list",
        default=None,
        help="Text file with one video URL or local video path per prompt for video2video.",
    )
    parser.add_argument(
        "--num-sampled-frames",
        type=int,
        default=5,
        help="Number of conditioning video frames to sample for video2video.",
    )
    parser.add_argument(
        "--frame-max-side",
        type=int,
        default=1024,
        help="Resize sampled V2V frames so the longest side is at most this value. Use 0 to disable.",
    )
    parser.add_argument("--jpeg-quality", type=int, default=92, help="JPEG quality for sampled V2V frames.")
    parser.add_argument("--timeout-s", type=float, default=300.0, help="Request timeout in seconds.")
    parser.add_argument("--max-tokens", type=int, default=8192, help="Maximum response tokens.")
    parser.add_argument("--max-retries", type=int, default=5, help="Prompt upsampling retries per prompt.")
    parser.add_argument("--retry-base-delay-s", type=float, default=1.0, help="Base exponential retry delay.")
    parser.add_argument(
        "--temperature", type=_optional_float, default=None, help="Optional sampling temperature, or 'none'."
    )
    parser.add_argument("--top-p", type=_optional_float, default=None, help="Optional sampling top-p, or 'none'.")
    parser.add_argument("--top-k", type=int, default=20, help="Sampling top-k.")
    parser.add_argument("--min-p", type=float, default=None, help="Optional sampling min-p.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser


def cli_main(argv: list[str] | None = None) -> int:
    """CLI entry point used by ``python -m cosmos3.prompt_upsampling``."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    if args.endpoint_url is None:
        parser.error("--endpoint-url is required unless PROMPT_UPSAMPLER_ENDPOINT_URL is set.")
    if args.image_url is not None and args.image_list is not None:
        parser.error("Pass only one of --image-url or --image-list.")
    if args.video_url is not None and args.video_list is not None:
        parser.error("Pass only one of --video-url or --video-list.")
    if args.num_sampled_frames <= 0:
        parser.error("--num-sampled-frames must be positive.")
    if args.frame_max_side < 0:
        parser.error("--frame-max-side must be non-negative.")
    if args.jpeg_quality < 1 or args.jpeg_quality > 100:
        parser.error("--jpeg-quality must be in [1, 100].")

    configure_prompting_templates(
        mode=args.mode,
        prompt_template_path=args.prompt_template,
        json_template_path=args.json_template,
    )

    # Build the client after CLI validation so endpoint/model/token mistakes
    # fail before any input file is processed.
    config = PromptUpsamplerConfig(
        endpoint_url=args.endpoint_url,
        model=args.model,
        api_token=args.api_token,
        timeout_s=args.timeout_s,
        max_tokens=args.max_tokens,
        max_retries=args.max_retries,
        retry_base_delay_s=args.retry_base_delay_s,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
    )
    client = PromptUpsamplerClient(config)
    results = upsample_prompt_file(
        client,
        input_path=args.input,
        output_path=args.output,
        mode=args.mode,
        resolution=args.resolution,
        aspect_ratio=args.aspect_ratio,
        duration=args.duration,
        fps=args.fps,
        image_url=args.image_url,
        image_list_path=args.image_list,
        video_url=args.video_url,
        video_list_path=args.video_list,
        num_sampled_frames=args.num_sampled_frames,
        frame_max_side=args.frame_max_side,
        jpeg_quality=args.jpeg_quality,
    )
    log.info("Wrote %d upsampled prompts to %s", len(results), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(cli_main())


def _extract_upsample_video_specs(self, data_batch: dict, task: str) -> tuple[str, int, int, int | None, int | None]:
    """Derive the V4.2 template specs (``aspect_ratio``, ``resolution_w/h``,
    ``fps``, ``duration_secs``) for :meth:`upsample_captions` from a
    ``data_batch``.

    Used by :meth:`generate_samples_from_batch` to feed the per-batch
    V4.2 template constraints (resolution / aspect ratio / fps /
    duration) into the prompt upsampler so the rewritten caption is
    consistent with the actual clip that will be generated.

    The spatial size is read directly off the first sample's vision
    tensor (``shape[-1]`` for width, ``shape[-2]`` for height), and
    the ``aspect_ratio`` string is reverse-looked-up against the
    canonical ``{IMAGE,VIDEO}_RES_SIZE_INFO`` tables in
    :mod:`cosmos_framework.datasets.generator.utils` — image table for
    ``"t2i"``, video table otherwise.  Note these tables are
    ``{res: {ar: (W, H)}}`` (the first entry is *width*); the
    existing logging-only lookup in
    :meth:`_get_clean_generation_data` uses ``(h, w)`` which only
    matches square aspect ratios — that's a known logging bug, not
    a regression caused by this helper.

    For the video tasks (``"t2v"``, ``"i2v"``) we also pull ``fps``
    from ``data_batch["conditioning_fps"]`` (taking the first
    sample's scalar — batches are assumed fps-uniform for prompt
    upsampling) and derive ``duration_secs = num_frames // fps``
    where ``num_frames`` is the temporal dimension
    (``shape[-3]``) of the same vision tensor.  For ``"t2i"`` both
    fields are returned as ``None`` so
    :func:`projects.cosmos3.cosmos3.upsampler.prompts.build_user_text`'s
    ``t2i``-must-have-no-video-args contract is satisfied.

    Args:
        data_batch: The raw data batch handed to
            :meth:`generate_samples_from_batch`.
        task: Canonical upsampler task previously resolved by
            the inference caller (``"t2v"``, ``"t2i"``, or
            ``"i2v"``). Selects which key of ``data_batch`` holds
            the spatial reference tensor and which
            ``RES_SIZE_INFO`` table to use.

    Returns:
        ``(aspect_ratio_str, resolution_w, resolution_h, fps, duration_secs)``,
        where the last two are ``None`` iff ``task == "t2i"``.

    Raises:
        ValueError: If the vision tensor for the resolved modality
            key is missing, if its spatial shape doesn't match any
            ``(W, H)`` entry in the canonical resolution table
            (i.e. the batch is at a non-canonical resolution
            /aspect-ratio combination), or if a video task is
            missing ``conditioning_fps``.
    """
    if task == "t2i":
        vision_key = self.input_image_key
        res_info = IMAGE_RES_SIZE_INFO
        res_info_name = "IMAGE_RES_SIZE_INFO"
    else:
        vision_key = self.input_video_key
        res_info = VIDEO_RES_SIZE_INFO
        res_info_name = "VIDEO_RES_SIZE_INFO"

    vision_data = data_batch.get(vision_key)
    if vision_data is None:
        raise ValueError(
            f"upsample task={task!r} requires data_batch[{vision_key!r}] "
            "for resolution / aspect-ratio inference; found None."
        )
    sample = vision_data[0] if isinstance(vision_data, list) else vision_data
    h = int(sample.shape[-2])
    w = int(sample.shape[-1])

    aspect_ratio: str | None = None
    for ar_map in res_info.values():
        for ar_str, (target_w, target_h) in ar_map.items():
            if (target_w, target_h) == (w, h):
                aspect_ratio = ar_str
                break
        if aspect_ratio is not None:
            break
    if aspect_ratio is None:
        raise ValueError(
            f"Cannot infer aspect_ratio for upsample task={task!r}: vision tensor has "
            f"(W={w}, H={h}) which is not a canonical entry in {res_info_name}. "
            "Use a supported (resolution, aspect_ratio) combination from "
            "cosmos_framework.datasets.generator.utils, or pass explicit specs to "
            "`upsample_captions(...)`."
        )

    if task == "t2i":
        return aspect_ratio, w, h, None, None

    fps_raw = data_batch.get("conditioning_fps")
    if fps_raw is None:
        raise ValueError(
            f"upsample task={task!r} requires data_batch['conditioning_fps'] for fps / duration inference."
        )
    if isinstance(fps_raw, list):
        fps_raw = torch.stack(fps_raw)
    fps_int = int(fps_raw.flatten()[0].item())
    if fps_int <= 0:
        raise ValueError(f"upsample task={task!r}: conditioning_fps must be positive; got {fps_int}.")
    num_frames = int(sample.shape[-3])
    # Integer-floor seconds matches the canonical V4.2 ``M:SS`` rendering
    # in :func:`projects.cosmos3.cosmos3.upsampler.prompts._format_duration`,
    # which expects an int and rejects fractional seconds.
    duration_secs = max(1, num_frames // fps_int)
    return aspect_ratio, w, h, fps_int, duration_secs


def _maybe_apply_prompt_upsampling(
    self,
    data_batch: dict,
    *,
    upsample_task: str | None,
    upsample_max_new_tokens: int,
    upsample_temperature: float | None,
    upsample_top_k: int | None,
    upsample_top_p: float | None,
    upsample_repetition_penalty: float = 1.0,
    upsample_presence_penalty: float = 0.0,
    upsample_seed: int | None = None,
) -> dict:
    """Rewrite the conditional captions in ``data_batch`` via the
    reasoner-tower prompt upsampler, returning a fresh dict.

    Orchestrates the full per-task upsampling pipeline that
    :meth:`generate_samples_from_batch` runs *before*
    :meth:`_prepare_inference_data` so that downstream tokenization,
    sequence-plan construction, and the CFG ``velocity_fn`` all see
    the upsampled prompts uniformly with no further changes.  Steps:

    1. **Task selection** — the caller resolves the V4.2 task
       (``"t2v"`` / ``"t2i"`` / ``"i2v"``) and passes it via
       ``upsample_task``.
    2. **Image conditioning (i2v only)** — for ``"i2v"``, one
       VLM-ready conditioning image per caption is pulled via
       :meth:`_extract_upsample_conditioning_images` so the V4.2
       i2v chat block actually carries the visual context.
    3. **Template specs** —
       :meth:`_extract_upsample_video_specs` derives
       ``aspect_ratio``, ``resolution_w/h``, and (for video tasks)
       ``fps`` / ``duration_secs`` from the same ``data_batch`` so
       the upsampler's V4.2 ``task_constraints`` block matches the
       clip the diffusion tower will actually generate.
    4. **Upsampling** — :meth:`upsample_captions` runs the reasoner
       AR loop with the V4.2 template, applies ``clean_response``
       post-processing, and falls back to the original caption on
       empty-cleaned output.
    5. **Substitution** — the caller's dict is shallow-copied and
       ``self.input_caption_key`` is overwritten with the upsampled
       captions.  The caller's dict is never mutated in place.

    The unconditional captions are NOT upsampled (negative prompts
    and empty strings pass through as-is); CFG runs with the
    original unconditional branch.  When CP/CFGP is enabled, the
    rank-uniformity of the final captions is handled inside
    :meth:`upsample_captions` (greedy decode + FSDP-lockstep
    per-prompt loop), so this orchestrator does not need to
    broadcast separately.

    Args:
        data_batch: Raw data batch handed to
            :meth:`generate_samples_from_batch`.  Must contain
            ``self.input_caption_key`` and one of
            ``{self.input_image_key, self.input_video_key}`` (so
            the caller can resolve a canonical V4.2 task).
        upsample_task: Canonical V4.2 task resolved by the inference
            caller. ``None`` short-circuits this method to a no-op
            that returns ``data_batch`` unchanged (same object identity).
        upsample_max_new_tokens: Per-caption decode budget passed
            through to :meth:`upsample_captions`.
        upsample_temperature, upsample_top_k, upsample_top_p:
            Sampling controls forwarded to
            :meth:`upsample_captions`.  Greedy decoding
            (``do_sample=False``) is NOT used here —
            ``generate_samples_from_batch`` historically runs the
            upsampler with sampling on (``do_sample=True``) so
            negative-prompt diversity isn't suppressed across the
            batch; see :meth:`upsample_captions` for the
            FSDP-lockstep contract.
        upsample_repetition_penalty: CTRL/HF-style multiplicative
            logit penalty on tokens already seen in each
            caption's history; forwarded to
            :meth:`upsample_captions`.  ``1.0`` (default) is
            identity and adds zero overhead to the reasoner AR
            loop.
        upsample_presence_penalty: OpenAI-style additive logit
            penalty (binary presence, not frequency) on tokens
            already seen; forwarded to :meth:`upsample_captions`.
            ``0.0`` (default) is identity.
        upsample_seed: Optional integer seed for the upsampler's
            sampling RNG; forwarded to :meth:`upsample_captions`
            and through to
            :func:`unified_mot._impl_generate_reasoner_text`.
            ``None`` (default) consumes the device's default RNG
            and is bit-identical to the pre-seed behavior.  Has
            no effect under greedy decoding.  Distinct from the
            per-sample diffusion noise seed handled by
            :meth:`generate_samples_from_batch`.

    Returns:
        ``data_batch`` unchanged if ``upsample_task is None``.
        Otherwise, a shallow copy with ``self.input_caption_key``
        replaced by the upsampled captions list.
    """
    if upsample_task is None:
        return data_batch
    if upsample_task not in {"t2v", "t2i", "i2v"}:
        raise ValueError(f"upsample_task must be one of {{'t2v', 't2i', 'i2v'}} or None; got {upsample_task!r}.")

    upsample_start_time = time.time()
    captions = data_batch[self.input_caption_key]
    sampling_log.info(
        "Prompt upsampling options: "
        f"task={upsample_task}, "
        f"max_new_tokens={upsample_max_new_tokens}, "
        f"temperature={upsample_temperature}, "
        f"top_k={upsample_top_k}, "
        f"top_p={upsample_top_p}, "
        f"repetition_penalty={upsample_repetition_penalty}, "
        f"presence_penalty={upsample_presence_penalty}, "
        f"seed={upsample_seed}",
        rank0_only=False,
    )
    # For i2v, hand the upsampler one VLM-ready image per caption so
    # the V4.2 i2v template's chat block actually carries visual context.
    upsample_input_images: list[Any] | None = None
    if upsample_task == "i2v":
        upsample_input_images = _extract_upsample_conditioning_images(self, data_batch)

    # V4.2 templates inject the actual clip's aspect ratio, resolution,
    # fps, and duration into their ``task_constraints`` block, so the
    # rewritten caption stays consistent with the clip the diffusion
    # tower will generate.  Derive these specs from ``data_batch``
    # rather than relying on stale defaults.
    (
        upsample_aspect_ratio,
        upsample_res_w,
        upsample_res_h,
        upsample_fps,
        upsample_duration_secs,
    ) = _extract_upsample_video_specs(self, data_batch, upsample_task)
    sampling_log.info(
        f"Prompt upsampling specs: aspect_ratio={upsample_aspect_ratio!r}, "
        f"resolution_w={upsample_res_w}, resolution_h={upsample_res_h}, "
        f"fps={upsample_fps}, duration_secs={upsample_duration_secs}",
        rank0_only=False,
    )
    upsampled_captions = upsample_captions(
        self,
        captions,
        max_new_tokens=upsample_max_new_tokens,
        task=upsample_task,
        aspect_ratio=upsample_aspect_ratio,
        resolution_w=upsample_res_w,
        resolution_h=upsample_res_h,
        fps=upsample_fps,
        duration_secs=upsample_duration_secs,
        images=upsample_input_images,
        do_sample=True,
        temperature=upsample_temperature,
        top_k=upsample_top_k,
        top_p=upsample_top_p,
        repetition_penalty=upsample_repetition_penalty,
        presence_penalty=upsample_presence_penalty,
        seed=upsample_seed,
    )
    data_batch = dict(data_batch)
    data_batch[self.input_caption_key] = upsampled_captions
    sampling_log.info(f"Prompt upsampling took {time.time() - upsample_start_time:.2f} seconds", rank0_only=False)
    return data_batch


def _extract_upsample_conditioning_images(self, data_batch: dict) -> list[Any]:
    """Return VLM-ready conditioning images for the i2v prompt upsampler."""
    plans = data_batch.get("sequence_plan")
    if plans is None or self.input_video_key not in data_batch:
        raise ValueError(
            f"I2V prompt upsampling requires both sequence_plan and {self.input_video_key!r} in the data batch."
        )

    prompt_upsampling_images = data_batch.get("_prompt_upsampling_images")
    if prompt_upsampling_images is None:
        raise ValueError(
            "I2V prompt upsampling requires '_prompt_upsampling_images' with one VLM-ready image per caption."
        )
    if len(prompt_upsampling_images) != len(plans):
        raise ValueError(
            "I2V prompt upsampling image count must match sequence_plan count: "
            f"{len(prompt_upsampling_images)} != {len(plans)}."
        )
    return list(prompt_upsampling_images)


@torch.no_grad()
def upsample_captions(
    self,
    captions: list[str],
    max_new_tokens: int,
    *,
    task: str = "t2v",
    aspect_ratio: str,
    resolution_w: int,
    resolution_h: int,
    fps: int | None = None,
    duration_secs: int | None = None,
    images: list[Any] | None = None,
    do_sample: bool = False,
    temperature: float | None = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    seed: int | None = None,
) -> list[str]:
    """Expand each caption via the reasoner tower's autoregressive loop.

    Thin task-aware wrapper over :meth:`generate_reasoner_text`'s
    prompt-driven branch.  The only thing this method adds on top of
    the generic per-prompt loop is the V4.2 chat-template injection:
    each caption is wrapped via
    :func:`projects.cosmos3.cosmos3.upsampler.prompts.build_messages`
    (which returns ``[system, user]`` with the user content embedding
    the caption inside the canonical V4.2 template — instructions,
    task constraints, and output JSON schema for the requested task).

    Two flows share this entry point:

    - **Text-only** (``task in {"t2v", "t2i"}``, or ``task="i2v"`` with
      ``images=None``): the user content is fed via :meth:`tokenize_text`
      (chat template ``<|im_start|>system\\n…<|im_end|>\\n<|im_start|>user\\n…<|im_end|>\\n<|im_start|>assistant\\n``)
      and the reasoner-only AR loop runs on text tokens alone.
    - **Image-conditioned** (``task="i2v"`` with one image per caption):
      the user content becomes a Qwen3-VL multimodal block —
      ``[{"type": "image", "image": images[i]}, {"type": "text", "text": user_text}]``
      — which ``self.vlm_processor.apply_chat_template`` lowers into
      ``input_ids`` (with image-placeholder tokens at the right
      positions), ``attention_mask``, ``pixel_values``, and
      ``image_grid_thw``.  All four route through
      ``unified_mot._impl_generate_reasoner_text``'s multimodal prefill
      (visual encoder → ``masked_scatter`` of image embeddings → mrope
      position ids) before kicking off the AR decode loop.

    Each raw reasoner output is post-processed by
    :func:`projects.cosmos3.cosmos3.upsampler.prompts.clean_response`
    before being returned.  The cleaner strips
    ``<think>`` / ``<reasoning>`` / ``<thinking>`` / etc. reasoning
    blocks and any prose preamble that appears before the
    ``` ```json ``` `` fence.  For canonical V4.2 SFT outputs
    (cosmos3 upsampler 8B / 32B), which already emit clean fenced
    JSON with no reasoning markers, this is a documented
    byte-for-byte no-op; for reasoning-style backbones
    (Qwen3-reasoning, DeepSeek-R1, etc.) it removes the chatter so
    the downstream JSON fence is the first content in the returned
    string.  ``clean_response`` is idempotent and NEVER raises.

    Defensive fallback: if the cleaner leaves an empty /
    whitespace-only string behind — e.g. the raw output was
    entirely a stripped-out thinking block with no JSON body — the
    original caption is returned in its place so downstream
    tokenization stays well-defined.  This extends the same
    safety net :meth:`generate_reasoner_text` already provides
    for empty model output (line ~3550) across the
    post-processing stage; without it, ``clean_response`` could
    collapse a non-empty reasoner output to ``""`` and that empty
    string would propagate into
    ``data_batch[self.input_caption_key]`` at the call site in
    :meth:`generate_samples_from_batch`.

    Telemetry: a single rank-local summary log line is emitted
    per call ONLY when at least one sample required stripping or
    triggered the empty-cleaned fallback; on the canonical
    all-clean path the method is silent.  See
    :meth:`generate_reasoner_text` for the underlying per-prompt
    loop contract (image-list validation, EMA scope, etc.).

    Args:
        captions: Raw input captions (typically
            ``data_batch[self.input_caption_key]``).
        task: Canonical upsampler task — ``"t2v"`` (text-to-video,
            default), ``"t2i"`` (text-to-image), or ``"i2v"``
            (image-to-video).  Selects which V4.2 template
            ``build_messages`` returns.
        aspect_ratio: Output clip aspect ratio in comma form,
            e.g. ``"1,1"``, ``"16,9"``, ``"9,16"``, ``"4,3"``,
            ``"3,4"``.  Injected into the ``aspect_ratio``
            constraint of every V4.2 template (all three tasks).
            Required.
        resolution_w: Output frame width in pixels.  Injected into
            the ``resolution`` constraint of every V4.2 template
            (all three tasks).  Required.
        resolution_h: Output frame height in pixels.  Counterpart
            to ``resolution_w``.  Required for all tasks.
        fps: Target frames-per-second for the generated clip.
            Required for the video tasks (``"t2v"``, ``"i2v"``)
            and must be ``None`` for ``"t2i"`` — the underlying
            :func:`projects.cosmos3.cosmos3.upsampler.prompts.build_user_text`
            raises ``ValueError`` if a video task is missing
            ``fps`` or ``duration_secs``.
        duration_secs: Clip duration in whole seconds (rendered as
            ``M:SS`` inside the template).  Same required/forbidden
            contract as ``fps``.
        images: Optional per-caption conditioning images for the
            image-conditioned (``task="i2v"``) flow.  Must have the
            same length as ``captions`` when provided.  Each entry is
            forwarded verbatim into the Qwen3-VL multimodal chat
            template, so any input the underlying
            ``processor.apply_chat_template`` accepts works (file
            path ``str``, ``PIL.Image.Image``, ``np.ndarray``, or
            a CHW / HWC tensor).  Required for ``task="i2v"`` and
            ignored (with a warning) for the text-only tasks.
        max_new_tokens: Per-caption decode budget.  Sized to comfortably
            fit a one-paragraph expanded prompt.
        do_sample, temperature, top_k, top_p: Sampling controls,
            forwarded to :meth:`generate_reasoner_text`.  Greedy
            decoding (the default) is recommended so upsampling is
            deterministic across CP/CFGP ranks.
        repetition_penalty: Multiplicative penalty applied to logits
            at vocab positions already seen in this caption's
            history (prompt + everything generated so far).
            ``>1.0`` discourages verbatim repetition, ``<1.0``
            encourages it, ``1.0`` (default) is identity and adds
            zero overhead to the AR loop.  Forwarded verbatim to
            :meth:`generate_reasoner_text` and through to
            :func:`unified_mot._impl_generate_reasoner_text`.
        presence_penalty: Additive penalty subtracted from logits
            at vocab positions already seen in this caption's
            history (binary presence, not frequency).  ``>0``
            discourages reuse, ``<0`` encourages it, ``0``
            (default) is identity.  Same forwarding chain as
            ``repetition_penalty``.
        seed: Optional integer seed for the sampling RNG.
            Forwarded verbatim to :meth:`generate_reasoner_text`
            and through to
            :func:`unified_mot._impl_generate_reasoner_text`,
            which seeds a fresh device-local ``torch.Generator``
            once and threads it into every ``torch.multinomial``
            draw.  ``None`` (default) consumes the device's
            default RNG and is bit-identical to the pre-seed
            behavior.  Greedy decoding doesn't read the
            generator, so the value has no effect when
            ``do_sample=False``.

    Returns:
        A list of post-processed upsampled captions, same length as
        ``captions``.

    Raises:
        ValueError: If ``images`` length does not match ``captions``
            length (raised inside :meth:`generate_reasoner_text`).
        RuntimeError: If the multimodal flow is requested but the
            live VLM is LLM-only (raised inside
            :meth:`generate_reasoner_text`).
    """
    # Text-only tasks ignore conditioning images; warn loudly so the
    # caller doesn't mistakenly assume the image affected upsampling.
    if task != "i2v" and images is not None:
        sampling_log.warning(
            f"upsample_captions(task={task!r}) received `images` but only task='i2v' uses them; ignoring."
        )
        images = None

    def _builder(description: str) -> list[dict[str, Any]]:
        return build_messages(
            task=task,
            description=description,
            aspect_ratio=aspect_ratio,
            resolution_w=resolution_w,
            resolution_h=resolution_h,
            fps=fps,
            duration_secs=duration_secs,
        )

    raw_outputs = generate_reasoner_text(
        self,
        captions,
        max_new_tokens=max_new_tokens,
        prompt_builder=_builder,
        images=images,
        do_sample=do_sample,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
        seed=seed,
    )

    # Defensive post-processing: strip thinking-style markers from
    # the raw reasoner output via ``clean_response``.  This is a
    # documented byte-for-byte no-op on canonical V4.2 SFT outputs
    # (which emit clean fenced JSON with no reasoning markers) and
    # only fires for reasoning-style backbones.  If the cleaner
    # collapses a non-empty reasoner output to an empty /
    # whitespace-only string (e.g., the raw was entirely a
    # ``<think>...</think>`` block with no JSON body), fall back
    # to the original caption so downstream tokenization stays
    # well-defined — without this, an empty string would propagate
    # into ``data_batch[self.input_caption_key]`` at the call site.
    cleaned_outputs: list[str] = []
    n_stripped = 0
    for raw, original in zip(raw_outputs, captions):
        cleaned_text, clean_info = clean_response(raw)
        if not clean_info["was_clean"]:
            n_stripped += 1
        if not cleaned_text.strip():
            cleaned_text = original

        # Stamp the actual generation ``duration`` onto the upsampled
        # JSON object using the duration_secs argument. Only done for
        # T2V and I2V tasks.
        if duration_secs is not None:
            cleaned_text = cleaned_text.removeprefix("```json").removesuffix("```").strip()
            obj = json.loads(cleaned_text)
            assert isinstance(obj, dict), f"JSON parsing failed with error: {type(obj)}"
            obj["duration"] = f"{duration_secs}s"
            cleaned_text = json.dumps(obj)

        cleaned_outputs.append(cleaned_text)

    # Stay silent on the canonical all-clean path; only emit
    # telemetry when something actually happened.  Logged per-rank
    # to match the surrounding upsampling logs in
    # :meth:`generate_samples_from_batch` (line ~2218).
    if n_stripped:
        sampling_log.info(
            f"upsample_captions(task={task!r}, n={len(raw_outputs)}): thinking-stripped={n_stripped}",
            rank0_only=False,
        )

    return cleaned_outputs

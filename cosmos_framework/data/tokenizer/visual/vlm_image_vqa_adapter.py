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

"""Adapters from VLM conversation rows to tokenizer image-VQA rows."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import mmap
import os
import random
import re
import socket
import stat
import subprocess
import sys
import tempfile
import time
from multiprocessing.connection import Connection
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol, cast

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from cosmos_framework.data.augmentors.augmentor import Augmentor
from cosmos_framework.data.decoders.torchcodec_video import probe_video
from cosmos_framework.data.tokenizer.visual.media_budget import (
    PREDECODED_VIDEO_LAYOUT_KEY as _PREDECODED_VIDEO_LAYOUT_KEY,
)
from cosmos_framework.data.tokenizer.visual.media_budget import (
    allocate_integer_row_budget,
    normalize_predecoded_video_tensor,
    resize_predecoded_video_tensor,
    resolve_predecoded_video_frame_size,
)
from cosmos_framework.data.tokenizer.visual.safe_pickle import load_restricted_pickle
from cosmos_framework.data.tokenizer.visual.sample_identity import stateless_sample_occurrence_identity
from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
    TOKENIZER_PRESAMPLED_VIDEO_KEY as _TOKENIZER_PRESAMPLED_VIDEO_KEY,
)
from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
    TOKENIZER_VIDEO_MAX_POOLED_TOKENS_KEY as _TOKENIZER_VIDEO_MAX_POOLED_TOKENS_KEY,
)
from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
    TOKENIZER_VQA_VISUALS_KEY as _TOKENIZER_VQA_VISUALS_KEY,
)
from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
    _round_full_frame_resize_dimensions,
)
from cosmos_framework.datasets.reasoner.augmentors.floating_number_format import format_floating_number
from cosmos_framework.datasets.reasoner.augmentors.format_describe_anything import (
    augment_assistant_message,
    augment_user_prompt,
)
from cosmos_framework.datasets.reasoner.augmentors.format_hot_fixes import FormatHotFixes
from cosmos_framework.datasets.reasoner.augmentors.prompt_format import (
    REASONING_SUFFIX as VLM_REASONING_SUFFIX,
)
from cosmos_framework.datasets.reasoner.augmentors.timestamp import (
    augment_assistant_message as timestamp_augment_assistant_message,
)
from cosmos_framework.datasets.reasoner.augmentors.timestamp import (
    augment_user_prompt as timestamp_augment_user_prompt,
)
from cosmos_framework.datasets.reasoner.augmentors.timestamp import (
    markdown_to_list,
    timestamp_convertor,
)
from cosmos_framework.datasets.reasoner.augmentors.timestamp import (
    snap_timestamps_to_existing as timestamp_snap_timestamps_to_existing,
)
from cosmos_framework.datasets.reasoner.augmentors.timestamp_with_subject_tracking import (
    augment_assistant_message as timestamp_subject_augment_assistant_message,
)
from cosmos_framework.datasets.reasoner.augmentors.timestamp_with_subject_tracking import (
    augment_user_prompt as timestamp_subject_augment_user_prompt,
)
from cosmos_framework.datasets.reasoner.augmentors.timestamp_with_subject_tracking import (
    snap_timestamps_to_existing as timestamp_subject_snap_timestamps_to_existing,
)
from cosmos_framework.datasets.reasoner.augmentors.timestamp_without_end_time import (
    augment_assistant_message as timestamp_without_end_augment_assistant_message,
)
from cosmos_framework.datasets.reasoner.augmentors.timestamp_without_end_time import (
    augment_user_prompt as timestamp_without_end_augment_user_prompt,
)
from cosmos_framework.datasets.reasoner.augmentors.timestamp_without_end_time import (
    snap_timestamps_to_existing as timestamp_without_end_snap_timestamps_to_existing,
)

_IMAGE_PLACEHOLDER = "<image>"
_VIDEO_PLACEHOLDER = "<video>"
_DEFAULT_FLOATING_NUMBER_FORMAT_URL_PATTERNS = ("3d_grounding_av",)
_DEFAULT_DESCRIBE_ANYTHING_URL_PATTERNS = ("describe-anything-dataset",)
_DEFAULT_MULTI_IMAGE_TOTAL_BUDGET_URL_PATTERNS = (
    "cauldron_nlvr2",
    "cauldron_multihiertt",
    "MMDU",
    "mmdu",
    "cauldron_raven_2",
    "multi_page_ocr",
    "mgrounding",
    "refspatial_2d_choice",
    "refspatial_2d_reasoning",
)
_DEFAULT_TIMESTAMP_URL_PATTERNS = (
    "av_reasoning_localization",
    "tl_2dvlm",
    "tl_activitynet",
    "tl_agibot_fisheye",
    "tl_yt_cctv_warehouse",
)
_DEFAULT_TIMESTAMP_CAPTION_URL_PATTERNS = ("tl_2dvlm_recaption",)
_DEFAULT_TIMESTAMP_WITHOUT_END_URL_PATTERNS = ("tl_nexar",)
_DEFAULT_TIMESTAMP_SUBJECT_TRACKING_URL_PATTERNS = ("tl_plm_sav",)
_DEFAULT_TIMESTAMP_WITHOUT_AUGMENT_MESSAGE_URL_PATTERNS = ("rl_distill_tl_0729",)
_DEFAULT_APPLY_FORMAT_HOT_FIXES = True
_DEFAULT_VLM_TIMESTAMP_MIN_FPS = 2
_DEFAULT_VLM_TIMESTAMP_TARGET_FPS = 4.0
_DEFAULT_VLM_TIMESTAMP_MAX_VIDEO_TOKEN_LENGTH = 8192
_DEFAULT_VLM_TIMESTAMP_PROCESSOR_NAME = "TokenizerEncoder"
_DEFAULT_VLM_TIMESTAMP_PROCESSOR_MIN_HEIGHT_WIDTH = 64
_DEFAULT_VLM_TIMESTAMP_PROCESSOR_PATCH_SIZE = 16
_DEFAULT_VLM_TIMESTAMP_PROCESSOR_TEMPORAL_PATCH_SIZE = 1
_DEFAULT_VLM_TIMESTAMP_PROCESSOR_MERGE_SIZE = 2
_DEFAULT_VLM_TIMESTAMP_FRAME_MERGE_SIZE = 1
_DEFAULT_PLAIN_VIDEO_DECODE_LIKE_VLM = False
_DEFAULT_PLAIN_VIDEO_MIN_FPS = 2
_DEFAULT_PLAIN_VIDEO_MIN_TOKEN_LENGTH = 16
_ISOLATED_VIDEO_DECODE_RESPONSE_TIMEOUT_SECONDS = 75.0
_ISOLATED_VIDEO_DECODE_SHUTDOWN_TIMEOUT_SECONDS = 2.0
_ISOLATED_VIDEO_DECODE_NATIVE_THREADS = "2"
_ISOLATED_VIDEO_DECODE_SLOW_WARNING_SECONDS = 5.0
_ISOLATED_VIDEO_DECODE_MAX_ATTEMPTS = 2
_THINK_MARKERS = ("<think>", "</think>", "<reasoning>", "</reasoning>")
_THINKING_SPAN_PATTERN = re.compile(r"<(?:think|reasoning)>.*?</(?:think|reasoning)>", re.DOTALL | re.IGNORECASE)
_IMAGE_BYTES_TYPES = (bytes, bytearray, memoryview)
_JSON_GROUNDING_MARKERS = ("bbox_2d", "point_2d")
_UNSUPPORTED_GROUNDING_MARKERS = ("<ref>", "</ref>", "<box>", "</box>")
_LOGGER = logging.getLogger(__name__)
_GROUNDING_BBOX_2D_PATTERN = re.compile(
    r"[\"']bbox_2d[\"']\s*:\s*\[\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*"
    r"\]"
)
_GROUNDING_POINT_2D_PATTERN = re.compile(
    r"[\"']point_2d[\"']\s*:\s*\[\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*"
    r"\]"
)


class _DeterministicVideoDecodeError(ValueError):
    """Mark an exact media payload as deterministically undecodable."""


def _loads_json_if_needed(value: Any) -> Any:
    """Decode JSON bytes/strings when needed."""
    try:
        if isinstance(value, bytes):
            return json.loads(value.decode("utf-8"))
        if isinstance(value, str):
            return json.loads(value)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return value


def _loads_pickle_if_needed(value: Any) -> Any:
    """Decode passive legacy pickle bytes when needed."""
    if isinstance(value, bytes):
        try:
            return load_restricted_pickle(value)
        except Exception:
            return value
    return value


def _as_text(content: Any) -> str:
    """Convert VLM content item text into a plain string."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if content.get("type") == "text":
            return str(content.get("text", ""))
        return ""
    return str(content)


def _contains_thinking_text(value: Any) -> bool:
    """Return whether a row contains thinking-mode text."""
    if isinstance(value, str):
        return any(marker in value for marker in _THINK_MARKERS)
    if isinstance(value, dict):
        return any(_contains_thinking_text(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_thinking_text(item) for item in value)
    return False


def _contains_reasoning_content(value: Any) -> bool:
    """Return whether a nested conversation value contains reasoning_content."""
    if isinstance(value, dict):
        return "reasoning_content" in value or any(_contains_reasoning_content(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_reasoning_content(item) for item in value)
    return False


def _strip_thinking_value(value: Any) -> Any:
    """Remove explicit reasoning spans and reasoning_content fields."""
    if isinstance(value, str):
        return _THINKING_SPAN_PATTERN.sub("", value).strip()
    if isinstance(value, dict):
        return {key: _strip_thinking_value(item) for key, item in value.items() if key != "reasoning_content"}
    if isinstance(value, list):
        return [_strip_thinking_value(item) for item in value]
    return value


def _url_matches_patterns(sample: dict[str, Any], patterns: tuple[str, ...]) -> bool:
    """Return whether the WebDataset URL root matches any configured pattern."""
    if not patterns:
        return False
    url_info = sample.get("__url__")
    url_root = getattr(url_info, "root", None)
    if url_root is None:
        url_root = str(url_info) if url_info is not None else ""
    return any(pattern in str(url_root) for pattern in patterns)


def _format_floating_number_content(content: Any, decimal_places: int) -> Any:
    """Apply VLM FloatingNumberFormat semantics to one conversation content value."""
    if isinstance(content, str):
        return format_floating_number(content, decimal_places)
    if isinstance(content, list):
        formatted_content: list[Any] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                updated_item = dict(item)
                updated_item["text"] = format_floating_number(item["text"], decimal_places)
                formatted_content.append(updated_item)
            else:
                formatted_content.append(item)
        return formatted_content
    return content


def _format_floating_numbers_in_conversation(
    conversation: list[dict[str, Any]],
    *,
    decimal_places: int,
) -> list[dict[str, Any]]:
    """Apply runtime VLM FloatingNumberFormat to user/assistant text turns."""
    formatted_conversation: list[dict[str, Any]] = []
    for turn in conversation:
        updated_turn = dict(turn)
        role = turn.get("role", turn.get("from"))
        if role not in {"user", "human", "assistant", "gpt", "label"}:
            formatted_conversation.append(updated_turn)
            continue
        if "content" in turn:
            updated_turn["content"] = _format_floating_number_content(turn.get("content"), decimal_places)
        if "value" in turn and isinstance(turn.get("value"), str):
            updated_turn["value"] = format_floating_number(turn["value"], decimal_places)
        formatted_conversation.append(updated_turn)
    return formatted_conversation


def _copy_conversation_content(content: Any) -> Any:
    """Copy one VLM conversation content field without mutating the raw row."""
    if isinstance(content, list):
        return [dict(item) if isinstance(item, dict) else item for item in content]
    if isinstance(content, dict):
        return dict(content)
    return content


def _apply_format_hot_fixes_to_conversation(
    sample: dict[str, Any],
    conversation: list[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Apply VLM FormatHotFixes before tokenizer-specific conversion."""
    data_dict = dict(sample)
    data_dict["conversation"] = []
    for turn in conversation:
        updated_turn = dict(turn)
        if "content" in updated_turn:
            updated_turn["content"] = _copy_conversation_content(updated_turn["content"])
        data_dict["conversation"].append(updated_turn)

    fixed_data = FormatHotFixes()(data_dict)
    if fixed_data is None:
        return None
    fixed_conversation = fixed_data.get("conversation")
    if not isinstance(fixed_conversation, list):
        return conversation
    return fixed_conversation


def _conversation_content_text(content: Any) -> str:
    """Return text from a VLM conversation content field."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                text_parts.append(item)
        return "\n".join(part for part in text_parts if part).strip()
    return _as_text(content)


def _resolve_describe_anything_output_format(output_format: str) -> str:
    """Resolve VLM FormatDescribeAnything's random output-format aliases."""
    if output_format == "random":
        output_format = random.choice(
            [
                "dense_image_caption_per_subject",
                "caption_one_object",
                "location_and_caption_one_category",
            ]
        )
    if output_format == "dense_image_caption_per_subject":
        return random.choice(["dense_image_caption_json_per_subject", "dense_image_caption_plain_per_subject"])
    if output_format == "location_and_caption_one_category":
        return random.choice(["location_and_caption_json_one_category", "location_and_caption_plain_one_category"])
    return output_format


def _format_describe_anything_in_conversation(
    conversation: list[dict[str, Any]],
    *,
    output_format: str = "random",
) -> list[dict[str, Any]] | None:
    """Apply VLM FormatDescribeAnything text rewriting to one conversation."""
    formatted_conversation: list[dict[str, Any]] = []
    assistant_message: list[dict[str, Any]] | None = None
    resolved_output_format = _resolve_describe_anything_output_format(output_format)

    for turn in conversation:
        updated_turn = dict(turn)
        if "content" in updated_turn:
            updated_turn["content"] = _copy_conversation_content(updated_turn["content"])
        formatted_conversation.append(updated_turn)
        if assistant_message is None and _role_from_turn(updated_turn) == "gpt":
            assistant_message = markdown_to_list(_conversation_content_text(updated_turn.get("content", "")))
            if assistant_message is None:
                return None

    if assistant_message is None:
        return None
    assistant_message = sorted(assistant_message, key=lambda item: int(item["subject_id"]))
    if resolved_output_format == "caption_one_object":
        assistant_message = random.sample(assistant_message, 1)
    elif resolved_output_format in {
        "location_and_caption_json_one_category",
        "location_and_caption_plain_one_category",
    }:
        available_categories = list({item["category"] for item in assistant_message})
        category = random.choice(available_categories)
        assistant_message = [item for item in assistant_message if item["category"] == category]

    for turn in formatted_conversation:
        role = _role_from_turn(turn)
        if role == "system":
            turn["content"] = "You are a helpful assistant."
        elif role == "human":
            content = turn.get("content")
            if isinstance(content, list):
                updated_content: list[Any] = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        updated_item = dict(item)
                        updated_item["text"] = augment_user_prompt(assistant_message, resolved_output_format)
                        if updated_item["text"] is None:
                            return None
                        updated_content.append(updated_item)
                    else:
                        updated_content.append(item)
                turn["content"] = updated_content
            elif isinstance(content, str):
                user_prompt = augment_user_prompt(assistant_message, resolved_output_format)
                if user_prompt is None:
                    return None
                turn["content"] = user_prompt
            elif "value" in turn:
                user_prompt = augment_user_prompt(assistant_message, resolved_output_format)
                if user_prompt is None:
                    return None
                turn["value"] = user_prompt
        elif role == "gpt":
            turn["content"] = augment_assistant_message(assistant_message, resolved_output_format)
    return formatted_conversation


def _make_vlm_video_processor(
    *,
    name: str = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_NAME,
    min_height_width: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_MIN_HEIGHT_WIDTH,
    patch_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_PATCH_SIZE,
    temporal_patch_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_TEMPORAL_PATCH_SIZE,
    merge_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_MERGE_SIZE,
) -> SimpleNamespace:
    """Return the lightweight processor attributes VLM's video decoder needs."""
    if min_height_width <= 0 or patch_size <= 0 or temporal_patch_size <= 0 or merge_size <= 0:
        raise ValueError("VLM video processor geometry values must be positive.")
    return SimpleNamespace(
        name=name,
        min_height_width=min_height_width,
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        merge_size=merge_size,
        use_smart_resize=True,
    )


def _make_vlm_timestamp_processor(
    *,
    name: str = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_NAME,
    min_height_width: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_MIN_HEIGHT_WIDTH,
    patch_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_PATCH_SIZE,
    temporal_patch_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_TEMPORAL_PATCH_SIZE,
    merge_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_MERGE_SIZE,
) -> SimpleNamespace:
    """Return the video processor shim used by TimeStamp rows."""
    return _make_vlm_video_processor(
        name=name,
        min_height_width=min_height_width,
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        merge_size=merge_size,
    )


def _sampled_frame_timestamp(
    frame_index: int,
    fps: float,
    *,
    frame_count: int,
    timestamp_frame_merge_size: int,
) -> float:
    """Return the timestamp assigned to one sampled frame."""
    if fps <= 0:
        raise ValueError("Timestamp FPS must be positive.")
    if frame_count <= 0:
        raise ValueError("Timestamp frame count must be positive.")
    if timestamp_frame_merge_size <= 0:
        raise ValueError("Timestamp frame merge size must be positive.")
    if timestamp_frame_merge_size == 1:
        return frame_index / fps

    frame_index_start = frame_index // timestamp_frame_merge_size * timestamp_frame_merge_size
    frame_index_end = min(frame_index_start + timestamp_frame_merge_size - 1, frame_count - 1)
    timestamp_start = frame_index_start / fps
    timestamp_end = frame_index_end / fps
    timestamp = (timestamp_start + timestamp_end) / 2
    return float(f"{timestamp:.1f}")


def _sampled_video_timestamp_grid(
    *,
    frame_count: int,
    fps: float,
    timestamp_frame_merge_size: int,
) -> list[float]:
    """Return the timestamp grid used for overlay and GT timestamp snapping."""
    return [
        _sampled_frame_timestamp(
            frame_index,
            fps,
            frame_count=frame_count,
            timestamp_frame_merge_size=timestamp_frame_merge_size,
        )
        for frame_index in range(frame_count)
    ]


def _overlay_text_with_timestamp_grid(
    images: list[Image.Image],
    fps: float,
    *,
    timestamp_frame_merge_size: int,
    force_overlay_text: bool,
    border_height: int,
    font_size: int = 20,
    font_color: str = "white",
) -> tuple[list[Image.Image], list[float]]:
    """Overlay explicit tokenizer timestamp-grid text on sampled video frames."""
    timestamps = _sampled_video_timestamp_grid(
        frame_count=len(images),
        fps=fps,
        timestamp_frame_merge_size=timestamp_frame_merge_size,
    )
    if not force_overlay_text:
        return images, timestamps

    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", font_size)
    processed_images: list[Image.Image] = []
    timestamp_positions = max(1, timestamp_frame_merge_size)
    for frame_index, image in enumerate(images):
        width, height = image.size
        new_height = height + border_height * 2
        new_image = Image.new("RGB", (width, new_height), color="black")
        new_image.paste(image, (0, 0))

        draw = ImageDraw.Draw(new_image)
        text = f"{timestamps[frame_index]:.2f}s"
        try:
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
        except AttributeError:
            text_width, text_height = draw.textsize(text, font=font)

        position_index = frame_index % timestamp_positions
        section_width = max(1, width // timestamp_positions)
        section_center_x = position_index * section_width + section_width // 2
        text_x = max(0, min(section_center_x - text_width // 2, width - text_width))
        text_y = height + (border_height - text_height) // 2
        draw.text((text_x, text_y), text, fill=font_color, font=font)

        processed_images.append(new_image)

    return processed_images, timestamps


def _video_key_with_extension(media_ref: str) -> str:
    """Return a VLM decoder key with a recognized video extension."""
    lower_media_ref = media_ref.lower()
    if lower_media_ref.endswith((".mp4", ".avi", ".webm", ".mov")):
        return media_ref
    return f"{media_ref}.mp4"


class _VideoDecodeWorkerProcess(Protocol):
    """Process operations needed by the isolated video decoder."""

    def poll(self) -> int | None: ...

    def wait(self, timeout: float | None = None) -> int: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...


def _open_isolated_video_result_fd() -> int:
    """Return one private anonymous regular file for large decoded frames."""
    if hasattr(os, "memfd_create"):
        result_fd = os.memfd_create("tokenizer-vqa-video-frames", flags=getattr(os, "MFD_CLOEXEC", 0))
    else:
        with tempfile.TemporaryFile(prefix="tokenizer-vqa-video-frames-") as temporary_file:
            result_fd = os.dup(temporary_file.fileno())
    os.fchmod(result_fd, 0o600)
    return result_fd


def _isolated_video_decode_max_result_bytes(
    processor: SimpleNamespace,
    *,
    max_video_token_length: int,
    random_augmentation: bool,
) -> int:
    """Return the exact conservative byte bound for decoder RGB output."""
    token_limit = max_video_token_length
    if random_augmentation:
        token_limit = math.ceil(token_limit * 1.25)
    merged_patch_size = int(processor.patch_size) * int(processor.merge_size)
    temporal_patch_size = int(processor.temporal_patch_size)
    max_pixels = token_limit * merged_patch_size**2 * temporal_patch_size
    min_pixels_per_frame = _DEFAULT_PLAIN_VIDEO_MIN_TOKEN_LENGTH * merged_patch_size**2 * temporal_patch_size
    max_frames = max_pixels // int(processor.min_height_width) ** 2 // temporal_patch_size
    max_total_pixels = max(max_pixels, max_frames * min_pixels_per_frame)
    return max_total_pixels * 3


def _start_isolated_video_decode_worker() -> tuple[_VideoDecodeWorkerProcess, Connection, int]:
    """Exec one clean decoder service and return its channel and result file."""
    worker_path = Path(__file__).with_name("vlm_video_decode_worker.py")
    worker_env = os.environ.copy()
    worker_env.update(
        {
            "OMP_NUM_THREADS": "1",
            "TORCH_NUM_THREADS": _ISOLATED_VIDEO_DECODE_NATIVE_THREADS,
        }
    )
    parent_socket, child_socket = socket.socketpair()
    result_fd = _open_isolated_video_result_fd()
    process: subprocess.Popen[bytes] | None = None
    try:
        process = subprocess.Popen(
            [
                sys.executable,
                str(worker_path),
                "--connection-fd",
                str(child_socket.fileno()),
                "--output-fd",
                str(result_fd),
            ],
            stdin=subprocess.DEVNULL,
            pass_fds=(child_socket.fileno(), result_fd),
            close_fds=True,
            env=worker_env,
        )
        connection = Connection(parent_socket.detach())
    except Exception:
        parent_socket.close()
        os.close(result_fd)
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=_ISOLATED_VIDEO_DECODE_SHUTDOWN_TIMEOUT_SECONDS)
        raise
    finally:
        child_socket.close()
    if process is None:
        raise AssertionError("Isolated video decoder process was not created.")
    return process, connection, result_fd


def _validate_isolated_video_decode_timing(value: Any) -> dict[str, int | float]:
    """Validate phase timing and geometry returned by the private decoder."""
    integer_fields = {
        "chunk_count",
        "sampled_frame_count",
        "source_chunk_size",
        "source_frame_count",
        "source_height",
        "source_width",
    }
    seconds_fields = {
        "decoder_init_seconds",
        "frame_fetch_seconds",
        "planning_seconds",
        "resize_copy_seconds",
        "result_write_seconds",
        "total_seconds",
    }
    expected_fields = integer_fields | seconds_fields
    if not isinstance(value, dict) or set(value) != expected_fields:
        raise RuntimeError("Isolated video decoder returned malformed phase timing.")
    timing: dict[str, int | float] = {}
    for field_name in sorted(integer_fields):
        field_value = value[field_name]
        if isinstance(field_value, bool) or not isinstance(field_value, int) or field_value <= 0:
            raise RuntimeError(f"Isolated video decoder returned invalid timing field {field_name}={field_value!r}.")
        timing[field_name] = field_value
    for field_name in sorted(seconds_fields):
        field_value = value[field_name]
        if (
            isinstance(field_value, bool)
            or not isinstance(field_value, int | float)
            or not math.isfinite(field_value)
            or field_value < 0
        ):
            raise RuntimeError(f"Isolated video decoder returned invalid timing field {field_name}={field_value!r}.")
        timing[field_name] = float(field_value)
    return timing


class _IsolatedVideoDecodeClient:
    """Bounded client for a clean decoder service owned by one DataLoader worker."""

    process: _VideoDecodeWorkerProcess | None
    connection: Connection | None
    result_fd: int | None

    def __init__(self) -> None:
        self.process = None
        self.connection = None
        self.result_fd = None

    def _ensure_worker(self) -> tuple[_VideoDecodeWorkerProcess, Connection, int]:
        if self.process is not None and self.connection is not None and self.result_fd is not None:
            if self.process.poll() is None:
                return self.process, self.connection, self.result_fd
            self._stop_worker(graceful=False)
        self.process, self.connection, self.result_fd = _start_isolated_video_decode_worker()
        return self.process, self.connection, self.result_fd

    def _stop_worker(self, *, graceful: bool) -> None:
        process = self.process
        connection = self.connection
        result_fd = self.result_fd
        self.process = None
        self.connection = None
        self.result_fd = None
        if process is None:
            if connection is not None:
                connection.close()
            if result_fd is not None:
                os.close(result_fd)
            return
        try:
            if connection is not None:
                if graceful and process.poll() is None:
                    try:
                        connection.send({"operation": "shutdown"})
                    except (BrokenPipeError, EOFError, OSError):
                        pass
                connection.close()
            if process.poll() is None:
                try:
                    process.wait(timeout=_ISOLATED_VIDEO_DECODE_SHUTDOWN_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=_ISOLATED_VIDEO_DECODE_SHUTDOWN_TIMEOUT_SECONDS)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=_ISOLATED_VIDEO_DECODE_SHUTDOWN_TIMEOUT_SECONDS)
        finally:
            if result_fd is not None:
                os.close(result_fd)

    def decode(
        self,
        payload: bytes,
        *,
        media_ref: str,
        processor: SimpleNamespace,
        min_fps_thres: int,
        target_fps: float,
        max_video_token_length: int,
        random_augmentation: bool,
        frame_count_random_range: list[int] | None,
    ) -> dict[str, Any] | None:
        """Decode exact bytes, retrying operational failures without advancing the sample."""
        python_random_state = random.getstate()
        for attempt in range(1, _ISOLATED_VIDEO_DECODE_MAX_ATTEMPTS + 1):
            try:
                return self._decode_once(
                    payload,
                    media_ref=media_ref,
                    processor=processor,
                    min_fps_thres=min_fps_thres,
                    target_fps=target_fps,
                    max_video_token_length=max_video_token_length,
                    random_augmentation=random_augmentation,
                    frame_count_random_range=frame_count_random_range,
                    python_random_state=python_random_state,
                )
            except _DeterministicVideoDecodeError:
                raise
            except Exception as error:
                self._stop_worker(graceful=False)
                if attempt == _ISOLATED_VIDEO_DECODE_MAX_ATTEMPTS:
                    raise RuntimeError(
                        "Isolated video decoding failed operationally for the exact payload after "
                        f"{_ISOLATED_VIDEO_DECODE_MAX_ATTEMPTS} attempts; refusing to advance the dataset sample."
                    ) from error
                media_ref_fingerprint = hashlib.blake2b(
                    media_ref.encode("utf-8"),
                    digest_size=8,
                    person=b"vqa-video-ref",
                ).hexdigest()
                _LOGGER.warning(
                    "TOKENIZER_RETRY_ISOLATED_VIDEO_DECODE %s",
                    json.dumps(
                        {
                            "attempt": attempt,
                            "error_type": type(error).__name__,
                            "media_payload_bytes": len(payload),
                            "media_ref_fingerprint": media_ref_fingerprint,
                            "schema_version": 1,
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    ),
                )
        raise AssertionError("Isolated video decode attempt loop exited unexpectedly.")

    def _decode_once(
        self,
        payload: bytes,
        *,
        media_ref: str,
        processor: SimpleNamespace,
        min_fps_thres: int,
        target_fps: float,
        max_video_token_length: int,
        random_augmentation: bool,
        frame_count_random_range: list[int] | None,
        python_random_state: tuple[Any, ...],
    ) -> dict[str, Any] | None:
        """Run one isolated decode attempt for an immutable payload and RNG state."""
        client_started = time.monotonic()
        worker_reused = self.process is not None and self.process.poll() is None
        worker_start_started = time.monotonic()
        process, connection, result_fd = self._ensure_worker()
        worker_start_seconds = time.monotonic() - worker_start_started
        max_result_bytes = _isolated_video_decode_max_result_bytes(
            processor,
            max_video_token_length=max_video_token_length,
            random_augmentation=random_augmentation,
        )
        request = {
            "operation": "decode",
            "payload": payload,
            "media_ref": _video_key_with_extension(media_ref),
            "processor": {
                "name": processor.name,
                "min_height_width": int(processor.min_height_width),
                "patch_size": int(processor.patch_size),
                "temporal_patch_size": int(processor.temporal_patch_size),
                "merge_size": int(processor.merge_size),
                "use_smart_resize": bool(processor.use_smart_resize),
            },
            "min_fps_thres": min_fps_thres,
            "target_fps": target_fps,
            "max_video_token_length": max_video_token_length,
            "max_result_bytes": max_result_bytes,
            "random_augmentation": random_augmentation,
            "frame_count_random_range": frame_count_random_range,
            "python_random_state": python_random_state,
        }
        request_send_started = time.monotonic()
        try:
            connection.send(request)
        except (BrokenPipeError, EOFError, OSError) as error:
            self._stop_worker(graceful=False)
            raise IOError("Isolated video decoder request channel failed.") from error
        request_send_seconds = time.monotonic() - request_send_started
        response_wait_started = time.monotonic()
        if not connection.poll(_ISOLATED_VIDEO_DECODE_RESPONSE_TIMEOUT_SECONDS):
            self._stop_worker(graceful=False)
            raise TimeoutError(
                "Isolated video decoder did not respond within "
                f"{_ISOLATED_VIDEO_DECODE_RESPONSE_TIMEOUT_SECONDS:.0f} seconds."
            )
        response_wait_seconds = time.monotonic() - response_wait_started
        response_receive_started = time.monotonic()
        try:
            response = connection.recv()
        except (EOFError, OSError) as error:
            exit_code = process.poll()
            self._stop_worker(graceful=False)
            raise IOError(f"Isolated video decoder exited before responding (exit_code={exit_code!r}).") from error
        response_receive_seconds = time.monotonic() - response_receive_started
        if not isinstance(response, dict) or response.get("ok") is not True:
            error_type = response.get("error_type") if isinstance(response, dict) else type(response).__name__
            error_message = response.get("error") if isinstance(response, dict) else repr(response)
            if error_type == "ValueError":
                raise _DeterministicVideoDecodeError(
                    f"Isolated video decoder rejected the exact payload: {error_message}"
                )
            if error_type == "TimeoutError":
                raise TimeoutError(f"Isolated video decoder timed out: {error_message}")
            raise RuntimeError(f"Isolated video decoder failed with {error_type}: {error_message}")
        try:
            random.setstate(response["python_random_state"])
        except (KeyError, TypeError, ValueError) as error:
            self._stop_worker(graceful=False)
            raise RuntimeError("Isolated video decoder returned an invalid Python RNG state.") from error
        decoded = response.get("decoded")
        if decoded is None:
            return None
        if not isinstance(decoded, dict) or set(decoded) != {"fps", "nbytes", "shape", "timing"}:
            self._stop_worker(graceful=False)
            raise RuntimeError("Isolated video decoder returned malformed decoded data.")
        fps = decoded["fps"]
        shape = decoded["shape"]
        nbytes = decoded["nbytes"]
        worker_timing = _validate_isolated_video_decode_timing(decoded["timing"])
        if (
            not isinstance(shape, list)
            or len(shape) != 4
            or any(
                isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0 for dimension in shape
            )
        ):
            self._stop_worker(graceful=False)
            raise RuntimeError("Isolated video decoder returned an invalid frame shape.")
        if shape[-1] != 3:
            self._stop_worker(graceful=False)
            raise RuntimeError("Isolated video decoder did not return RGB THWC frames.")
        expected_nbytes = math.prod(shape)
        if (
            isinstance(nbytes, bool)
            or not isinstance(nbytes, int)
            or nbytes != expected_nbytes
            or nbytes > max_result_bytes
        ):
            self._stop_worker(graceful=False)
            raise RuntimeError("Isolated video decoder returned an invalid frame byte count.")
        result_stat = os.fstat(result_fd)
        if not stat.S_ISREG(result_stat.st_mode) or result_stat.st_size != nbytes:
            self._stop_worker(graceful=False)
            raise RuntimeError("Isolated video decoder result file size differs from its response metadata.")
        if isinstance(fps, bool) or not isinstance(fps, int | float) or not math.isfinite(fps) or fps <= 0:
            self._stop_worker(graceful=False)
            raise RuntimeError(f"Isolated video decoder returned invalid fps {fps!r}.")
        result_copy_started = time.monotonic()
        with mmap.mmap(result_fd, nbytes, access=mmap.ACCESS_READ) as mapped_frames:
            frames = np.ndarray(tuple(shape), dtype=np.uint8, buffer=mapped_frames).copy()
        result_copy_seconds = time.monotonic() - result_copy_started
        client_total_seconds = time.monotonic() - client_started
        if client_total_seconds >= _ISOLATED_VIDEO_DECODE_SLOW_WARNING_SECONDS:
            media_ref_fingerprint = hashlib.blake2b(
                media_ref.encode("utf-8"),
                digest_size=8,
                person=b"vqa-video-ref",
            ).hexdigest()
            diagnostic: dict[str, Any] = {
                "client_total_seconds": client_total_seconds,
                "media_payload_bytes": len(payload),
                "media_ref_fingerprint": media_ref_fingerprint,
                "request_send_seconds": request_send_seconds,
                "response_receive_seconds": response_receive_seconds,
                "response_wait_seconds": response_wait_seconds,
                "result_copy_seconds": result_copy_seconds,
                "schema_version": 1,
                "worker_reused": worker_reused,
                "worker_start_seconds": worker_start_seconds,
                "worker_timing": worker_timing,
            }
            _LOGGER.warning(
                "TOKENIZER_SLOW_ISOLATED_VIDEO_DECODE %s",
                json.dumps(diagnostic, sort_keys=True, separators=(",", ":"), allow_nan=False),
            )
        videos = torch.from_numpy(frames).permute(3, 0, 1, 2)  # [3,T,H,W]
        return {"videos": videos, "fps": float(fps)}

    def close(self) -> None:
        """Stop the decoder service and release its private channel."""
        self._stop_worker(graceful=True)

    def __del__(self) -> None:
        """Best-effort cleanup after an interrupted DataLoader worker."""
        try:
            self._stop_worker(graceful=False)
        except Exception:
            pass


_ISOLATED_VIDEO_DECODE_CLIENT: _IsolatedVideoDecodeClient | None = None
_ISOLATED_VIDEO_DECODE_CLIENT_PID: int | None = None


def _get_isolated_video_decode_client() -> _IsolatedVideoDecodeClient:
    """Return the decoder client owned by this exact process."""
    global _ISOLATED_VIDEO_DECODE_CLIENT, _ISOLATED_VIDEO_DECODE_CLIENT_PID
    process_id = os.getpid()
    if _ISOLATED_VIDEO_DECODE_CLIENT is None or _ISOLATED_VIDEO_DECODE_CLIENT_PID != process_id:
        if _ISOLATED_VIDEO_DECODE_CLIENT is not None:
            _ISOLATED_VIDEO_DECODE_CLIENT.close()
        _ISOLATED_VIDEO_DECODE_CLIENT = _IsolatedVideoDecodeClient()
        _ISOLATED_VIDEO_DECODE_CLIENT_PID = process_id
    return _ISOLATED_VIDEO_DECODE_CLIENT


def _pil_frames_from_payload(
    video_payload: Any,
    *,
    video_layout: str | None = None,
) -> list[Image.Image] | None:
    """Convert already-decoded video frames to PIL images."""
    video_payload = _loads_pickle_if_needed(video_payload)
    if isinstance(video_payload, dict):
        nested_layout = video_payload.get(_PREDECODED_VIDEO_LAYOUT_KEY, video_layout)
        if "videos" in video_payload:
            return _pil_frames_from_payload(video_payload["videos"], video_layout=nested_layout)
        if "video" in video_payload:
            return _pil_frames_from_payload(video_payload["video"], video_layout=nested_layout)
    if isinstance(video_payload, Image.Image):
        return [video_payload.convert("RGB")]
    if isinstance(video_payload, np.ndarray):
        video_payload = torch.from_numpy(np.asarray(video_payload).copy())  # common video tensor layout
    if isinstance(video_payload, torch.Tensor):
        try:
            video = normalize_predecoded_video_tensor(video_payload, layout=video_layout)  # [T,H,W,3]
        except (TypeError, ValueError, RuntimeError):
            return None
        return [Image.fromarray(frame.numpy()).convert("RGB") for frame in video]
    if isinstance(video_payload, (list, tuple)):
        frames: list[Image.Image] = []
        for frame in video_payload:
            if isinstance(frame, Image.Image):
                frames.append(frame.convert("RGB"))
            elif isinstance(frame, _IMAGE_BYTES_TYPES):
                frames.append(Image.open(io.BytesIO(bytes(frame))).convert("RGB"))
            else:
                converted_frames = _pil_frames_from_payload(frame, video_layout=video_layout)
                if converted_frames is None or len(converted_frames) != 1:
                    return None
                frames.append(converted_frames[0])
        return frames
    return None


def _video_payload_duration_seconds(video_payload: Any) -> float | None:
    """Return source duration for row-budget weighting, or ``None`` for equal fallback."""
    video_payload = _loads_pickle_if_needed(video_payload)
    if isinstance(video_payload, dict):
        payload_key = "videos" if "videos" in video_payload else "video" if "video" in video_payload else None
        if payload_key is not None:
            nested_payload = _loads_pickle_if_needed(video_payload[payload_key])
            frames = _pil_frames_from_payload(video_payload)
            try:
                fps = float(video_payload["fps"])
            except (KeyError, TypeError, ValueError):
                return _video_payload_duration_seconds(nested_payload)
            if frames and math.isfinite(fps) and fps > 0.0:
                return len(frames) / fps
            return _video_payload_duration_seconds(nested_payload)
    if isinstance(video_payload, _IMAGE_BYTES_TYPES):
        try:
            metadata = probe_video(bytes(video_payload), num_threads=1)
        except Exception:
            return None
        if metadata.num_frames <= 0 or not math.isfinite(metadata.average_fps) or metadata.average_fps <= 0.0:
            return None
        return metadata.num_frames / metadata.average_fps
    # A bare frame list has no timebase; frame count is not source duration.
    return None


def _resize_predecoded_video_frames_to_token_budget(
    frames: list[Image.Image],
    *,
    processor: SimpleNamespace,
    max_video_token_length: int,
) -> list[Image.Image] | None:
    """Align predecoded frames before complete-frame token capping."""
    if not frames:
        return None
    source_width, source_height = frames[0].size
    if any(frame.size != (source_width, source_height) for frame in frames):
        return None
    resized_height, resized_width = resolve_predecoded_video_frame_size(
        source_height,
        source_width,
        frame_count=len(frames),
        max_video_tokens=max_video_token_length,
        min_video_tokens=_DEFAULT_PLAIN_VIDEO_MIN_TOKEN_LENGTH,
        patch_size=int(processor.patch_size),
        temporal_patch_size=int(processor.temporal_patch_size),
        merge_size=int(processor.merge_size),
    )
    if (resized_width, resized_height) == (source_width, source_height):
        return frames
    frame_arrays = [np.asarray(frame.convert("RGB"), dtype=np.uint8) for frame in frames]
    video = torch.from_numpy(np.stack(frame_arrays, axis=0).copy())  # [T,H,W,3]
    resized_video = resize_predecoded_video_tensor(
        video,
        height=resized_height,
        width=resized_width,
    )  # [T,H',W',3]
    return [Image.fromarray(frame.numpy()).convert("RGB") for frame in resized_video]


def _decode_video_payload_like_vlm(
    video_payload: Any,
    *,
    media_ref: str,
    processor: SimpleNamespace,
    target_fps: float,
    max_video_token_length: int,
    random_augmentation: bool,
    frame_count_random_range: list[int] | None,
    min_fps_thres: int = _DEFAULT_VLM_TIMESTAMP_MIN_FPS,
    resize_predecoded_to_token_budget: bool = False,
    isolated_video_decode: bool = False,
) -> dict[str, Any] | None:
    """Decode a video payload with VLM's Qwen video sampling policy."""
    video_payload = _loads_pickle_if_needed(video_payload)
    if isinstance(video_payload, dict) and ("videos" in video_payload or "video" in video_payload):
        payload_key = "videos" if "videos" in video_payload else "video"
        nested_payload = _loads_pickle_if_needed(video_payload[payload_key])
        frames = _pil_frames_from_payload(video_payload)
        nested_fps = nested_payload.get("fps") if isinstance(nested_payload, dict) else None
        fps_value = video_payload.get("fps", nested_fps)
        if frames and fps_value is not None:
            try:
                fps = float(fps_value)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(fps) or fps <= 0.0:
                return None
            if resize_predecoded_to_token_budget:
                frames = _resize_predecoded_video_frames_to_token_budget(
                    frames,
                    processor=processor,
                    max_video_token_length=max_video_token_length,
                )
                if frames is None:
                    return None
            return {"videos": frames, "fps": fps}
        video_payload = nested_payload

    frames = _pil_frames_from_payload(video_payload)
    if frames:
        if resize_predecoded_to_token_budget:
            frames = _resize_predecoded_video_frames_to_token_budget(
                frames,
                processor=processor,
                max_video_token_length=max_video_token_length,
            )
            if frames is None:
                return None
        # Bare frame payloads have no timebase. Keep the historical synthetic
        # 1 FPS value for timestamps, but exclude it from duration weighting.
        return {"videos": frames, "fps": 1.0}

    if isinstance(video_payload, (bytes, bytearray, memoryview)):
        if isolated_video_decode:
            decoded_video = _get_isolated_video_decode_client().decode(
                bytes(video_payload),
                media_ref=str(media_ref),
                processor=processor,
                min_fps_thres=min_fps_thres,
                target_fps=target_fps,
                max_video_token_length=max_video_token_length,
                random_augmentation=random_augmentation,
                frame_count_random_range=frame_count_random_range,
            )
        else:
            from cosmos_framework.datasets.reasoner.video_decoder_qwen import _video_decoder_qwen_func

            decoder = cast(Any, _video_decoder_qwen_func)
            decoded_video = decoder(
                key=_video_key_with_extension(str(media_ref)),
                data=bytes(video_payload),
                processor=processor,
                min_fps_thres=min_fps_thres,
                max_fps_thres=60,
                target_fps=target_fps,
                max_video_token_length=max_video_token_length,
                random_augmentation=random_augmentation,
                frame_count_random_range=frame_count_random_range,
            )
        if decoded_video is None:
            return None
        try:
            decoded_frames = normalize_predecoded_video_tensor(
                decoded_video["videos"],
                layout="cthw",
            )  # [T,H,W,3]
        except (KeyError, TypeError, ValueError, RuntimeError):
            return None
        return {
            "videos": [Image.fromarray(frame.numpy()).convert("RGB") for frame in decoded_frames],
            "fps": decoded_video["fps"],
        }

    return None


def _timestamp_media_and_grid_from_sample(
    sample: dict[str, Any],
    *,
    media_key: str,
    min_fps_thres: int,
    target_fps: float,
    max_video_token_length: int,
    random_augmentation: bool,
    frame_count_random_range: list[int] | None,
    force_overlay_text: bool,
    processor_name: str,
    processor_min_height_width: int,
    processor_patch_size: int,
    processor_temporal_patch_size: int,
    processor_merge_size: int,
    timestamp_frame_merge_size: int,
    isolated_video_decode: bool,
) -> tuple[dict[str, Any], list[float]] | None:
    """Run the VLM BytesToMedia + TimeStamp video path for temporal rows."""
    media = _loads_pickle_if_needed(sample.get(media_key))
    if not isinstance(media, dict):
        return None

    processor = _make_vlm_timestamp_processor(
        name=processor_name,
        min_height_width=processor_min_height_width,
        patch_size=processor_patch_size,
        temporal_patch_size=processor_temporal_patch_size,
        merge_size=processor_merge_size,
    )
    updated_media = dict(media)
    video_items = [
        (media_ref, video_payload)
        for media_ref, video_payload in media.items()
        if "video" in str(media_ref).lower() or _is_video_payload(video_payload)
    ]
    # Temporal-label rewriting has one shared timestamp grid. Multiple videos
    # require label-to-video identity that these specialized datasets do not
    # provide, so keep this route fail-closed while plain VQA supports them.
    if len(video_items) != 1:
        return None
    timestamps: list[float] | None = None
    processed_video_count = 0
    for media_ref, video_payload in video_items:
        decoded_payload = _decode_video_payload_like_vlm(
            video_payload,
            media_ref=str(media_ref),
            processor=processor,
            min_fps_thres=min_fps_thres,
            target_fps=target_fps,
            max_video_token_length=max_video_token_length,
            random_augmentation=random_augmentation,
            frame_count_random_range=frame_count_random_range,
            isolated_video_decode=isolated_video_decode,
        )
        if decoded_payload is None:
            return None
        video_frames, timestamps = _overlay_text_with_timestamp_grid(
            decoded_payload["videos"],
            decoded_payload["fps"],
            timestamp_frame_merge_size=timestamp_frame_merge_size,
            force_overlay_text=force_overlay_text,
            border_height=processor.patch_size * processor.merge_size,
        )
        updated_media[media_ref] = {
            "videos": video_frames,
            "fps": decoded_payload["fps"],
            _TOKENIZER_PRESAMPLED_VIDEO_KEY: True,
            _TOKENIZER_VIDEO_MAX_POOLED_TOKENS_KEY: int(max_video_token_length),
        }
        processed_video_count += 1

    if processed_video_count == 0 or timestamps is None:
        return None
    return updated_media, timestamps


def _decode_plain_video_payload_like_vlm(
    video_payload: Any,
    *,
    media_ref: str,
    processor: SimpleNamespace,
    target_fps: float,
    max_video_token_length: int,
    random_augmentation: bool,
    frame_count_random_range: list[int] | None,
    min_fps_thres: int = _DEFAULT_PLAIN_VIDEO_MIN_FPS,
    isolated_video_decode: bool = False,
) -> dict[str, Any] | None:
    """Decode one ordinary video QA/caption payload through VLM's video sampler."""
    decoded_payload = _decode_video_payload_like_vlm(
        video_payload,
        media_ref=media_ref,
        processor=processor,
        target_fps=target_fps,
        max_video_token_length=max_video_token_length,
        random_augmentation=random_augmentation,
        frame_count_random_range=frame_count_random_range,
        min_fps_thres=min_fps_thres,
        resize_predecoded_to_token_budget=True,
        isolated_video_decode=isolated_video_decode,
    )
    if decoded_payload is None:
        return None
    decoded_payload[_TOKENIZER_PRESAMPLED_VIDEO_KEY] = True
    decoded_payload[_TOKENIZER_VIDEO_MAX_POOLED_TOKENS_KEY] = int(max_video_token_length)
    return decoded_payload


def _replace_turn_text(turn: dict[str, Any], text: str) -> None:
    """Replace the text field in a VLM turn while preserving media references."""
    content = turn.get("content")
    if isinstance(content, list):
        updated_content: list[Any] = []
        replaced = False
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and not replaced:
                updated_item = dict(item)
                updated_item["text"] = text
                updated_content.append(updated_item)
                replaced = True
            else:
                updated_content.append(item)
        if not replaced:
            updated_content.append({"type": "text", "text": text})
        turn["content"] = updated_content
    elif "content" in turn:
        turn["content"] = text
    else:
        turn["value"] = text


def _assistant_text_from_turn(turn: dict[str, Any]) -> str:
    """Read assistant text from a VLM turn for timestamp JSON parsing."""
    return _conversation_content_text(turn.get("content", turn.get("value", "")))


def _resolve_base_timestamp_output_format(output_format: str) -> str:
    """Resolve VLM TimeStamp output aliases for deterministic adapter handling."""
    if output_format == "random":
        output_format = random.choice(["dense_video_caption", "temporal_localization", "temporal_caption"])
    if output_format == "caption":
        output_format = random.choice(["dense_video_caption", "temporal_caption"])
    if output_format == "dense_video_caption":
        return random.choice(
            [
                "dense_video_caption_json",
                "dense_video_caption_plain",
                "dense_video_caption_json_with_types",
                "dense_video_caption_plain_with_types",
            ]
        )
    if output_format == "temporal_localization":
        return random.choice(["temporal_localization_plain", "temporal_localization_json"])
    return output_format


def _resolve_without_end_timestamp_output_format(output_format: str) -> str:
    """Resolve VLM TimeStampWithoutEndTime output aliases."""
    if output_format == "random":
        output_format = random.choice(["dense_video_caption", "temporal_localization", "temporal_caption"])
    if output_format == "dense_video_caption":
        return random.choice(["dense_video_caption_json", "dense_video_caption_plain"])
    if output_format == "temporal_localization":
        return random.choice(["single_event_localization", "multiple_events_localization_json"])
    return output_format


def _resolve_subject_timestamp_output_format(output_format: str) -> str:
    """Resolve VLM TimeStampWithSubjectTracking output aliases."""
    if output_format == "random":
        output_format = random.choice(
            [
                "dense_video_caption_per_subject",
                "dense_video_caption_one_subject",
                "temporal_location_subject",
                "temporal_caption_subject",
            ]
        )
    if output_format == "dense_video_caption_per_subject":
        return random.choice(["dense_video_caption_json_per_subject", "dense_video_caption_plain_per_subject"])
    if output_format == "dense_video_caption_one_subject":
        return random.choice(["dense_video_caption_json_one_subject", "dense_video_caption_plain_one_subject"])
    if output_format == "temporal_location_subject":
        return random.choice(["temporal_location_subject_plain", "temporal_location_subject_json"])
    return output_format


def _resolve_timestamp_format(timestamp_format: str) -> str:
    """Resolve VLM TimeStamp timestamp-format aliases."""
    if timestamp_format == "random":
        return random.choice(list(timestamp_convertor.keys()))
    return timestamp_format


def _format_timestamp_in_conversation(
    conversation: list[dict[str, Any]],
    *,
    timestamps: list[float],
    output_format: str,
    timestamp_format: str,
) -> list[dict[str, Any]] | None:
    """Apply VLM TimeStamp text rewriting from sampled-frame timestamps."""
    formatted_conversation = [dict(turn) for turn in conversation]
    assistant_message: list[dict[str, Any]] | None = None
    resolved_output_format = _resolve_base_timestamp_output_format(output_format)
    resolved_timestamp_format = _resolve_timestamp_format(timestamp_format)
    for turn in formatted_conversation:
        if _role_from_turn(turn) == "gpt":
            assistant_message = markdown_to_list(_assistant_text_from_turn(turn))
            assistant_message = timestamp_snap_timestamps_to_existing(assistant_message, timestamps)
            break
    if assistant_message is None:
        return None
    if "types" in resolved_output_format:
        for item in assistant_message:
            if "type" not in item:
                resolved_output_format = random.choice(["dense_video_caption_json", "dense_video_caption_plain"])
                break
    if resolved_output_format in {"temporal_localization_plain", "temporal_localization_json", "temporal_caption"}:
        assistant_message = random.sample(assistant_message, 1)

    for turn in formatted_conversation:
        role = _role_from_turn(turn)
        if role == "system":
            _replace_turn_text(turn, "You are a helpful assistant.")
        elif role == "human":
            _replace_turn_text(
                turn,
                timestamp_augment_user_prompt(assistant_message, resolved_output_format, resolved_timestamp_format),
            )
        elif role == "gpt":
            _replace_turn_text(
                turn,
                timestamp_augment_assistant_message(
                    assistant_message, resolved_output_format, resolved_timestamp_format
                ),
            )
    return formatted_conversation


def _format_timestamp_without_end_in_conversation(
    conversation: list[dict[str, Any]],
    *,
    timestamps: list[float],
    output_format: str,
    timestamp_format: str,
) -> list[dict[str, Any]] | None:
    """Apply VLM TimeStampWithoutEndTime text rewriting from sampled-frame timestamps."""
    formatted_conversation = [dict(turn) for turn in conversation]
    assistant_message: list[dict[str, Any]] | None = None
    resolved_output_format = _resolve_without_end_timestamp_output_format(output_format)
    resolved_timestamp_format = _resolve_timestamp_format(timestamp_format)
    for turn in formatted_conversation:
        if _role_from_turn(turn) == "gpt":
            assistant_message = markdown_to_list(_assistant_text_from_turn(turn))
            assistant_message = timestamp_without_end_snap_timestamps_to_existing(assistant_message, timestamps)
            break
    if assistant_message is None:
        return None
    for item in assistant_message:
        item.pop("end", None)
    if resolved_output_format in {"single_event_localization", "temporal_caption"}:
        assistant_message = random.sample(assistant_message, 1)
    elif resolved_output_format == "multiple_events_localization_json":
        assistant_message = random.sample(assistant_message, min(len(assistant_message), random.randint(1, 5)))
        random.shuffle(assistant_message)

    for turn in formatted_conversation:
        role = _role_from_turn(turn)
        if role == "system":
            _replace_turn_text(turn, "You are a helpful assistant.")
        elif role == "human":
            _replace_turn_text(
                turn,
                timestamp_without_end_augment_user_prompt(
                    assistant_message,
                    resolved_output_format,
                    resolved_timestamp_format,
                ),
            )
        elif role == "gpt":
            _replace_turn_text(
                turn,
                timestamp_without_end_augment_assistant_message(
                    assistant_message,
                    resolved_output_format,
                    resolved_timestamp_format,
                ),
            )
    return formatted_conversation


def _format_timestamp_subject_tracking_in_conversation(
    conversation: list[dict[str, Any]],
    *,
    timestamps: list[float],
    output_format: str,
    timestamp_format: str,
) -> list[dict[str, Any]] | None:
    """Apply VLM TimeStampWithSubjectTracking text rewriting from sampled-frame timestamps."""
    formatted_conversation = [dict(turn) for turn in conversation]
    assistant_message: list[dict[str, Any]] | None = None
    resolved_output_format = _resolve_subject_timestamp_output_format(output_format)
    resolved_timestamp_format = _resolve_timestamp_format(timestamp_format)
    for turn in formatted_conversation:
        if _role_from_turn(turn) == "gpt":
            assistant_message = markdown_to_list(_assistant_text_from_turn(turn))
            assistant_message = timestamp_subject_snap_timestamps_to_existing(assistant_message, timestamps)
            break
    if assistant_message is None:
        return None
    if resolved_output_format in {
        "temporal_location_subject_plain",
        "temporal_location_subject_json",
        "temporal_caption_subject",
    }:
        assistant_message = random.sample(assistant_message, 1)
    elif resolved_output_format in {"dense_video_caption_json_one_subject", "dense_video_caption_plain_one_subject"}:
        subject_ids = list({item["subject_id"] for item in assistant_message})
        subject_id = random.choice(subject_ids)
        assistant_message = [item for item in assistant_message if item["subject_id"] == subject_id]

    for turn in formatted_conversation:
        role = _role_from_turn(turn)
        if role == "system":
            _replace_turn_text(turn, "You are a helpful assistant.")
        elif role == "human":
            user_prompt = timestamp_subject_augment_user_prompt(
                assistant_message,
                resolved_output_format,
                resolved_timestamp_format,
            )
            if user_prompt is None:
                return None
            _replace_turn_text(turn, user_prompt)
        elif role == "gpt":
            _replace_turn_text(
                turn,
                timestamp_subject_augment_assistant_message(
                    assistant_message,
                    resolved_output_format,
                    resolved_timestamp_format,
                ),
            )
    return formatted_conversation


def _format_timestamps_by_url(
    sample: dict[str, Any],
    conversation: list[dict[str, Any]],
    *,
    media_key: str,
    timestamp_url_patterns: tuple[str, ...],
    timestamp_caption_url_patterns: tuple[str, ...],
    timestamp_without_end_url_patterns: tuple[str, ...],
    timestamp_subject_tracking_url_patterns: tuple[str, ...],
    timestamp_without_augment_message_url_patterns: tuple[str, ...],
    timestamp_output_format: str,
    timestamp_format: str,
    timestamp_min_fps_thres: int,
    timestamp_target_fps: float,
    timestamp_max_video_token_length: int,
    timestamp_random_augmentation: bool,
    timestamp_frame_count_random_range: list[int] | None,
    timestamp_force_overlay_text: bool,
    timestamp_processor_name: str,
    timestamp_processor_min_height_width: int,
    timestamp_processor_patch_size: int,
    timestamp_processor_temporal_patch_size: int,
    timestamp_processor_merge_size: int,
    timestamp_frame_merge_size: int,
    isolated_video_decode: bool,
    timestamp_base_output_format: str | None = None,
    timestamp_caption_output_format: str | None = None,
    timestamp_without_end_output_format: str | None = None,
    timestamp_subject_tracking_output_format: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None] | None:
    """Route temporal VLM rows through VLM-style sampled-video TimeStamp variants."""
    if not (
        _url_matches_patterns(sample, timestamp_url_patterns)
        or _url_matches_patterns(sample, timestamp_caption_url_patterns)
        or _url_matches_patterns(sample, timestamp_without_end_url_patterns)
        or _url_matches_patterns(sample, timestamp_subject_tracking_url_patterns)
        or _url_matches_patterns(sample, timestamp_without_augment_message_url_patterns)
    ):
        return conversation, None

    try:
        timestamp_media_result = _timestamp_media_and_grid_from_sample(
            sample,
            media_key=media_key,
            min_fps_thres=timestamp_min_fps_thres,
            target_fps=timestamp_target_fps,
            max_video_token_length=timestamp_max_video_token_length,
            random_augmentation=timestamp_random_augmentation,
            frame_count_random_range=timestamp_frame_count_random_range,
            force_overlay_text=timestamp_force_overlay_text,
            processor_name=timestamp_processor_name,
            processor_min_height_width=timestamp_processor_min_height_width,
            processor_patch_size=timestamp_processor_patch_size,
            processor_temporal_patch_size=timestamp_processor_temporal_patch_size,
            processor_merge_size=timestamp_processor_merge_size,
            timestamp_frame_merge_size=timestamp_frame_merge_size,
            isolated_video_decode=isolated_video_decode,
        )
        if timestamp_media_result is None:
            return None
        timestamp_media, timestamps = timestamp_media_result
        base_output_format = (
            timestamp_base_output_format if timestamp_base_output_format is not None else timestamp_output_format
        )
        caption_output_format = (
            timestamp_caption_output_format if timestamp_caption_output_format is not None else "caption"
        )
        without_end_output_format = (
            timestamp_without_end_output_format
            if timestamp_without_end_output_format is not None
            else timestamp_output_format
        )
        subject_tracking_output_format = (
            timestamp_subject_tracking_output_format
            if timestamp_subject_tracking_output_format is not None
            else timestamp_output_format
        )
        if _url_matches_patterns(sample, timestamp_without_augment_message_url_patterns):
            timestamp_conversation = [dict(turn) for turn in conversation]
        elif _url_matches_patterns(sample, timestamp_without_end_url_patterns):
            timestamp_conversation = _format_timestamp_without_end_in_conversation(
                conversation,
                timestamps=timestamps,
                output_format=without_end_output_format,
                timestamp_format=timestamp_format,
            )
        elif _url_matches_patterns(sample, timestamp_subject_tracking_url_patterns):
            timestamp_conversation = _format_timestamp_subject_tracking_in_conversation(
                conversation,
                timestamps=timestamps,
                output_format=subject_tracking_output_format,
                timestamp_format=timestamp_format,
            )
        elif _url_matches_patterns(sample, timestamp_caption_url_patterns):
            timestamp_conversation = _format_timestamp_in_conversation(
                conversation,
                timestamps=timestamps,
                output_format=caption_output_format,
                timestamp_format=timestamp_format,
            )
        else:
            timestamp_conversation = _format_timestamp_in_conversation(
                conversation,
                timestamps=timestamps,
                output_format=base_output_format,
                timestamp_format=timestamp_format,
            )
        if timestamp_conversation is None:
            return None
        return timestamp_conversation, timestamp_media
    except Exception:
        return None


def _contains_marker(value: Any, markers: tuple[str, ...]) -> bool:
    """Return whether a nested value contains any marker string."""
    if isinstance(value, str):
        return any(marker in value for marker in markers)
    if isinstance(value, dict):
        return any(_contains_marker(item, markers) for item in value.values())
    if isinstance(value, list):
        return any(_contains_marker(item, markers) for item in value)
    return False


def all_vlm_vqa_conversation_candidates_use_unsupported_grounding(texts: Any) -> bool:
    """Return whether every selectable conversation uses rejected legacy grounding.

    The tokenizer adapter rejects ``<ref>``/``<box>`` grounding regardless of
    which nested conversation is selected. Lance can use this media-independent
    predicate before object-store reads without changing the adapter's output.
    Malformed shapes remain on the normal fail-closed adapter path.
    """
    parsed = _loads_json_if_needed(texts)
    candidates: list[list[dict[str, Any]]]
    if isinstance(parsed, list) and parsed and all(isinstance(item, dict) for item in parsed):
        candidates = [parsed]
    elif isinstance(parsed, list) and parsed and all(isinstance(item, list) for item in parsed):
        candidates = [
            candidate for candidate in parsed if candidate and all(isinstance(turn, dict) for turn in candidate)
        ]
        if len(candidates) != len(parsed):
            return False
    else:
        return False
    return all(_contains_marker(candidate, _UNSUPPORTED_GROUNDING_MARKERS) for candidate in candidates)


def _contains_valid_grounding_geometry(value: Any) -> bool:
    """Return whether a row contains at least one valid JSON grounding target."""
    if isinstance(value, str):
        return (
            _GROUNDING_BBOX_2D_PATTERN.search(value) is not None
            or _GROUNDING_POINT_2D_PATTERN.search(value) is not None
        )
    if isinstance(value, dict):
        return any(_contains_valid_grounding_geometry(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_valid_grounding_geometry(item) for item in value)
    return False


def _passes_grounding_format(conversation: list[dict[str, Any]]) -> bool:
    """Reject malformed or legacy grounding while preserving plain VQA rows."""
    if _contains_marker(conversation, _UNSUPPORTED_GROUNDING_MARKERS):
        return False
    if not _contains_marker(conversation, _JSON_GROUNDING_MARKERS):
        return True
    return _contains_valid_grounding_geometry(conversation)


def _select_conversation(texts: Any, random_select: bool) -> list[dict[str, Any]] | None:
    """Select one complete conversation using the SigNeMo PromptFormat contract.

    Nested lists are independent conversations that share one raw media row.
    Selection chooses one complete conversation per row occurrence; it never
    splits the user/assistant turns inside that conversation.
    """
    texts = _loads_json_if_needed(texts)
    if not isinstance(texts, list) or not texts:
        return None
    if all(isinstance(item, dict) for item in texts):
        return texts
    if all(isinstance(item, list) for item in texts):
        candidates = [item for item in texts if item and all(isinstance(turn, dict) for turn in item)]
        if not candidates:
            return None
        return random.choice(candidates) if random_select else candidates[0]
    return None


def _drop_generated_leading_visual_placeholders(
    text_parts: list[tuple[str, bool]],
    *,
    expected_prefix: list[str],
) -> list[tuple[str, bool]]:
    """Drop a generated media-first prefix only when authored placeholders replace it exactly."""
    nonempty_text_parts = [(text, is_generated) for text, is_generated in text_parts if text]
    media_count = len(expected_prefix)
    if media_count == 0 or len(nonempty_text_parts) < media_count:
        return nonempty_text_parts

    generated_prefix = nonempty_text_parts[:media_count]
    if [text for text, _is_generated in generated_prefix] != expected_prefix or not all(
        is_generated for _text, is_generated in generated_prefix
    ):
        return nonempty_text_parts

    remaining_text_parts = nonempty_text_parts[media_count:]
    if any(is_generated for _text, is_generated in remaining_text_parts):
        return nonempty_text_parts

    placeholder_pattern = re.compile(f"{re.escape(_IMAGE_PLACEHOLDER)}|{re.escape(_VIDEO_PLACEHOLDER)}")
    authored_placeholders = [
        placeholder_match.group(0)
        for text, _is_generated in remaining_text_parts
        for placeholder_match in placeholder_pattern.finditer(text)
    ]
    if authored_placeholders == expected_prefix:
        return remaining_text_parts
    if authored_placeholders != [_IMAGE_PLACEHOLDER] * media_count:
        return nonempty_text_parts

    # Legacy prompts used one generic image marker for every visual payload.
    # Re-type that exact sequence before reference binding, then normalize it
    # back to the generic checkpoint placeholder after media resolution.
    placeholder_index = 0

    def replace_generic_placeholder(_match: re.Match[str]) -> str:
        nonlocal placeholder_index
        replacement = expected_prefix[placeholder_index]
        placeholder_index += 1
        return replacement

    return [
        (placeholder_pattern.sub(replace_generic_placeholder, text), is_generated)
        for text, is_generated in remaining_text_parts
    ]


def _content_to_text_and_refs(content: Any) -> tuple[str, list[str], list[str]]:
    """Extract plain text plus image/video references from VLM message content."""
    if isinstance(content, str):
        return content, [], []

    if not isinstance(content, list):
        return _as_text(content), [], []

    text_parts: list[tuple[str, bool]] = []
    image_refs: list[str] = []
    video_refs: list[str] = []
    expected_prefix: list[str] = []
    for item in content:
        if isinstance(item, str):
            text_parts.append((item, False))
            continue
        if not isinstance(item, dict):
            text_parts.append((str(item), False))
            continue

        item_type = item.get("type")
        if item_type == "text":
            text_parts.append((str(item.get("text", "")), False))
        elif item_type == "image":
            image_ref = item.get("image")
            if isinstance(image_ref, str):
                image_refs.append(image_ref)
                text_parts.append((_IMAGE_PLACEHOLDER, True))
                expected_prefix.append(_IMAGE_PLACEHOLDER)
        elif item_type == "video":
            video_ref = item.get("video")
            if isinstance(video_ref, str):
                video_refs.append(video_ref)
                text_parts.append((_VIDEO_PLACEHOLDER, True))
                expected_prefix.append(_VIDEO_PLACEHOLDER)

    text_parts = _drop_generated_leading_visual_placeholders(
        text_parts,
        expected_prefix=expected_prefix,
    )
    text = "\n".join(text for text, _is_generated in text_parts).strip()
    return text, image_refs, video_refs


def _visual_refs_in_text_order(
    text: str,
    *,
    image_refs: list[str],
    video_refs: list[str],
    image_placeholder: str,
) -> list[tuple[str, str]] | None:
    """Return visual refs in the same order as their placeholders appear in text."""
    visual_refs: list[tuple[str, str]] = []
    image_ref_index = 0
    video_ref_index = 0
    placeholder_pattern = re.compile(f"{re.escape(image_placeholder)}|{re.escape(_VIDEO_PLACEHOLDER)}")
    for placeholder_match in placeholder_pattern.finditer(text):
        placeholder = placeholder_match.group(0)
        if placeholder == image_placeholder:
            if image_ref_index >= len(image_refs):
                return None
            visual_refs.append(("image", image_refs[image_ref_index]))
            image_ref_index += 1
            continue
        if video_ref_index >= len(video_refs):
            return None
        visual_refs.append(("video", video_refs[video_ref_index]))
        video_ref_index += 1

    if image_ref_index != len(image_refs) or video_ref_index != len(video_refs):
        return None
    return visual_refs


def _deduplicate_cross_turn_visual_placeholders(
    text: str,
    *,
    visual_refs: list[tuple[str, str]],
    visual_refs_seen: set[tuple[str, str]],
    image_placeholder: str,
) -> str | None:
    """Keep placeholders only for visual identities not emitted by an earlier turn."""
    placeholder_pattern = re.compile(f"{re.escape(image_placeholder)}|{re.escape(_VIDEO_PLACEHOLDER)}")
    placeholder_matches = list(placeholder_pattern.finditer(text))
    if len(placeholder_matches) != len(visual_refs):
        return None

    text_parts: list[str] = []
    text_cursor = 0
    for placeholder_match, visual_ref in zip(placeholder_matches, visual_refs, strict=True):
        text_parts.append(text[text_cursor : placeholder_match.start()])
        if visual_ref not in visual_refs_seen:
            text_parts.append(image_placeholder)
        text_cursor = placeholder_match.end()
    text_parts.append(text[text_cursor:])
    return "".join(text_parts)


def _role_from_turn(turn: dict[str, Any]) -> str | None:
    """Normalize VLM and ShareGPT roles."""
    raw_role = turn.get("role", turn.get("from"))
    if raw_role in {"human", "user"}:
        return "human"
    if raw_role in {"gpt", "assistant", "label"}:
        return "gpt"
    if raw_role == "system":
        return "system"
    return None


def _content_to_vlm_items(content: Any) -> list[Any]:
    """Normalize one VLM content field to PromptFormat-style item lists."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [dict(item) if isinstance(item, dict) else item for item in content]
    if isinstance(content, dict):
        return [dict(content)]
    return [{"type": "text", "text": str(content)}]


def _append_text_to_last_content_item(content: list[Any], text: str) -> list[Any]:
    """Append text without adding an adapter-side separator beyond the text itself."""
    if content and isinstance(content[-1], dict) and content[-1].get("type") == "text":
        updated_last_item = dict(content[-1])
        updated_last_item["text"] = str(updated_last_item.get("text", "")) + text
        return content[:-1] + [updated_last_item]
    return content + [{"type": "text", "text": text}]


def _content_items_contain_media_ref(content: list[Any]) -> bool:
    """Return whether assistant-only content contains media the tokenizer cannot preserve."""
    for item in content:
        if isinstance(item, str):
            if _IMAGE_PLACEHOLDER in item or _VIDEO_PLACEHOLDER in item:
                return True
            continue
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type", "")).lower()
        if item_type in {"image", "video", "image_url", "video_url"}:
            return True
        if any(key in item for key in ("image", "video", "image_url", "video_url")):
            return True
        if item_type == "text":
            text = str(item.get("text", ""))
            if _IMAGE_PLACEHOLDER in text or _VIDEO_PLACEHOLDER in text:
                return True
    return False


def _content_items_to_text(content: list[Any]) -> str | None:
    """Extract text from assistant-only spans, rejecting unsupported media refs."""
    if _content_items_contain_media_ref(content):
        return None
    text, image_refs, video_refs = _content_to_text_and_refs(content)
    if image_refs or video_refs:
        return None
    return text


def _merge_reasoning_content(conversation: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Apply SignEMO PromptFormat reasoning_content semantics to a conversation."""
    normalized_conversation: list[dict[str, Any]] = []
    for message in conversation:
        normalized_message = dict(message)
        if "content" in normalized_message and isinstance(normalized_message["content"], str):
            normalized_message["content"] = [{"type": "text", "text": normalized_message["content"]}]
        if "reasoning_content" in normalized_message and isinstance(normalized_message["reasoning_content"], str):
            normalized_message["reasoning_content"] = [
                {"type": "text", "text": normalized_message["reasoning_content"]}
            ]
        elif "reasoning_content" in normalized_message and isinstance(normalized_message["reasoning_content"], list):
            normalized_message["reasoning_content"] = _content_to_vlm_items(normalized_message["reasoning_content"])
        normalized_conversation.append(normalized_message)

    for index, message in enumerate(normalized_conversation):
        if _role_from_turn(message) != "gpt" or not message.get("reasoning_content"):
            continue

        for user_index in range(index - 1, -1, -1):
            user_message = normalized_conversation[user_index]
            if _role_from_turn(user_message) != "human":
                continue
            user_content = _content_to_vlm_items(user_message.get("content", user_message.get("value")))
            user_content = _append_text_to_last_content_item(user_content, VLM_REASONING_SUFFIX)
            user_message["content"] = user_content
            break

        reasoning_items = _content_to_vlm_items(message["reasoning_content"])
        answer_items = _content_to_vlm_items(message.get("content", message.get("value")))
        reasoning_text = _content_items_to_text(reasoning_items)
        answer_text = _content_items_to_text(answer_items)
        if reasoning_text is None or answer_text is None:
            return None
        message["content"] = [{"type": "text", "text": f"<think>\n{reasoning_text}\n</think>\n\n{answer_text}"}]
        del message["reasoning_content"]

    return normalized_conversation


def _extract_image_payload(media: Any, image_ref: str) -> Any | None:
    """Return the single image payload referenced by a VLM conversation."""
    media = _loads_pickle_if_needed(media)
    if not isinstance(media, dict):
        return None
    image_payload = media.get(image_ref)
    image_payload = _loads_pickle_if_needed(image_payload)
    if isinstance(image_payload, dict) and "image" in image_payload:
        image_payload = image_payload["image"]
    return image_payload


def _image_payload_to_pil(image_payload: Any) -> Image.Image | None:
    """Decode one image payload into an RGB PIL image."""
    image_payload = _loads_pickle_if_needed(image_payload)
    if isinstance(image_payload, dict) and "image" in image_payload:
        image_payload = _loads_pickle_if_needed(image_payload["image"])
    if isinstance(image_payload, Image.Image):
        return image_payload.convert("RGB")
    if not isinstance(image_payload, _IMAGE_BYTES_TYPES):
        return None
    try:
        return Image.open(io.BytesIO(bytes(image_payload))).convert("RGB")
    except (OSError, UnidentifiedImageError, ValueError):
        return None


def _resize_image_to_max_pixels(
    image: Image.Image,
    *,
    max_pixels: int,
    min_pixels: int,
    size_factor: int,
) -> Image.Image | None:
    """Downsample one PIL image to fit a pixel budget while preserving aspect ratio."""
    width, height = image.size
    current_pixels = width * height
    rounded_height = max(size_factor, int(round(height / size_factor) * size_factor))
    rounded_width = max(size_factor, int(round(width / size_factor) * size_factor))
    if current_pixels <= max_pixels and rounded_height * rounded_width <= max_pixels:
        return image
    if max_pixels < min_pixels:
        return None
    resized_height, resized_width = _round_full_frame_resize_dimensions(
        height,
        width,
        size_factor=size_factor,
        min_pixels=None,
        max_pixels=max_pixels,
    )
    return image.resize((resized_width, resized_height), resample=Image.Resampling.BICUBIC)


def _apply_multi_image_total_budget(
    image_payloads: list[Any],
    *,
    total_max_pixels: int,
    min_pixels_per_image: int,
    size_factor: int,
    exact_allocation: bool = False,
) -> list[Any] | None:
    """Split one row-level visual budget across a variable number of images.

    ``min_pixels_per_image`` is a minimum budget floor for accepting the row. It
    does not upscale tiny source images; downstream VQA preprocessing handles
    normal min-pixel resizing.
    """
    if not image_payloads:
        return image_payloads
    if exact_allocation:
        image_budgets = allocate_integer_row_budget(
            total_max_pixels,
            len(image_payloads),
            min_per_item=min_pixels_per_image,
        )
        if image_budgets is None:
            return None
    else:
        legacy_budget = total_max_pixels // len(image_payloads)
        if legacy_budget < min_pixels_per_image:
            return None
        image_budgets = [legacy_budget] * len(image_payloads)

    resized_payloads: list[Any] = []
    for image_payload, image_budget in zip(image_payloads, image_budgets, strict=True):
        image = _image_payload_to_pil(image_payload)
        if image is None:
            return None
        resized_image = _resize_image_to_max_pixels(
            image,
            max_pixels=image_budget,
            min_pixels=min_pixels_per_image,
            size_factor=size_factor,
        )
        if resized_image is None:
            return None
        resized_payloads.append(resized_image)
    return resized_payloads


def _extract_video_payload(media: Any, video_ref: str) -> Any | None:
    """Return one video payload referenced by a VLM conversation."""
    media = _loads_pickle_if_needed(media)
    if not isinstance(media, dict):
        return None
    video_payload = media.get(video_ref)
    video_payload = _loads_pickle_if_needed(video_payload)
    if isinstance(video_payload, dict):
        payload_key = "videos" if "videos" in video_payload else "video" if "video" in video_payload else None
        if payload_key is not None:
            extracted_payload = {"videos": video_payload[payload_key]}
            if video_payload.get("fps") is not None:
                extracted_payload["fps"] = video_payload["fps"]
            if video_payload.get(_PREDECODED_VIDEO_LAYOUT_KEY) is not None:
                extracted_payload[_PREDECODED_VIDEO_LAYOUT_KEY] = video_payload[_PREDECODED_VIDEO_LAYOUT_KEY]
            if video_payload.get(_TOKENIZER_PRESAMPLED_VIDEO_KEY):
                extracted_payload[_TOKENIZER_PRESAMPLED_VIDEO_KEY] = True
            if video_payload.get(_TOKENIZER_VIDEO_MAX_POOLED_TOKENS_KEY) is not None:
                extracted_payload[_TOKENIZER_VIDEO_MAX_POOLED_TOKENS_KEY] = int(
                    video_payload[_TOKENIZER_VIDEO_MAX_POOLED_TOKENS_KEY]
                )
            video_payload = extracted_payload
    return video_payload


def _natural_ref_sort_key(image_ref: str) -> list[int | str]:
    """Sort media refs like image_2 before image_10."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", image_ref)]


def _extract_ordered_image_refs_from_media(media: Any) -> list[str]:
    """Return image-like media refs in deterministic order."""
    media = _loads_pickle_if_needed(media)
    if not isinstance(media, dict):
        return []

    image_refs = []
    for image_ref, image_payload in media.items():
        if not isinstance(image_ref, str):
            continue
        image_payload = _loads_pickle_if_needed(image_payload)
        if (
            isinstance(image_payload, dict)
            and ("video" in image_payload or "videos" in image_payload)
            and "image" not in image_payload
        ):
            continue
        image_payload = (
            image_payload["image"] if isinstance(image_payload, dict) and "image" in image_payload else image_payload
        )
        if _is_image_payload(image_payload):
            image_refs.append(image_ref)

    return sorted(image_refs, key=_natural_ref_sort_key)


def _extract_ordered_video_refs_from_media(media: Any) -> list[str]:
    """Return video-like media refs in deterministic order."""
    media = _loads_pickle_if_needed(media)
    if not isinstance(media, dict):
        return []

    video_refs = []
    for video_ref, video_payload in media.items():
        if not isinstance(video_ref, str):
            continue
        video_payload = _loads_pickle_if_needed(video_payload)
        ref_name = video_ref.lower()
        ref_looks_video = "video" in ref_name or ref_name.endswith((".mp4", ".webm", ".mov", ".avi"))
        payload_looks_video = isinstance(video_payload, dict) and (
            "video" in video_payload or "videos" in video_payload
        )
        if (ref_looks_video or payload_looks_video) and _is_video_payload(video_payload):
            video_refs.append(video_ref)

    return sorted(video_refs, key=_natural_ref_sort_key)


def _is_image_payload(image_payload: Any) -> bool:
    """Return whether a media payload is readable by PIL as an image."""
    if isinstance(image_payload, Image.Image):
        return True
    if not isinstance(image_payload, _IMAGE_BYTES_TYPES):
        return False
    try:
        Image.open(io.BytesIO(bytes(image_payload))).verify()
    except (OSError, UnidentifiedImageError, ValueError):
        return False
    return True


def _looks_like_video_bytes(video_payload: bytes | bytearray | memoryview) -> bool:
    """Return whether byte payload starts with a common video container header."""
    if len(video_payload) < 64:
        return False
    head = bytes(video_payload[:16])
    return head[4:8] == b"ftyp" or head[:4] == b"\x1a\x45\xdf\xa3" or (head[:4] == b"RIFF" and head[8:12] == b"AVI ")


def _is_video_payload(video_payload: Any) -> bool:
    """Return whether a media payload looks like a supported video object."""
    video_payload = _loads_pickle_if_needed(video_payload)
    if isinstance(video_payload, dict):
        if "videos" in video_payload:
            return _is_video_payload(video_payload["videos"])
        if "video" in video_payload:
            return _is_video_payload(video_payload["video"])
    if isinstance(video_payload, _IMAGE_BYTES_TYPES):
        return _looks_like_video_bytes(video_payload)
    if isinstance(video_payload, (list, tuple)):
        return len(video_payload) > 0
    return hasattr(video_payload, "shape")


def _extract_single_image_ref(media: Any) -> str | None:
    """Return the only image media key when the row is unambiguous."""
    image_refs = _extract_ordered_image_refs_from_media(media)
    if len(image_refs) != 1:
        return None
    return image_refs[0]


def _extract_single_video_ref(media: Any) -> str | None:
    """Return the only video media key when the row is unambiguous."""
    video_refs = _extract_ordered_video_refs_from_media(media)
    if len(video_refs) != 1:
        return None
    return video_refs[0]


def _normalize_legacy_image_vqa_sample(
    sample: dict[str, Any],
    *,
    texts_key: str,
    media_key: str,
) -> dict[str, Any] | None:
    """Map tokenizer-registry image/conversations rows into VLM-style fields."""
    if texts_key in sample and media_key in sample:
        return sample
    if "conversations" not in sample or "image" not in sample:
        return None

    normalized_sample = dict(sample)
    normalized_sample.setdefault(texts_key, sample["conversations"])
    normalized_sample.setdefault(media_key, {"image_0": sample["image"]})
    return normalized_sample


def adapt_vlm_image_vqa_sample(
    sample: dict[str, Any],
    *,
    texts_key: str = "texts",
    media_key: str = "media",
    image_placeholder: str = _IMAGE_PLACEHOLDER,
    random_select_conversation: bool = False,
    reject_thinking: bool = True,
    strip_thinking: bool = False,
    apply_format_hot_fixes: bool = _DEFAULT_APPLY_FORMAT_HOT_FIXES,
    floating_number_format_url_patterns: tuple[str, ...] = _DEFAULT_FLOATING_NUMBER_FORMAT_URL_PATTERNS,
    floating_number_decimal_places: int = 2,
    describe_anything_url_patterns: tuple[str, ...] = _DEFAULT_DESCRIBE_ANYTHING_URL_PATTERNS,
    describe_anything_output_format: str = "random",
    multi_image_total_budget_url_patterns: tuple[str, ...] = _DEFAULT_MULTI_IMAGE_TOTAL_BUDGET_URL_PATTERNS,
    multi_image_total_max_pixels: int = 2_500_000,
    multi_image_min_pixels_per_image: int = 3136,
    multi_image_size_factor: int = 16,
    row_level_media_budget: bool = False,
    timestamp_url_patterns: tuple[str, ...] = _DEFAULT_TIMESTAMP_URL_PATTERNS,
    timestamp_caption_url_patterns: tuple[str, ...] = _DEFAULT_TIMESTAMP_CAPTION_URL_PATTERNS,
    timestamp_without_end_url_patterns: tuple[str, ...] = _DEFAULT_TIMESTAMP_WITHOUT_END_URL_PATTERNS,
    timestamp_subject_tracking_url_patterns: tuple[str, ...] = _DEFAULT_TIMESTAMP_SUBJECT_TRACKING_URL_PATTERNS,
    timestamp_without_augment_message_url_patterns: tuple[
        str, ...
    ] = _DEFAULT_TIMESTAMP_WITHOUT_AUGMENT_MESSAGE_URL_PATTERNS,
    timestamp_output_format: str = "random",
    timestamp_base_output_format: str | None = None,
    timestamp_caption_output_format: str | None = None,
    timestamp_without_end_output_format: str | None = None,
    timestamp_subject_tracking_output_format: str | None = None,
    timestamp_format: str = "random",
    timestamp_min_fps_thres: int = _DEFAULT_VLM_TIMESTAMP_MIN_FPS,
    timestamp_target_fps: float = _DEFAULT_VLM_TIMESTAMP_TARGET_FPS,
    timestamp_max_video_token_length: int = _DEFAULT_VLM_TIMESTAMP_MAX_VIDEO_TOKEN_LENGTH,
    timestamp_random_augmentation: bool = False,
    timestamp_frame_count_random_range: list[int] | None = None,
    timestamp_force_overlay_text: bool = True,
    timestamp_processor_name: str = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_NAME,
    timestamp_processor_min_height_width: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_MIN_HEIGHT_WIDTH,
    timestamp_processor_patch_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_PATCH_SIZE,
    timestamp_processor_temporal_patch_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_TEMPORAL_PATCH_SIZE,
    timestamp_processor_merge_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_MERGE_SIZE,
    timestamp_frame_merge_size: int = _DEFAULT_VLM_TIMESTAMP_FRAME_MERGE_SIZE,
    plain_video_decode_like_vlm: bool = _DEFAULT_PLAIN_VIDEO_DECODE_LIKE_VLM,
    plain_video_target_fps: float = _DEFAULT_VLM_TIMESTAMP_TARGET_FPS,
    plain_video_max_video_token_length: int = _DEFAULT_VLM_TIMESTAMP_MAX_VIDEO_TOKEN_LENGTH,
    plain_video_random_augmentation: bool = False,
    plain_video_frame_count_random_range: list[int] | None = None,
    plain_video_processor_name: str = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_NAME,
    plain_video_processor_min_height_width: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_MIN_HEIGHT_WIDTH,
    plain_video_processor_patch_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_PATCH_SIZE,
    plain_video_processor_temporal_patch_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_TEMPORAL_PATCH_SIZE,
    plain_video_processor_merge_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_MERGE_SIZE,
    isolated_video_decode: bool = False,
) -> dict[str, Any] | None:
    """Convert one VLM row to the tokenizer image-VQA contract.

    Returns a copy with image/video payload keys and ``conversations``, or
    ``None`` when the row is outside the supported image-VQA scope. Reusing a
    visual across dialog turns emits one encoder payload and removes later
    placeholder occurrences after their identity has already entered the context.
    """
    sample = _normalize_legacy_image_vqa_sample(sample, texts_key=texts_key, media_key=media_key)
    if sample is None:
        return None

    conversation = _select_conversation(sample[texts_key], random_select=random_select_conversation)
    if conversation is None:
        return None
    if apply_format_hot_fixes:
        conversation = _apply_format_hot_fixes_to_conversation(sample, conversation)
        if conversation is None:
            return None
    if _url_matches_patterns(sample, floating_number_format_url_patterns):
        conversation = _format_floating_numbers_in_conversation(
            conversation,
            decimal_places=floating_number_decimal_places,
        )
    if _url_matches_patterns(sample, describe_anything_url_patterns):
        conversation = _format_describe_anything_in_conversation(
            conversation,
            output_format=describe_anything_output_format,
        )
        if conversation is None:
            return None
    timestamp_result = _format_timestamps_by_url(
        sample,
        conversation,
        media_key=media_key,
        timestamp_url_patterns=timestamp_url_patterns,
        timestamp_caption_url_patterns=timestamp_caption_url_patterns,
        timestamp_without_end_url_patterns=timestamp_without_end_url_patterns,
        timestamp_subject_tracking_url_patterns=timestamp_subject_tracking_url_patterns,
        timestamp_without_augment_message_url_patterns=timestamp_without_augment_message_url_patterns,
        timestamp_output_format=timestamp_output_format,
        timestamp_base_output_format=timestamp_base_output_format,
        timestamp_caption_output_format=timestamp_caption_output_format,
        timestamp_without_end_output_format=timestamp_without_end_output_format,
        timestamp_subject_tracking_output_format=timestamp_subject_tracking_output_format,
        timestamp_format=timestamp_format,
        timestamp_min_fps_thres=timestamp_min_fps_thres,
        timestamp_target_fps=timestamp_target_fps,
        timestamp_max_video_token_length=timestamp_max_video_token_length,
        timestamp_random_augmentation=timestamp_random_augmentation,
        timestamp_frame_count_random_range=timestamp_frame_count_random_range,
        timestamp_force_overlay_text=timestamp_force_overlay_text,
        timestamp_processor_name=timestamp_processor_name,
        timestamp_processor_min_height_width=timestamp_processor_min_height_width,
        timestamp_processor_patch_size=timestamp_processor_patch_size,
        timestamp_processor_temporal_patch_size=timestamp_processor_temporal_patch_size,
        timestamp_processor_merge_size=timestamp_processor_merge_size,
        timestamp_frame_merge_size=timestamp_frame_merge_size,
        isolated_video_decode=isolated_video_decode,
    )
    if timestamp_result is None:
        return None
    conversation, timestamp_media = timestamp_result
    if strip_thinking:
        conversation = _strip_thinking_value(conversation)
    elif not reject_thinking:
        conversation = _merge_reasoning_content(conversation)
        if conversation is None:
            return None
    elif reject_thinking and (
        "reasoning_content" in sample
        or _contains_reasoning_content(conversation)
        or _contains_thinking_text(sample.get(texts_key))
        or _contains_thinking_text(sample.get("conversation"))
        or _contains_thinking_text(sample.get("conversations"))
    ):
        return None
    if not _passes_grounding_format(conversation):
        return None

    output_turns: list[dict[str, str]] = []
    image_refs_seen: list[str] = []
    video_refs_seen: list[str] = []
    visual_refs_seen: list[tuple[str, str]] = []
    visual_refs_seen_set: set[tuple[str, str]] = set()
    media_for_output = timestamp_media if timestamp_media is not None else sample[media_key]
    single_image_ref = _extract_single_image_ref(media_for_output)
    single_video_ref = _extract_single_video_ref(media_for_output)
    ordered_media_image_refs = _extract_ordered_image_refs_from_media(media_for_output)
    ordered_media_video_refs = _extract_ordered_video_refs_from_media(media_for_output)
    fallback_media_image_refs = list(ordered_media_image_refs)
    fallback_media_video_refs = list(ordered_media_video_refs)
    used_fallback_media_refs = False
    used_fallback_video_refs = False

    for turn in conversation:
        if reject_thinking and (_contains_reasoning_content(turn) or _contains_thinking_text(turn)):
            return None
        role = _role_from_turn(turn)
        if role is None:
            continue

        content = turn.get("content", turn.get("value"))
        text, image_refs, video_refs = _content_to_text_and_refs(content)
        used_fallback_for_turn = False
        used_fallback_video_for_turn = False
        if image_placeholder in text and not image_refs:
            placeholder_count = text.count(image_placeholder)
            if single_image_ref is not None and placeholder_count == 1:
                image_refs = [single_image_ref]
            elif placeholder_count > 0:
                if placeholder_count > len(fallback_media_image_refs):
                    return None
                image_refs = fallback_media_image_refs[:placeholder_count]
                del fallback_media_image_refs[:placeholder_count]
                used_fallback_media_refs = True
                used_fallback_for_turn = True
        elif image_refs and text.count(image_placeholder) != len(image_refs):
            return None
        if len(set(image_refs)) != len(image_refs):
            return None

        if _VIDEO_PLACEHOLDER in text and not video_refs:
            placeholder_count = text.count(_VIDEO_PLACEHOLDER)
            if single_video_ref is not None and placeholder_count == 1:
                video_refs = [single_video_ref]
            elif placeholder_count > 0:
                if placeholder_count > len(fallback_media_video_refs):
                    return None
                video_refs = fallback_media_video_refs[:placeholder_count]
                del fallback_media_video_refs[:placeholder_count]
                used_fallback_video_refs = True
                used_fallback_video_for_turn = True
        elif video_refs and text.count(_VIDEO_PLACEHOLDER) != len(video_refs):
            return None
        if len(set(video_refs)) != len(video_refs):
            return None

        if image_refs:
            if role != "human":
                return None
            placeholder_count = text.count(image_placeholder)
            if placeholder_count != len(image_refs):
                return None
            if not used_fallback_for_turn:
                for image_ref in image_refs:
                    if image_ref in fallback_media_image_refs:
                        fallback_media_image_refs.remove(image_ref)

        if video_refs:
            if role != "human":
                return None
            placeholder_count = text.count(_VIDEO_PLACEHOLDER)
            if placeholder_count != len(video_refs):
                return None
            if not used_fallback_video_for_turn:
                for video_ref in video_refs:
                    if video_ref in fallback_media_video_refs:
                        fallback_media_video_refs.remove(video_ref)
        if image_refs or video_refs:
            turn_visual_refs = _visual_refs_in_text_order(
                text,
                image_refs=image_refs,
                video_refs=video_refs,
                image_placeholder=image_placeholder,
            )
            if turn_visual_refs is None:
                return None
            deduplicated_text = _deduplicate_cross_turn_visual_placeholders(
                text,
                visual_refs=turn_visual_refs,
                visual_refs_seen=visual_refs_seen_set,
                image_placeholder=image_placeholder,
            )
            if deduplicated_text is None:
                return None
            for visual_ref in turn_visual_refs:
                if visual_ref in visual_refs_seen_set:
                    continue
                visual_refs_seen.append(visual_ref)
                visual_refs_seen_set.add(visual_ref)
                media_type, media_ref = visual_ref
                if media_type == "image":
                    image_refs_seen.append(media_ref)
                else:
                    video_refs_seen.append(media_ref)
            text = deduplicated_text

        if role == "system":
            if image_refs or video_refs:
                return None
            if text:
                output_turns.append({"from": "system", "value": text})
            continue

        if role == "human":
            if text:
                output_turns.append({"from": "human", "value": text})
            continue

        if role == "gpt" and text:
            if image_refs or video_refs:
                return None
            output_turns.append({"from": "gpt", "value": text})

    if used_fallback_media_refs and fallback_media_image_refs:
        return None
    if used_fallback_video_refs and fallback_media_video_refs:
        return None

    if not image_refs_seen and not video_refs_seen:
        return None

    output = dict(sample)
    image_payloads: list[Any] = []
    if image_refs_seen:
        for image_ref in image_refs_seen:
            image_payload = _extract_image_payload(media_for_output, image_ref)
            if image_payload is None or not _is_image_payload(image_payload):
                return None
            image_payloads.append(image_payload)
        apply_exact_row_budget = row_level_media_budget and len(image_payloads) > 1
        if apply_exact_row_budget or _url_matches_patterns(
            sample,
            multi_image_total_budget_url_patterns,
        ):
            image_payloads = _apply_multi_image_total_budget(
                image_payloads,
                total_max_pixels=multi_image_total_max_pixels,
                min_pixels_per_image=multi_image_min_pixels_per_image,
                size_factor=multi_image_size_factor,
                exact_allocation=apply_exact_row_budget,
            )
            if image_payloads is None:
                return None
        output["image"] = image_payloads[0]
        output["images"] = image_payloads

    video_payloads: list[Any] = []
    if video_refs_seen:
        raw_video_payloads: list[Any] = []
        for video_ref in video_refs_seen:
            video_payload = _extract_video_payload(media_for_output, video_ref)
            if video_payload is None or not _is_video_payload(video_payload):
                return None
            raw_video_payloads.append(video_payload)

        video_budgets = [plain_video_max_video_token_length] * len(raw_video_payloads)
        if (
            row_level_media_budget
            and plain_video_decode_like_vlm
            and timestamp_media is None
            and len(raw_video_payloads) > 1
        ):
            durations = [_video_payload_duration_seconds(video_payload) for video_payload in raw_video_payloads]
            duration_weights = (
                [float(duration) for duration in durations if duration is not None]
                if all(duration is not None for duration in durations)
                else None
            )
            allocated_video_budgets = allocate_integer_row_budget(
                plain_video_max_video_token_length,
                len(raw_video_payloads),
                weights=duration_weights,
                min_per_item=_DEFAULT_PLAIN_VIDEO_MIN_TOKEN_LENGTH,
            )
            if allocated_video_budgets is None:
                return None
            video_budgets = allocated_video_budgets

        plain_video_processor: SimpleNamespace | None = None
        for video_ref, video_payload, video_budget in zip(
            video_refs_seen,
            raw_video_payloads,
            video_budgets,
            strict=True,
        ):
            if plain_video_decode_like_vlm and timestamp_media is None:
                if plain_video_processor is None:
                    plain_video_processor = _make_vlm_video_processor(
                        name=plain_video_processor_name,
                        min_height_width=plain_video_processor_min_height_width,
                        patch_size=plain_video_processor_patch_size,
                        temporal_patch_size=plain_video_processor_temporal_patch_size,
                        merge_size=plain_video_processor_merge_size,
                    )
                try:
                    video_payload = _decode_plain_video_payload_like_vlm(
                        video_payload,
                        media_ref=video_ref,
                        processor=plain_video_processor,
                        target_fps=plain_video_target_fps,
                        max_video_token_length=video_budget,
                        random_augmentation=plain_video_random_augmentation,
                        frame_count_random_range=plain_video_frame_count_random_range,
                        isolated_video_decode=isolated_video_decode,
                    )
                except ValueError:
                    return None
                if video_payload is None:
                    return None
            video_payloads.append(video_payload)
        output["video"] = video_payloads[0]
        output["videos"] = video_payloads

    if image_refs_seen and video_refs_seen:
        if len(visual_refs_seen) != len(image_refs_seen) + len(video_refs_seen):
            return None
        image_payload_iter = iter(image_payloads)
        video_payload_iter = iter(video_payloads)
        typed_visuals: list[dict[str, Any]] = []
        for media_type, _media_ref in visual_refs_seen:
            if media_type == "image":
                typed_visuals.append({"type": "image", "payload": next(image_payload_iter)})
            else:
                typed_visuals.append({"type": "video", "payload": next(video_payload_iter)})
        output[_TOKENIZER_VQA_VISUALS_KEY] = typed_visuals

    output["conversations"] = json.dumps(output_turns)
    return output


class VLMToTokenizerImageVQAAugmentor(Augmentor):
    """Augmentor wrapper for ``adapt_vlm_image_vqa_sample``."""

    _worker_local_python_rng: random.Random | None

    def __init__(
        self,
        texts_key: str = "texts",
        media_key: str = "media",
        image_placeholder: str = _IMAGE_PLACEHOLDER,
        random_select_conversation: bool = False,
        reject_thinking: bool = True,
        strip_thinking: bool = False,
        apply_format_hot_fixes: bool = _DEFAULT_APPLY_FORMAT_HOT_FIXES,
        floating_number_format_url_patterns: tuple[str, ...] = _DEFAULT_FLOATING_NUMBER_FORMAT_URL_PATTERNS,
        floating_number_decimal_places: int = 2,
        describe_anything_url_patterns: tuple[str, ...] = _DEFAULT_DESCRIBE_ANYTHING_URL_PATTERNS,
        describe_anything_output_format: str = "random",
        multi_image_total_budget_url_patterns: tuple[str, ...] = _DEFAULT_MULTI_IMAGE_TOTAL_BUDGET_URL_PATTERNS,
        multi_image_total_max_pixels: int = 2_500_000,
        multi_image_min_pixels_per_image: int = 3136,
        multi_image_size_factor: int = 16,
        row_level_media_budget: bool = False,
        timestamp_url_patterns: tuple[str, ...] = _DEFAULT_TIMESTAMP_URL_PATTERNS,
        timestamp_caption_url_patterns: tuple[str, ...] = _DEFAULT_TIMESTAMP_CAPTION_URL_PATTERNS,
        timestamp_without_end_url_patterns: tuple[str, ...] = _DEFAULT_TIMESTAMP_WITHOUT_END_URL_PATTERNS,
        timestamp_subject_tracking_url_patterns: tuple[str, ...] = _DEFAULT_TIMESTAMP_SUBJECT_TRACKING_URL_PATTERNS,
        timestamp_without_augment_message_url_patterns: tuple[
            str, ...
        ] = _DEFAULT_TIMESTAMP_WITHOUT_AUGMENT_MESSAGE_URL_PATTERNS,
        timestamp_output_format: str = "random",
        timestamp_base_output_format: str | None = None,
        timestamp_caption_output_format: str | None = None,
        timestamp_without_end_output_format: str | None = None,
        timestamp_subject_tracking_output_format: str | None = None,
        timestamp_format: str = "random",
        timestamp_min_fps_thres: int = _DEFAULT_VLM_TIMESTAMP_MIN_FPS,
        timestamp_target_fps: float = _DEFAULT_VLM_TIMESTAMP_TARGET_FPS,
        timestamp_max_video_token_length: int = _DEFAULT_VLM_TIMESTAMP_MAX_VIDEO_TOKEN_LENGTH,
        timestamp_random_augmentation: bool = False,
        timestamp_frame_count_random_range: list[int] | None = None,
        timestamp_force_overlay_text: bool = True,
        timestamp_processor_name: str = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_NAME,
        timestamp_processor_min_height_width: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_MIN_HEIGHT_WIDTH,
        timestamp_processor_patch_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_PATCH_SIZE,
        timestamp_processor_temporal_patch_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_TEMPORAL_PATCH_SIZE,
        timestamp_processor_merge_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_MERGE_SIZE,
        timestamp_frame_merge_size: int = _DEFAULT_VLM_TIMESTAMP_FRAME_MERGE_SIZE,
        plain_video_decode_like_vlm: bool = _DEFAULT_PLAIN_VIDEO_DECODE_LIKE_VLM,
        plain_video_target_fps: float = _DEFAULT_VLM_TIMESTAMP_TARGET_FPS,
        plain_video_max_video_token_length: int = _DEFAULT_VLM_TIMESTAMP_MAX_VIDEO_TOKEN_LENGTH,
        plain_video_random_augmentation: bool = False,
        plain_video_frame_count_random_range: list[int] | None = None,
        plain_video_processor_name: str = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_NAME,
        plain_video_processor_min_height_width: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_MIN_HEIGHT_WIDTH,
        plain_video_processor_patch_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_PATCH_SIZE,
        plain_video_processor_temporal_patch_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_TEMPORAL_PATCH_SIZE,
        plain_video_processor_merge_size: int = _DEFAULT_VLM_TIMESTAMP_PROCESSOR_MERGE_SIZE,
        isolated_video_decode: bool = False,
        use_worker_local_python_rng: bool = False,
        stateless_sample_python_rng_seed: int | None = None,
    ) -> None:
        super().__init__(
            [texts_key, media_key],
            ["image", "images", "video", "videos", _TOKENIZER_VQA_VISUALS_KEY, "conversations"],
            None,
        )
        self.texts_key = texts_key
        self.media_key = media_key
        self.image_placeholder = image_placeholder
        self.random_select_conversation = random_select_conversation
        self.reject_thinking = reject_thinking
        self.strip_thinking = strip_thinking
        self.apply_format_hot_fixes = apply_format_hot_fixes
        self.floating_number_format_url_patterns = tuple(floating_number_format_url_patterns)
        self.floating_number_decimal_places = floating_number_decimal_places
        self.describe_anything_url_patterns = tuple(describe_anything_url_patterns)
        self.describe_anything_output_format = describe_anything_output_format
        self.multi_image_total_budget_url_patterns = tuple(multi_image_total_budget_url_patterns)
        self.multi_image_total_max_pixels = multi_image_total_max_pixels
        self.multi_image_min_pixels_per_image = multi_image_min_pixels_per_image
        self.multi_image_size_factor = multi_image_size_factor
        self.row_level_media_budget = row_level_media_budget
        self.timestamp_url_patterns = tuple(timestamp_url_patterns)
        self.timestamp_caption_url_patterns = tuple(timestamp_caption_url_patterns)
        self.timestamp_without_end_url_patterns = tuple(timestamp_without_end_url_patterns)
        self.timestamp_subject_tracking_url_patterns = tuple(timestamp_subject_tracking_url_patterns)
        self.timestamp_without_augment_message_url_patterns = tuple(timestamp_without_augment_message_url_patterns)
        self.timestamp_output_format = timestamp_output_format
        self.timestamp_base_output_format = timestamp_base_output_format
        self.timestamp_caption_output_format = timestamp_caption_output_format
        self.timestamp_without_end_output_format = timestamp_without_end_output_format
        self.timestamp_subject_tracking_output_format = timestamp_subject_tracking_output_format
        self.timestamp_format = timestamp_format
        self.timestamp_min_fps_thres = timestamp_min_fps_thres
        self.timestamp_target_fps = timestamp_target_fps
        self.timestamp_max_video_token_length = timestamp_max_video_token_length
        self.timestamp_random_augmentation = timestamp_random_augmentation
        self.timestamp_frame_count_random_range = timestamp_frame_count_random_range
        self.timestamp_force_overlay_text = timestamp_force_overlay_text
        self.timestamp_processor_name = timestamp_processor_name
        self.timestamp_processor_min_height_width = timestamp_processor_min_height_width
        self.timestamp_processor_patch_size = timestamp_processor_patch_size
        self.timestamp_processor_temporal_patch_size = timestamp_processor_temporal_patch_size
        self.timestamp_processor_merge_size = timestamp_processor_merge_size
        self.timestamp_frame_merge_size = timestamp_frame_merge_size
        self.plain_video_decode_like_vlm = plain_video_decode_like_vlm
        self.plain_video_target_fps = plain_video_target_fps
        self.plain_video_max_video_token_length = plain_video_max_video_token_length
        self.plain_video_random_augmentation = plain_video_random_augmentation
        self.plain_video_frame_count_random_range = plain_video_frame_count_random_range
        self.plain_video_processor_name = plain_video_processor_name
        self.plain_video_processor_min_height_width = plain_video_processor_min_height_width
        self.plain_video_processor_patch_size = plain_video_processor_patch_size
        self.plain_video_processor_temporal_patch_size = plain_video_processor_temporal_patch_size
        self.plain_video_processor_merge_size = plain_video_processor_merge_size
        self.isolated_video_decode = isolated_video_decode
        if stateless_sample_python_rng_seed is not None and (
            isinstance(stateless_sample_python_rng_seed, bool)
            or not isinstance(stateless_sample_python_rng_seed, int)
            or not 0 <= stateless_sample_python_rng_seed < 1 << 63
        ):
            raise ValueError(
                "stateless_sample_python_rng_seed must be an integer in [0, 2**63), "
                f"got {stateless_sample_python_rng_seed!r}."
            )
        if use_worker_local_python_rng and stateless_sample_python_rng_seed is not None:
            raise ValueError("use_worker_local_python_rng and stateless_sample_python_rng_seed are mutually exclusive.")
        self.use_worker_local_python_rng = use_worker_local_python_rng
        self.stateless_sample_python_rng_seed = stateless_sample_python_rng_seed
        # Initialize only after DataLoader worker seeding. Constructing this RNG
        # in the parent would clone one mutable stream into every forked worker.
        self._worker_local_python_rng = None

    def _get_python_rng(self) -> random.Random | None:
        """Return the lazily initialized RNG owned by this DataLoader worker."""
        if not self.use_worker_local_python_rng:
            return None
        if self._worker_local_python_rng is None:
            worker_info = torch.utils.data.get_worker_info()
            worker_seed = worker_info.seed if worker_info is not None else torch.initial_seed()
            self._worker_local_python_rng = random.Random(worker_seed)
        return self._worker_local_python_rng

    def _get_stateless_sample_python_rng(self, data_dict: dict[str, Any]) -> random.Random | None:
        """Derive a replayable Python RNG from one sample's stable stream identity."""
        if self.stateless_sample_python_rng_seed is None:
            return None

        identity = (
            "cosmos3_tokenizer_vqa_stateless_python_rng_v2",
            self.stateless_sample_python_rng_seed,
            *stateless_sample_occurrence_identity(
                data_dict,
                context="Stateless VQA augmentation",
            ),
        )
        payload = json.dumps(identity, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        digest = hashlib.blake2b(payload, digest_size=16, person=b"cosmos3-vqa-rng").digest()
        return random.Random(int.from_bytes(digest, byteorder="big"))

    def _adapt(self, data_dict: dict[str, Any]) -> dict[str, Any] | None:
        """Run the existing adapter using the process's active Python RNG state."""
        return adapt_vlm_image_vqa_sample(
            data_dict,
            texts_key=self.texts_key,
            media_key=self.media_key,
            image_placeholder=self.image_placeholder,
            random_select_conversation=self.random_select_conversation,
            reject_thinking=self.reject_thinking,
            strip_thinking=self.strip_thinking,
            apply_format_hot_fixes=self.apply_format_hot_fixes,
            floating_number_format_url_patterns=self.floating_number_format_url_patterns,
            floating_number_decimal_places=self.floating_number_decimal_places,
            describe_anything_url_patterns=self.describe_anything_url_patterns,
            describe_anything_output_format=self.describe_anything_output_format,
            multi_image_total_budget_url_patterns=self.multi_image_total_budget_url_patterns,
            multi_image_total_max_pixels=self.multi_image_total_max_pixels,
            multi_image_min_pixels_per_image=self.multi_image_min_pixels_per_image,
            multi_image_size_factor=self.multi_image_size_factor,
            row_level_media_budget=self.row_level_media_budget,
            timestamp_url_patterns=self.timestamp_url_patterns,
            timestamp_caption_url_patterns=self.timestamp_caption_url_patterns,
            timestamp_without_end_url_patterns=self.timestamp_without_end_url_patterns,
            timestamp_subject_tracking_url_patterns=self.timestamp_subject_tracking_url_patterns,
            timestamp_without_augment_message_url_patterns=self.timestamp_without_augment_message_url_patterns,
            timestamp_output_format=self.timestamp_output_format,
            timestamp_base_output_format=self.timestamp_base_output_format,
            timestamp_caption_output_format=self.timestamp_caption_output_format,
            timestamp_without_end_output_format=self.timestamp_without_end_output_format,
            timestamp_subject_tracking_output_format=self.timestamp_subject_tracking_output_format,
            timestamp_format=self.timestamp_format,
            timestamp_min_fps_thres=self.timestamp_min_fps_thres,
            timestamp_target_fps=self.timestamp_target_fps,
            timestamp_max_video_token_length=self.timestamp_max_video_token_length,
            timestamp_random_augmentation=self.timestamp_random_augmentation,
            timestamp_frame_count_random_range=self.timestamp_frame_count_random_range,
            timestamp_force_overlay_text=self.timestamp_force_overlay_text,
            timestamp_processor_name=self.timestamp_processor_name,
            timestamp_processor_min_height_width=self.timestamp_processor_min_height_width,
            timestamp_processor_patch_size=self.timestamp_processor_patch_size,
            timestamp_processor_temporal_patch_size=self.timestamp_processor_temporal_patch_size,
            timestamp_processor_merge_size=self.timestamp_processor_merge_size,
            timestamp_frame_merge_size=self.timestamp_frame_merge_size,
            plain_video_decode_like_vlm=self.plain_video_decode_like_vlm,
            plain_video_target_fps=self.plain_video_target_fps,
            plain_video_max_video_token_length=self.plain_video_max_video_token_length,
            plain_video_random_augmentation=self.plain_video_random_augmentation,
            plain_video_frame_count_random_range=self.plain_video_frame_count_random_range,
            plain_video_processor_name=self.plain_video_processor_name,
            plain_video_processor_min_height_width=self.plain_video_processor_min_height_width,
            plain_video_processor_patch_size=self.plain_video_processor_patch_size,
            plain_video_processor_temporal_patch_size=self.plain_video_processor_temporal_patch_size,
            plain_video_processor_merge_size=self.plain_video_processor_merge_size,
            isolated_video_decode=self.isolated_video_decode,
        )

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any] | None:
        """Convert a VLM row while isolating its configured Python RNG."""
        owned_rng = self._get_stateless_sample_python_rng(data_dict) or self._get_python_rng()
        if owned_rng is None:
            return self._adapt(data_dict)

        # Augmentors execute serially inside each DataLoader worker process.
        # Temporarily installing the owned state also covers tokenizer imports
        # whose public APIs still use the module-level ``random`` source. Always
        # restore the ambient state so unrelated pipeline stages cannot perturb
        # or be perturbed by VQA formatting choices.
        ambient_state = random.getstate()
        random.setstate(owned_rng.getstate())
        try:
            return self._adapt(data_dict)
        finally:
            owned_rng.setstate(random.getstate())
            random.setstate(ambient_state)

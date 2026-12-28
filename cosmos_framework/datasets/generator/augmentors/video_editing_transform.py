# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Conversation parsing and aligned decoding for paired video editing data."""

from __future__ import annotations

import copy
import io
import json
import math
import pickle
import random
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as transforms_F

from cosmos_framework.data.augmentors.augmentor import Augmentor
from cosmos_framework.data.decoders.torchcodec_video import (
    VideoMetadata,
    decode_frames_tchw_uint8,
    probe_video,
)
from cosmos_framework.data.generator.processors.image_resize import get_max_pixels_resized_size
from cosmos_framework.data.generator.processors.video_preprocess import resize_and_center_crop_tensor
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.runtime.logging import log

_ADD_REMOVE_DIRECTIONS: tuple[str, ...] = ("add", "remove")
_CAPTION_VARIANTS: tuple[str, ...] = ("original", "short", "medium", "long")
_DEFAULT_CAPTION_VARIANT_PROBABILITIES: dict[str, float] = {
    "original": 0.1,
    "short": 0.1,
    "medium": 0.1,
    "long": 0.7,
}


def valid_video_frame_count(available_frames: int, max_num_frames: int) -> int:
    """Return the largest positive Wan-compatible ``4N+1`` frame count."""
    capped = min(available_frames, max_num_frames)
    if capped < 1:
        return 0
    return 1 + 4 * ((capped - 1) // 4)


def aligned_frame_indices(metadata: VideoMetadata, target_fps: float, num_frames: int) -> list[int]:
    """Map a shared target-FPS timeline to nearest source-frame indices."""
    if target_fps <= 0 or metadata.average_fps <= 0:
        raise ValueError("FPS values must be positive")
    indices = [round(frame_index * metadata.average_fps / target_fps) for frame_index in range(num_frames)]
    return [min(max(index, 0), metadata.num_frames - 1) for index in indices]


def _decode_json_payload(payload: object) -> object:
    if isinstance(payload, (bytes, bytearray)):
        payload = bytes(payload).decode("utf-8")
    if isinstance(payload, str):
        return json.loads(payload)
    return payload


def _conversation_messages(payload: object) -> list[dict[str, Any]]:
    decoded = _decode_json_payload(payload)
    if isinstance(decoded, dict):
        decoded = decoded.get("content")
    if not isinstance(decoded, list) or not decoded:
        raise ValueError("conversation must be a non-empty list")
    messages = decoded[0] if isinstance(decoded[0], list) else decoded
    if not isinstance(messages, list) or len(messages) != 2 or not all(isinstance(item, dict) for item in messages):
        raise ValueError("video editing conversation must contain exactly one user/assistant round")
    return messages


def parse_video_editing_conversation_with_references(payload: object) -> tuple[str, str, list[str], str]:
    """Return source, target, ordered reference-image keys, and instruction."""
    user_message, assistant_message = _conversation_messages(payload)
    if user_message.get("role") != "user" or assistant_message.get("role") != "assistant":
        raise ValueError("conversation roles must be user then assistant")

    user_content = user_message.get("content")
    assistant_content = assistant_message.get("content")
    if not isinstance(user_content, list) or not isinstance(assistant_content, list):
        raise ValueError("conversation content must be a list")

    source_keys = [item.get("video") for item in user_content if isinstance(item, dict) and item.get("type") == "video"]
    target_keys = [
        item.get("video") for item in assistant_content if isinstance(item, dict) and item.get("type") == "video"
    ]
    reference_keys = [
        item.get("image") for item in user_content if isinstance(item, dict) and item.get("type") == "image"
    ]
    text_parts = [
        str(item.get("text", "")).strip()
        for item in user_content
        if isinstance(item, dict) and item.get("type") == "text"
    ]
    instruction = " ".join(part for part in text_parts if part).strip()
    if len(source_keys) != 1 or not isinstance(source_keys[0], str):
        raise ValueError("user message must contain exactly one source video")
    if len(target_keys) != 1 or not isinstance(target_keys[0], str):
        raise ValueError("assistant message must contain exactly one target video")
    if source_keys[0] == target_keys[0]:
        raise ValueError("source and target video keys must differ")
    if not all(isinstance(key, str) for key in reference_keys):
        raise ValueError("user message contains an invalid reference image key")
    if len(reference_keys) != len(set(reference_keys)):
        raise ValueError("user message contains duplicate reference image keys")
    if not instruction:
        raise ValueError("editing instruction is empty")
    return source_keys[0], target_keys[0], reference_keys, instruction


def parse_video_editing_conversation(payload: object) -> tuple[str, str, str]:
    """Return the legacy source, target, and instruction tuple."""
    source_key, target_key, _, instruction = parse_video_editing_conversation_with_references(payload)
    return source_key, target_key, instruction


def _video_editing_conversation(source_key: str, target_key: str, instruction: str) -> dict[str, object]:
    """Build one paired-video editing conversation from selected media roles."""
    return {
        "content": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": source_key},
                    {"type": "text", "text": instruction},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "video", "video": target_key}],
            },
        ]
    }


class SelectAddRemoveVideoEditingCaption(Augmentor):
    """Sample an edit direction and caption variant from an augmentation JSON payload.

    Curated SVOR pairs always run from an object-present source video to an
    object-removed edited video. Removal examples preserve those roles. Addition
    examples reverse them so the object-removed video conditions generation of
    the original object-present video.
    """

    def __init__(
        self,
        input_keys: list | None = None,
        *,
        caption_augmentation_key: str = "caption_augmentation",
        media_key: str = "media",
        conversation_key: str = "texts",
        source_video_key: str = "source_video",
        edited_video_key: str = "edited_video",
        add_probability: float = 0.5,
        caption_variant_probabilities: dict[str, float] | None = None,
        args: dict | None = None,
    ) -> None:
        super().__init__(input_keys or [], None, args)
        if not 0.0 <= add_probability <= 1.0:
            raise ValueError("add_probability must be in [0, 1]")
        probabilities = dict(
            _DEFAULT_CAPTION_VARIANT_PROBABILITIES
            if caption_variant_probabilities is None
            else caption_variant_probabilities
        )
        if set(probabilities) != set(_CAPTION_VARIANTS):
            raise ValueError(f"caption_variant_probabilities must contain exactly {_CAPTION_VARIANTS}")
        normalized_probabilities = {name: float(probabilities[name]) for name in _CAPTION_VARIANTS}
        if any(not math.isfinite(value) or value < 0.0 for value in normalized_probabilities.values()):
            raise ValueError("caption variant probabilities must be finite and non-negative")
        if not math.isclose(sum(normalized_probabilities.values()), 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("caption variant probabilities must sum to 1")
        if source_video_key == edited_video_key:
            raise ValueError("source_video_key and edited_video_key must differ")

        self.caption_augmentation_key: str = caption_augmentation_key
        self.media_key: str = media_key
        self.conversation_key: str = conversation_key
        self.source_video_key: str = source_video_key
        self.edited_video_key: str = edited_video_key
        self.add_probability: float = add_probability
        self.caption_variant_probabilities: dict[str, float] = normalized_probabilities

    def __call__(self, data_dict: dict) -> dict | None:
        sample_key = data_dict.get("__key__", "unknown")
        try:
            payload = _decode_json_payload(data_dict[self.caption_augmentation_key])
            if not isinstance(payload, dict):
                raise ValueError("caption augmentation must decode to a dictionary")
            if set(payload) != set(_ADD_REMOVE_DIRECTIONS):
                raise ValueError(f"caption augmentation must contain exactly {_ADD_REMOVE_DIRECTIONS}")
            media = data_dict[self.media_key]
            if not isinstance(media, dict) or any(
                key not in media for key in (self.source_video_key, self.edited_video_key)
            ):
                raise ValueError("media must contain the configured source and edited videos")

            direction = "add" if random.random() < self.add_probability else "remove"
            variants = payload[direction]
            if not isinstance(variants, dict) or set(variants) != set(_CAPTION_VARIANTS):
                raise ValueError(f"caption augmentation {direction!r} must contain exactly {_CAPTION_VARIANTS}")
            caption_variant = random.choices(
                _CAPTION_VARIANTS,
                weights=[self.caption_variant_probabilities[name] for name in _CAPTION_VARIANTS],
                k=1,
            )[0]
            instruction = variants[caption_variant]
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError(f"caption augmentation {direction}.{caption_variant} must be a non-empty string")

            source_key = self.edited_video_key if direction == "add" else self.source_video_key
            target_key = self.source_video_key if direction == "add" else self.edited_video_key
            data_dict[self.conversation_key] = _video_editing_conversation(
                source_key,
                target_key,
                instruction.strip(),
            )
            data_dict["selected_edit_direction"] = direction
            data_dict["selected_caption_variant"] = caption_variant
            return data_dict
        except (KeyError, TypeError, ValueError) as error:
            log.warning(f"Rejecting add/remove caption payload {sample_key}: {error}", rank0_only=False)
            return None


class PairedVideoEditingToTrainingFormat(Augmentor):
    """Decode an aligned source/target video pair and optional reference images.

    Source and target frames are sampled on the same ``target_fps`` timeline and
    resized to the source aspect ratio. Their encoded durations may differ by at
    most one target-frame interval plus ``duration_ratio_tolerance`` of the longer
    clip. Explicit ``bernini_77f_source_sampling`` reproduces the generator input
    timeline for native-rate 77-80f sources paired with a 77f target. Reference
    images are emitted between source and target as independent
    one-frame vision items.
    """

    def __init__(
        self,
        input_keys: list | None = None,
        *,
        media_key: str = "media",
        conversation_key: str = "texts",
        target_fps: float = 16.0,
        max_num_frames: int = 93,
        native_fps_frame_limits: dict[float, int] | None = None,
        max_pixels: int = 512 * 512,
        padding_divisor: int = 16,
        duration_ratio_tolerance: float = 0.0,
        bernini_77f_source_sampling: bool = False,
        bernini_distilled_77f_prefix_sampling: bool = False,
        aspect_ratio_tolerance: float = 0.05,
        mean: float = 0.5,
        std: float = 0.5,
        num_decode_threads: int = 1,
        target_first_frame_probability: float = 0.0,
        max_reference_images: int = 4,
        min_reference_image_side: int = 128,
        resolution_hw: tuple[int, int] | None = None,
        args: dict | None = None,
    ) -> None:
        super().__init__(input_keys or [], None, args)
        if target_fps <= 0 or max_num_frames < 1:
            raise ValueError("target_fps and max_num_frames must be positive")
        native_limits = dict(native_fps_frame_limits or {})
        if any(
            type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0 or type(limit) is not int or limit < 1
            for fps, limit in native_limits.items()
        ):
            raise ValueError("Native FPS and frame limits must be positive finite rates and positive integers")
        if native_limits and (bernini_77f_source_sampling or bernini_distilled_77f_prefix_sampling):
            raise ValueError("Native FPS overrides cannot change a fixed Bernini sampling contract")
        if max_reference_images < 0:
            raise ValueError("max_reference_images must be non-negative")
        if min_reference_image_side <= 0:
            raise ValueError("min_reference_image_side must be positive")
        if not 0 <= duration_ratio_tolerance < 1 or not 0 <= aspect_ratio_tolerance < 1:
            raise ValueError("alignment tolerances must be in [0, 1)")
        if not 0 <= target_first_frame_probability <= 1:
            raise ValueError("target_first_frame_probability must be in [0, 1]")
        self.target_first_frame_probability = target_first_frame_probability
        self.bernini_77f_source_sampling = bernini_77f_source_sampling
        self.bernini_distilled_77f_prefix_sampling = bernini_distilled_77f_prefix_sampling
        if bernini_77f_source_sampling and bernini_distilled_77f_prefix_sampling:
            raise ValueError("Bernini linspace and distilled-prefix sampling are mutually exclusive")
        if bernini_distilled_77f_prefix_sampling and (max_num_frames != 77 or target_fps != 16.0):
            raise ValueError("Bernini distilled prefix sampling requires 77 target frames at 16 FPS")
        if bernini_77f_source_sampling and (max_num_frames != 77 or target_fps != 16.0):
            raise ValueError("Bernini source sampling requires 77 target frames at 16 FPS")
        self.media_key = media_key
        self.conversation_key = conversation_key
        self.target_fps = target_fps
        self.max_num_frames = max_num_frames
        self.native_fps_frame_limits = native_limits
        self.max_pixels = max_pixels
        self.padding_divisor = padding_divisor
        self.duration_ratio_tolerance = duration_ratio_tolerance
        self.aspect_ratio_tolerance = aspect_ratio_tolerance
        self.mean = mean
        self.std = std
        self.num_decode_threads = num_decode_threads
        self.max_reference_images = max_reference_images
        self.min_reference_image_side = min_reference_image_side
        # Fixed output grid (H, W): both clips are resized (smallest side) and center-cropped to it, exactly like the
        # multiview path and inference (``resize_and_center_crop_tensor``); clips whose aspect ratio is more than
        # ``aspect_ratio_tolerance`` away from the grid's are rejected instead of heavily cropped. None keeps the
        # area-capped (``max_pixels``) resize.
        self.resolution_hw = tuple(resolution_hw) if resolution_hw is not None else None

    @staticmethod
    def _media_bundle(payload: object) -> dict[str, bytes]:
        decoded = pickle.loads(payload) if isinstance(payload, (bytes, bytearray)) else payload
        if not isinstance(decoded, dict):
            raise ValueError("media payload must decode to a dictionary")
        if not all(isinstance(key, str) and isinstance(value, bytes) for key, value in decoded.items()):
            raise ValueError("media payload must contain only string-to-bytes entries")
        return decoded

    def _decode_reference_image(self, image_bytes: bytes) -> tuple[torch.Tensor, int, int]:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.load()
            image = image.convert("RGB")
            original_width, original_height = image.size
            if min(original_width, original_height) < self.min_reference_image_side:
                raise ValueError(
                    "reference_image_too_small:"
                    f"{original_width}x{original_height}:min_side={self.min_reference_image_side}"
                )
            width, height = get_max_pixels_resized_size(
                original_width,
                original_height,
                max_pixels=self.max_pixels,
                padding_constant=self.padding_divisor,
            )
            if min(width, height) < self.min_reference_image_side:
                raise ValueError(
                    f"reference_image_too_small_after_resize:{width}x{height}:min_side={self.min_reference_image_side}"
                )
            # Follow still-image preprocessing with bicubic resampling; source and
            # target videos use faster batched bilinear interpolation below.
            image = image.resize((width, height), resample=Image.Resampling.BICUBIC)
            tensor = transforms_F.pil_to_tensor(image)  # [C,H,W]
        if (self.mean, self.std) != (0.5, 0.5):
            tensor = transforms_F.normalize(tensor.float() / 255.0, mean=[self.mean] * 3, std=[self.std] * 3)  # [C,H,W]
        return tensor.unsqueeze(1), width, height  # [C,1,H,W]

    @staticmethod
    def _duration(metadata: VideoMetadata) -> float:
        return metadata.num_frames / metadata.average_fps

    def _validate_pair(self, source: VideoMetadata, target: VideoMetadata) -> tuple[float, int, int]:
        if source.height is None or source.width is None or target.height is None or target.width is None:
            raise ValueError("video dimensions are unavailable")
        source_duration = self._duration(source)
        target_duration = self._duration(target)
        longer_duration = max(source_duration, target_duration)
        if longer_duration <= 0:
            raise ValueError("video duration is not positive")
        duration_difference = abs(source_duration - target_duration)
        # Editing pairs should be temporally aligned. Permit one target-frame interval
        # for container/FPS metadata rounding, plus an explicitly configured ratio.
        duration_tolerance = 1.0 / self.target_fps + self.duration_ratio_tolerance * longer_duration
        # Bernini 77f generation samples the native-rate source using 4N+1
        # linspace indices before truncation. Opt in only for its known 77-80f
        # cohort; longer targets and arbitrary FPS/duration mismatches stay invalid.
        # The source-only tail is bounded; neither clip is stretched in time.
        bernini_pair = self.bernini_77f_source_sampling and self._is_bernini_77f_pair(source, target)
        if self.bernini_77f_source_sampling and not bernini_pair:
            raise ValueError("bernini_77f_pair_requires_77_80_source_77_target_at_16fps")
        # Distilled AV generation consumes the first 77 native source frames and
        # writes 77 target frames at 16 FPS; native source FPS is provenance here.
        distilled_pair = (
            self.bernini_distilled_77f_prefix_sampling
            and source.num_frames >= 77
            and target.num_frames == 77
            and math.isfinite(source.average_fps)
            and source.average_fps > 0
            and math.isclose(target.average_fps, 16.0, rel_tol=0.0, abs_tol=1e-6)
        )
        if self.bernini_distilled_77f_prefix_sampling and not distilled_pair:
            raise ValueError("bernini_distilled_prefix_requires_source_at_least77_target77_at16fps")
        if duration_difference > duration_tolerance and not (bernini_pair or distilled_pair):
            raise ValueError(f"duration_mismatch:{source_duration:.3f}:{target_duration:.3f}")

        source_aspect = source.width / source.height
        target_aspect = target.width / target.height
        aspect_delta = abs(source_aspect - target_aspect) / max(source_aspect, target_aspect)
        if aspect_delta > self.aspect_ratio_tolerance:
            raise ValueError(f"aspect_ratio_mismatch:{source_aspect:.3f}:{target_aspect:.3f}")

        common_duration = target_duration if distilled_pair else min(source_duration, target_duration)
        available_frames = max(1, math.floor(common_duration * self.target_fps))
        num_frames = valid_video_frame_count(available_frames, self.max_num_frames)
        if num_frames < 1:
            raise ValueError("pair has no decodable common frames")
        if self.resolution_hw is not None:
            height, width = self.resolution_hw
            grid_aspect = width / height
            grid_delta = abs(source_aspect - grid_aspect) / max(source_aspect, grid_aspect)
            if grid_delta > self.aspect_ratio_tolerance:
                raise ValueError(f"aspect_ratio_off_grid:{source.width}x{source.height}:grid={width}x{height}")
            return common_duration, width, height
        width, height = get_max_pixels_resized_size(
            source.width,
            source.height,
            max_pixels=self.max_pixels,
            padding_constant=self.padding_divisor,
        )
        return common_duration, width, height

    @staticmethod
    def _is_bernini_77f_pair(source: VideoMetadata, target: VideoMetadata) -> bool:
        return (
            77 <= source.num_frames <= 80
            and target.num_frames == 77
            and math.isclose(source.average_fps, 16.0, rel_tol=0.0, abs_tol=1e-6)
            and math.isclose(target.average_fps, 16.0, rel_tol=0.0, abs_tol=1e-6)
        )

    @staticmethod
    def _bernini_source_frame_indices(source_frames: int) -> list[int]:
        # Match e6c2cf11 smart_video_nframes(fps=16, frame_factor=4,
        # max_frames=77, add_one=True): round the complete 4N+1 linspace FIRST,
        # then truncate to 77. For 80f this repeats one middle source frame.
        sampled_frames = 1 + 4 * (source_frames // 4)
        return [int(index) for index in torch.linspace(0, source_frames - 1, sampled_frames).round().tolist()][:77]

    def _probe_pair(self, source_bytes: bytes, target_bytes: bytes) -> tuple[VideoMetadata, VideoMetadata]:
        return (
            probe_video(source_bytes, include_dimensions=True, num_threads=self.num_decode_threads),
            probe_video(target_bytes, include_dimensions=True, num_threads=self.num_decode_threads),
        )

    def _decode_pair(
        self, source_bytes: bytes, target_bytes: bytes, metadata: tuple[VideoMetadata, VideoMetadata] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, VideoMetadata, int, int]:
        if metadata is None:
            metadata = self._probe_pair(source_bytes, target_bytes)
        source_metadata, target_metadata = metadata
        common_duration, width, height = self._validate_pair(source_metadata, target_metadata)
        available_frames = max(1, math.floor(common_duration * self.target_fps))
        # The validated Bernini cohort always contains exactly 77 target frames.
        # Near-16 FPS metadata must not floor its duration down to 76 (then 73).
        num_frames = (
            77
            if self.bernini_77f_source_sampling or self.bernini_distilled_77f_prefix_sampling
            else valid_video_frame_count(available_frames, self.max_num_frames)
        )
        source_indices = (
            self._bernini_source_frame_indices(source_metadata.num_frames)
            if self.bernini_77f_source_sampling
            else list(range(77))
            if self.bernini_distilled_77f_prefix_sampling
            else aligned_frame_indices(source_metadata, self.target_fps, num_frames)
        )
        target_indices = (
            list(range(77))
            if self.bernini_77f_source_sampling or self.bernini_distilled_77f_prefix_sampling
            else aligned_frame_indices(target_metadata, self.target_fps, num_frames)
        )
        source_tchw, _ = decode_frames_tchw_uint8(  # [T,C,Hs,Ws]
            source_bytes, source_indices, num_threads=self.num_decode_threads
        )
        target_tchw, _ = decode_frames_tchw_uint8(  # [T,C,Ht,Wt]
            target_bytes, target_indices, num_threads=self.num_decode_threads
        )
        # Batched bilinear resizing keeps video preprocessing inexpensive. Both sides
        # take the identical path, preserving source/target spatial alignment.
        if self.resolution_hw is not None:
            source_tchw = resize_and_center_crop_tensor(source_tchw.float(), height, width)  # [T,C,H,W]
            target_tchw = resize_and_center_crop_tensor(target_tchw.float(), height, width)  # [T,C,H,W]
        else:
            source_tchw = F.interpolate(
                source_tchw.float(), size=(height, width), mode="bilinear", align_corners=False
            )  # [T,C,H,W]
            target_tchw = F.interpolate(
                target_tchw.float(), size=(height, width), mode="bilinear", align_corners=False
            )  # [T,C,H,W]
        if (self.mean, self.std) == (0.5, 0.5):
            # Keep prefetched pixels compact; the model normalizes uint8 on GPU.
            source_pixels = source_tchw.round().clamp_(0, 255).to(torch.uint8)  # [T,C,H,W]
            target_pixels = target_tchw.round().clamp_(0, 255).to(torch.uint8)  # [T,C,H,W]
            source_cthw = source_pixels.permute(1, 0, 2, 3).contiguous()  # [C,T,H,W]
            target_cthw = target_pixels.permute(1, 0, 2, 3).contiguous()  # [C,T,H,W]
        else:
            source_cthw = source_tchw.permute(1, 0, 2, 3).contiguous() / 255.0  # [C,T,H,W]
            target_cthw = target_tchw.permute(1, 0, 2, 3).contiguous() / 255.0  # [C,T,H,W]
            source_cthw = (source_cthw - self.mean) / self.std  # [C,T,H,W]
            target_cthw = (target_cthw - self.mean) / self.std  # [C,T,H,W]
        return source_cthw, target_cthw, source_metadata, width, height

    def __call__(self, data_dict: dict) -> dict | None:
        sample_key = data_dict.get("__key__", "unknown")
        try:
            source_key, target_key, reference_keys, instruction = parse_video_editing_conversation_with_references(
                data_dict[self.conversation_key]
            )
            if len(reference_keys) > self.max_reference_images:
                raise ValueError(
                    f"sample has {len(reference_keys)} reference images; maximum is {self.max_reference_images}"
                )
            media = self._media_bundle(data_dict[self.media_key])
            required_keys = [source_key, target_key, *reference_keys]
            missing_keys = [key for key in required_keys if key not in media]
            if missing_keys:
                raise ValueError(f"conversation references media keys absent from the bundle: {missing_keys}")
            decoder = self
            pair_metadata = None
            if self.native_fps_frame_limits:
                pair_metadata = self._probe_pair(media[source_key], media[target_key])
                for fps, limit in self.native_fps_frame_limits.items():
                    if all(
                        math.isclose(metadata.average_fps, fps, rel_tol=0.0, abs_tol=1e-3) for metadata in pair_metadata
                    ):
                        # Keep the reusable worker transform unchanged between
                        # samples, including when native 16/24-FPS rows interleave.
                        decoder = copy.copy(self)
                        decoder.target_fps = fps
                        decoder.max_num_frames = limit
                        break
            source_cthw, target_cthw, _, width, height = decoder._decode_pair(
                media[source_key], media[target_key], pair_metadata
            )
            references = [self._decode_reference_image(media[key]) for key in reference_keys]
            reference_tensors = [tensor for tensor, _, _ in references]
            num_frames = source_cthw.shape[1]
            if self.target_first_frame_probability and num_frames < 5:
                raise ValueError("target first-frame conditioning requires generated frames after the prefix")
            condition_target_first_frame = (
                self.target_first_frame_probability > 0 and random.random() < self.target_first_frame_probability
            )
            data_dict["video"] = [source_cthw, *reference_tensors, target_cthw]
            data_dict["ai_caption"] = instruction
            data_dict["selected_caption_type"] = "editing_instruction"
            data_dict["fps"] = decoder.target_fps
            data_dict["num_frames"] = num_frames
            data_dict["image_size"] = [
                torch.tensor([height, width, height, width], dtype=torch.float),
                *[
                    torch.tensor([reference_height, reference_width] * 2, dtype=torch.float)
                    for _, reference_width, reference_height in references
                ],
                torch.tensor([height, width, height, width], dtype=torch.float),
            ]
            data_dict.setdefault("dataset_name", "video_editing")
            # A single-clip editing pair is non-rig video: the documented singleton -1 keeps the rig view
            # embedding (``num_view_embeddings > 0``) from rejecting the batch when this stream is mixed with
            # multiview streams (see ``rig_view_embedding.vision_view_ids``).
            data_dict.setdefault("view_indices_selection", torch.tensor([-1], dtype=torch.int64))
            data_dict["sequence_plan"] = SequencePlan(
                has_text=True,
                has_vision=True,
                # In multi-item packing this applies to the final target only.
                # The causal VAE encodes its first frame independently of future frames.
                condition_frame_indexes_vision=[0] if condition_target_first_frame else [],
                # Source and target videos are frame-aligned. Reference images remain
                # independent because their one-frame temporal grid differs from the videos.
                share_vision_temporal_positions=not reference_tensors,
                vision_temporal_position_groups=[0, *([None] * len(reference_tensors)), 0]
                if reference_tensors
                else None,
            )
            return data_dict
        except Exception as error:
            log.warning(f"Rejecting video editing sample {sample_key}: {error}", rank0_only=False)
            return None

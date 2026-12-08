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

"""Select visible caption boxes for camera-local flow-matching ROI weights."""

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, replace
from typing import Any

import torch

BBOX_COORDINATE_MAX: float = 1000.0


@dataclass(frozen=True)
class _ParsedCaptionObject:
    """One structured-caption object observation and its prompt-field source spans."""

    object_type: str
    bbox_xyxy: tuple[float, float, float, float]  # Normalized XYXY in [0, 1000].
    bbox_reference_time_s: float
    description_char_span: tuple[int, int]
    bbox_char_span: tuple[int, int]


@dataclass(frozen=True)
class _ParsedDecomposedCaption:
    """Structured objects and source spans for caption supervision."""

    dynamic_objects: list[_ParsedCaptionObject]
    static_objects: list[_ParsedCaptionObject]
    structured_json_end: int


def _find_json_field_value_span(raw_object: str, field_name: str) -> tuple[Any, tuple[int, int]] | None:
    """Return a direct object's field without matching keys in nested values."""
    # The outer parser has already validated this JSON object.
    position = len(raw_object) - len(raw_object.lstrip()) + 1
    decoder = json.JSONDecoder()
    while True:
        while raw_object[position].isspace():
            position += 1
        if raw_object[position] == "}":
            return None
        key, position = decoder.raw_decode(raw_object, position)
        position = raw_object.index(":", position) + 1
        while raw_object[position].isspace():
            position += 1
        value_start = position
        value, position = decoder.raw_decode(raw_object, position)
        if key == field_name:
            return value, (value_start, position)
        while raw_object[position].isspace():
            position += 1
        if raw_object[position] == ",":
            position += 1


def _iter_json_array_object_spans(raw_json: str, field_name: str) -> list[tuple[dict[str, Any], int, int]]:
    """Decode object entries in a named JSON array while retaining source spans."""
    field = _find_json_field_value_span(raw_json, field_name)
    if field is None or not isinstance(field[0], list):
        return []
    position = field[1][0] + 1

    decoder = json.JSONDecoder()
    objects: list[tuple[dict[str, Any], int, int]] = []
    for _ in field[0]:
        while raw_json[position].isspace() or raw_json[position] == ",":
            position += 1
        value, value_end = decoder.raw_decode(raw_json, position)
        if isinstance(value, dict):
            objects.append((value, position, value_end))
        position = value_end
    return objects


def _json_string_value_span(raw_json: str, field_name: str) -> tuple[str, tuple[int, int]] | None:
    """Return a decoded JSON string and the source span inside its quotes."""
    field = _find_json_field_value_span(raw_json, field_name)
    if field is None:
        return None
    value, (value_start, value_end) = field
    if not isinstance(value, str):
        return None
    return value, (value_start + 1, value_end - 1)


def _parse_caption_object_array(
    raw_json: str, field_name: str, object_type: str, default_time_s: float
) -> list[_ParsedCaptionObject]:
    """Parse flat boxes or track observations, retaining their exact source spans."""
    objects: list[_ParsedCaptionObject] = []
    for value, object_start, object_end in _iter_json_array_object_spans(raw_json, field_name):
        raw_object = raw_json[object_start:object_end]
        description_field = _json_string_value_span(raw_object, "description")
        if description_field is None:
            continue
        _, description_span = description_field
        observations = (
            _iter_json_array_object_spans(raw_object, "track") if "track" in value else [(value, 0, len(raw_object))]
        )
        for _, start, end in observations:
            raw_observation = raw_object[start:end]
            bbox_field = _find_json_field_value_span(raw_observation, "bbox_2d")
            time_field = _find_json_field_value_span(raw_observation, "time_s")
            if bbox_field is None or ("track" in value and time_field is None):
                continue
            try:
                bbox = _validate_normalized_bbox(bbox_field[0])
                time_s = float(time_field[0]) if time_field is not None else default_time_s
            except (TypeError, ValueError):
                continue
            if not math.isfinite(time_s):
                continue
            offset = object_start + start
            objects.append(
                _ParsedCaptionObject(
                    object_type=object_type,
                    bbox_xyxy=bbox,
                    bbox_reference_time_s=time_s,
                    description_char_span=(object_start + description_span[0], object_start + description_span[1]),
                    bbox_char_span=(offset + bbox_field[1][0], offset + bbox_field[1][1]),
                )
            )
    return objects


def _parse_decomposed_caption(caption: str) -> _ParsedDecomposedCaption | None:
    """Parse the leading structured JSON from an augmented training caption.

    Duration, FPS, and resolution text may be appended after the JSON by the
    dataset pipeline. ``JSONDecoder.raw_decode`` deliberately stops at the end
    of the first JSON value so those suffixes do not affect parsing.
    """
    marker = "STRUCTURED_JSON:"
    if marker in caption:
        start = caption.index(marker) + len(marker)
        parsed = _parse_decomposed_caption(caption[start:])
        if parsed is None:
            return None

        def shift(obj: _ParsedCaptionObject) -> _ParsedCaptionObject:
            return replace(
                obj,
                description_char_span=tuple(value + start for value in obj.description_char_span),
                bbox_char_span=tuple(value + start for value in obj.bbox_char_span),
            )

        return _ParsedDecomposedCaption(
            dynamic_objects=[shift(obj) for obj in parsed.dynamic_objects],
            static_objects=[shift(obj) for obj in parsed.static_objects],
            structured_json_end=parsed.structured_json_end + start,
        )
    leading_whitespace = len(caption) - len(caption.lstrip())
    try:
        structured, structured_end = json.JSONDecoder().raw_decode(caption, leading_whitespace)
    except json.JSONDecodeError:
        return None
    if not isinstance(structured, dict):
        return None

    reference = structured.get("bbox_2d_reference")
    if reference is None:
        reference = {}
    if not isinstance(reference, dict):
        return None
    try:
        default_time_s = float(reference.get("time_offset_s", 0.0))
    except (TypeError, ValueError):
        return None
    raw_json = caption[:structured_end]
    return _ParsedDecomposedCaption(
        dynamic_objects=_parse_caption_object_array(raw_json, "dynamic_objects", "dynamic", default_time_s),
        static_objects=_parse_caption_object_array(raw_json, "static_objects", "static", default_time_s),
        structured_json_end=structured_end,
    )


def _crop_caption_objects(
    candidates: list[_ParsedCaptionObject],
    original_hw: tuple[int, int],
    target_hw: tuple[int, int],
) -> list[_ParsedCaptionObject]:
    """Map normalized source-image box edges through the decoder's center crop.

    Resize uses ceil and torchvision center_crop rounds offsets half to even.
    Caption strings/token spans stay intact; only the visual supervision moves.
    Fully cropped objects cannot supervise visible video patches.
    """
    original_h, original_w = original_hw
    target_h, target_w = target_hw
    scale = max(target_h / original_h, target_w / original_w)
    resized_h, resized_w = math.ceil(original_h * scale), math.ceil(original_w * scale)
    top, left = round((resized_h - target_h) / 2), round((resized_w - target_w) / 2)
    result = []
    for candidate in candidates:
        x0, y0, x1, y1 = candidate.bbox_xyxy
        box = (
            max(0.0, min(1000.0, (x0 * resized_w / 1000 - left) * 1000 / target_w)),
            max(0.0, min(1000.0, (y0 * resized_h / 1000 - top) * 1000 / target_h)),
            max(0.0, min(1000.0, (x1 * resized_w / 1000 - left) * 1000 / target_w)),
            max(0.0, min(1000.0, (y1 * resized_h / 1000 - top) * 1000 / target_h)),
        )
        if box[0] < box[2] and box[1] < box[3]:
            result.append(replace(candidate, bbox_xyxy=box))
    return result


def prepare_caption_roi_metadata(
    caption: str, original_hw: tuple[int, int], target_hw: tuple[int, int]
) -> dict[str, Any]:
    """Parse and crop annotations in the dataloader; retain caption character spans."""
    parsed = _parse_decomposed_caption(caption)
    if parsed is None:
        return {"objects": [], "structured_json_end": 0}
    objects = _crop_caption_objects(parsed.dynamic_objects + parsed.static_objects, original_hw, target_hw)
    return {"objects": [asdict(obj) for obj in objects], "structured_json_end": parsed.structured_json_end}


def _validate_normalized_bbox(
    bbox_xyxy: tuple[float, float, float, float] | list[float],
) -> tuple[float, float, float, float]:
    """Validate and return an XYXY bbox normalized independently to [0, 1000]."""
    if len(bbox_xyxy) != 4:
        raise ValueError("A normalized bbox must contain four XYXY coordinates")
    x_min, y_min, x_max, y_max = (float(value) for value in bbox_xyxy)
    if not all(math.isfinite(value) for value in (x_min, y_min, x_max, y_max)):
        raise ValueError("Normalized bbox coordinates must be finite")
    if not (0.0 <= x_min < x_max <= BBOX_COORDINATE_MAX):
        raise ValueError("Normalized bbox x coordinates must satisfy 0 <= x_min < x_max <= 1000")
    if not (0.0 <= y_min < y_max <= BBOX_COORDINATE_MAX):
        raise ValueError("Normalized bbox y coordinates must satisfy 0 <= y_min < y_max <= 1000")
    return x_min, y_min, x_max, y_max


@dataclass(frozen=True)
class CaptionROICandidate:
    """One caption box whose text and timestamp survived preprocessing."""

    object_type: str
    bbox_xyxy: tuple[float, float, float, float]
    latent_frame_index: int


def _find_subsequence(haystack: list[int], needle: list[int]) -> int | None:
    """Return the first exact token-subsequence offset."""
    if not needle:
        return None
    limit = len(haystack) - len(needle) + 1
    for start in range(max(0, limit)):
        if haystack[start : start + len(needle)] == needle:
            return start
    return None


def _find_caption_offset(decoded_prompt: str, caption: str, structured_json_end: int) -> int | None:
    """Locate a caption even when tokenizer truncation removed its suffix."""
    caption_offset = decoded_prompt.find(caption)
    if caption_offset >= 0:
        return caption_offset

    max_prefix_length = min(len(caption), structured_json_end, 256)
    prefix_lengths = sorted({max_prefix_length, 128, 64, 32}, reverse=True)
    for prefix_length in prefix_lengths:
        if prefix_length <= 0 or prefix_length > max_prefix_length:
            continue
        caption_offset = decoded_prompt.find(caption[:prefix_length])
        if caption_offset >= 0:
            return caption_offset
    return None


def build_caption_roi_candidates(
    *,
    caption: str,
    annotations: dict[str, Any],
    input_token_ids: list[int],
    packed_text_ids: torch.Tensor,  # [N_view_text]
    tokenizer: Any,
    include_static_objects: bool,
    vision_fps: float,
    temporal_compression_factor: int,
    num_latent_frames: int,
    time_offset_s: float = 0.0,
) -> list[CaptionROICandidate]:
    """Keep boxes with complete description/bbox fields in the actual model caption."""
    caption_objects = [
        _ParsedCaptionObject(**obj)
        for obj in annotations["objects"]
        if include_static_objects or obj["object_type"] == "dynamic"
    ]
    if not caption_objects:
        return []

    packed_ids = packed_text_ids.detach().cpu().tolist()
    packed_offset = _find_subsequence(packed_ids, input_token_ids)
    if packed_offset is None:
        return []
    decoded_prompt = tokenizer.decode(input_token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    caption_offset = _find_caption_offset(decoded_prompt, caption, annotations["structured_json_end"])
    if caption_offset is None:
        return []

    def complete_span(span: tuple[int, int]) -> bool:
        """Skip annotations whose description or box was removed by truncation."""
        start, end = caption_offset + span[0], caption_offset + span[1]
        return end > start and decoded_prompt[start:end] == caption[span[0] : span[1]]

    max_pixel_frame_index = (num_latent_frames - 1) * temporal_compression_factor
    candidates: list[CaptionROICandidate] = []
    for caption_object in caption_objects:
        pixel_frame_index = int(math.floor((caption_object.bbox_reference_time_s - time_offset_s) * vision_fps + 0.5))
        if pixel_frame_index < 0 or pixel_frame_index > max_pixel_frame_index:
            continue
        # The causal VAE keeps frame zero, then groups subsequent frames by compression.
        latent_frame_index = (pixel_frame_index + temporal_compression_factor - 1) // temporal_compression_factor
        if not complete_span(caption_object.description_char_span) or not complete_span(caption_object.bbox_char_span):
            continue
        candidates.append(
            CaptionROICandidate(
                object_type=caption_object.object_type,
                bbox_xyxy=caption_object.bbox_xyxy,
                latent_frame_index=latent_frame_index,
            )
        )
    return candidates


def _selection_seed(sample_id: str, iteration: int, seed: int) -> int:
    """Return a stable seed independent of Python's randomized hash state."""
    payload = f"{seed}:{iteration}:{sample_id}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), byteorder="little")


def select_rotating_caption_candidates(
    candidates: list[CaptionROICandidate],
    *,
    max_objects: int,
    sample_id: str,
    iteration: int,
    seed: int,
) -> list[CaptionROICandidate]:
    """Cover latent times and object classes before filling statelessly shuffled slots."""
    if len(candidates) <= max_objects:
        return list(candidates)

    rng = random.Random(_selection_seed(sample_id, iteration, seed))
    groups: dict[tuple[int, str], list[int]] = {}
    for candidate_index, candidate in enumerate(candidates):
        groups.setdefault((candidate.latent_frame_index, candidate.object_type), []).append(candidate_index)
    for group_indices in groups.values():
        rng.shuffle(group_indices)

    all_times = sorted({candidate.latent_frame_index for candidate in candidates})
    if len(all_times) > max_objects:
        # Preserve temporal endpoints when the object budget cannot cover every time.
        selected_time_slots = [
            math.floor(slot * (len(all_times) - 1) / max(1, max_objects - 1) + 0.5) for slot in range(max_objects)
        ]
        covered_times = [all_times[slot] for slot in selected_time_slots]
    else:
        covered_times = all_times

    selected_indices: list[int] = []
    selected_index_set: set[int] = set()
    for latent_frame_index in covered_times:
        stratum_keys = [key for key in groups if key[0] == latent_frame_index]
        rng.shuffle(stratum_keys)
        candidate_index = groups[stratum_keys[0]][0]
        selected_indices.append(candidate_index)
        selected_index_set.add(candidate_index)

    remaining_strata = list(groups)
    rng.shuffle(remaining_strata)
    for stratum_key in remaining_strata:
        if len(selected_indices) >= max_objects:
            break
        candidate_index = next(
            (index for index in groups[stratum_key] if index not in selected_index_set),
            None,
        )
        if candidate_index is not None:
            selected_indices.append(candidate_index)
            selected_index_set.add(candidate_index)

    remaining_indices = [index for index in range(len(candidates)) if index not in selected_index_set]
    rng.shuffle(remaining_indices)
    selected_indices.extend(remaining_indices[: max_objects - len(selected_indices)])
    return [candidates[index] for index in selected_indices]


def build_caption_roi_mask(
    candidates: list[CaptionROICandidate],
    *,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    spatial_dilation: int,
    temporal_dilation: int,
) -> torch.Tensor:  # returns: [T,H,W]
    """Rasterize selected caption boxes at their reference times on the VAE latent grid."""
    roi_mask = torch.zeros((num_latent_frames, latent_height, latent_width), dtype=torch.bool)  # [T,H,W]
    if not candidates:
        return roi_mask
    candidate_boxes = torch.tensor([candidate.bbox_xyxy for candidate in candidates], dtype=torch.float32)  # [O,4]
    # ROI includes every latent cell with positive bbox intersection.
    scale = candidate_boxes.new_tensor([latent_width, latent_height, latent_width, latent_height])  # [4]
    x0, y0, x1, y1 = (candidate_boxes * scale / BBOX_COORDINATE_MAX).unbind(dim=1)  # each: [O]
    x = torch.arange(latent_width, dtype=torch.float32)  # [W]
    y = torch.arange(latent_height, dtype=torch.float32)  # [H]
    overlap_x = (torch.minimum(x1[:, None], x[None, :] + 1) - torch.maximum(x0[:, None], x[None, :])).clamp_min(
        0.0
    )  # [O,W]
    overlap_y = (torch.minimum(y1[:, None], y[None, :] + 1) - torch.maximum(y0[:, None], y[None, :])).clamp_min(
        0.0
    )  # [O,H]
    spatial_masks = overlap_y[:, :, None] * overlap_x[:, None, :] > 0.0  # [O,H,W]
    for candidate, spatial_mask in zip(candidates, spatial_masks, strict=True):
        roi_mask[candidate.latent_frame_index] |= spatial_mask  # [H,W]

    if spatial_dilation > 0 or temporal_dilation > 0:
        pooled_mask = torch.nn.functional.max_pool3d(
            roi_mask[None, None].float(),
            kernel_size=(2 * temporal_dilation + 1, 2 * spatial_dilation + 1, 2 * spatial_dilation + 1),
            stride=1,
            padding=(temporal_dilation, spatial_dilation, spatial_dilation),
        )  # [1,1,T,H,W]
        roi_mask = pooled_mask[0, 0] > 0.0  # [T,H,W]
    return roi_mask

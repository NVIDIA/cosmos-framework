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

# Lance-backed SFT *video* dataset. All the Lance plumbing (table mirroring,
# sharding, caption/window construction, download prefetch, tokenization) lives
# in ``LanceSFTDatasetBase``; this module only adds video decoding + cropping.

import json
import math
import random
import re
from typing import Any, Optional

import numpy as np
import torch

from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.datasets.generator.local_datasets.helper import (
    ffmpeg_decode_video,
    find_first_string_value,
    get_aspect_ratio,
    get_video_metadata,
    normalize_unicode_to_ascii,
    random_dropout_caption_fields,
    sample_caption,
)
from cosmos_framework.datasets.generator.local_datasets.lance_sft_dataset import (
    _BASE_MEDIA_COLUMNS,
    _NULL_TEXT,
    DEFAULT_CREDENTIAL_PATH,
    LanceSFTDatasetBase,
)
from cosmos_framework.datasets.generator.utils import VIDEO_RES_SIZE_INFO
from cosmos_framework.runtime.logging import log


# Plain-text caption columns. Each becomes a "dense" caption window (wrapped as
# ``{"temporal_caption": ...}`` by ``process_one_sample``).
_TEXT_CAPTION_FIELDS: tuple[str, ...] = (
    "caption_dense",
    "caption_descriptive",
    "caption_short",
    "original_caption",
    "original_prompt",
    "seed21pro_fps2_thinking_low_set1",
)

# Structured (JSON) caption columns. Each holds a dict keyed by
# ``chunk_<start>_<end>`` mapping to ``{"caption": <json-string>, "start_frame",
# "end_frame"}``. ``rewrite_ego`` selects the egocentric rewrite that promotes
# ``actions[0]["description"]`` to ``temporal_caption`` (matching
# ``json_sdg2p2._preprocess_wds_metadata``); cosmos-captioner JSON already
# carries ``temporal_caption`` and is used verbatim.
_STRUCTURED_CAPTION_FIELDS: tuple[tuple[str, bool], ...] = (
    ("vid_captioning_cosmos_captioner_t2v_v1_seed21pro_set1_full_video_600_caption_cosmos_captioner_t2v", False),
    ("caption_cosmos_captioner_t2v", False),
    ("caption_ego_structured", True),
)
_STRUCTURED_BY_NAME: dict[str, bool] = dict(_STRUCTURED_CAPTION_FIELDS)

# ``t2w_windows`` is a JSON list of temporal windows; each window may bundle
# several caption variants. Selecting it picks a window uniformly, then a
# caption variant uniformly within that window.
_T2W_WINDOWS_KEY = "t2w_windows"

# Prefer the long-clip seed21pro cosmos-captioner column over the shorter
# ``caption_cosmos_captioner_t2v`` when both are weighted and the preferred
# column is populated on the row (typically videos with >400 frames).
_PREFERRED_CAPTIONER_KEY = (
    "vid_captioning_cosmos_captioner_t2v_v1_seed21pro_set1_full_video_600_caption_cosmos_captioner_t2v"
)
_FALLBACK_CAPTIONER_KEY = "caption_cosmos_captioner_t2v"

# Timecode prefixes in seed21pro-style dense captions, e.g. ``[0.0s-1.7s]: ``.
_TIMECODE_PREFIX_RE = re.compile(r"\[\d+(?:\.\d+)?s-\d+(?:\.\d+)?s\]:\s*")

# "legacy": an integer stride with a small crop; "full_span": the whole caption window, both endpoints included.
_TEMPORAL_SAMPLING_MODES: tuple[str, ...] = ("legacy", "full_span")
# The highest effective FPS either sampler emits.
_MAX_EFFECTIVE_FPS: float = 36.0

# All caption columns a user may reference via ``caption_keys``.
_ALL_CAPTION_KEYS: tuple[str, ...] = (
    *_TEXT_CAPTION_FIELDS,
    *(f for f, _ in _STRUCTURED_CAPTION_FIELDS),
    _T2W_WINDOWS_KEY,
)
# Default sampling weights across caption columns (used when ``caption_keys`` is None).
_DEFAULT_CAPTION_KEYS: dict[str, float] = {
    "caption_dense": 0.7,
    "caption_descriptive": 0.2,
    "caption_short": 0.1,
    "original_caption": 0.0,
    "original_prompt": 0.0,
    "seed21pro_fps2_thinking_low_set1": 0.0,
    "vid_captioning_cosmos_captioner_t2v_v1_seed21pro_set1_full_video_600_caption_cosmos_captioner_t2v": 0.0,
    "caption_cosmos_captioner_t2v": 0.2,
    "caption_ego_structured": 0.2,
    "t2w_windows": 1.0,
}


class LanceSFTVideoDataset(LanceSFTDatasetBase):
    """Lance-backed SFT dataset that decodes videos referenced by ``clip_url``."""

    DEFAULT_DATASOURCE_NAME = "lance_sft_video"

    ALL_CAPTION_KEYS = _ALL_CAPTION_KEYS
    DEFAULT_CAPTION_KEYS = _DEFAULT_CAPTION_KEYS
    STRUCTURED_BY_NAME = _STRUCTURED_BY_NAME
    T2W_WINDOWS_KEY = _T2W_WINDOWS_KEY

    def __init__(
        self,
        lance_uri: str,
        credential_path: str,
        num_video_frames: int,
        resolution: str,
        tokenizer_config: Optional[Any] = None,
        cfg_dropout_rate: float = 0.0,
        conditioning_fps: float = 24,
        conditioning_fps_noise_std: float = 0.0,
        conditioning_config: dict[int, float] | None = None,
        temporal_compression_factor: int = 4,
        caption_keys: dict[str, float] | None = None,
        required_caption_key: str | None = None,
        global_shuffle_seed: int = 1234,
        num_download_threads: int = 4,
        max_samples_per_shard: int | None = None,
        datasource_name: str | None = None,
        sample_weight_column: str = "sample_weight",
        temporal_sampling_mode: str = "legacy",
    ):
        self.num_video_frames = num_video_frames
        self.min_num_video_frames = 61
        # self.min_num_video_frames = 125
        self.max_temporal_crop_frames = 8
        self.conditioning_fps = conditioning_fps
        self.conditioning_fps_noise_std = conditioning_fps_noise_std
        self.temporal_compression_factor = temporal_compression_factor
        if temporal_sampling_mode not in _TEMPORAL_SAMPLING_MODES:
            raise ValueError(
                f"temporal_sampling_mode must be one of {_TEMPORAL_SAMPLING_MODES}, got {temporal_sampling_mode!r}."
            )
        self.temporal_sampling_mode: str = temporal_sampling_mode

        self.conditioning_config: dict[int, float] | None = None
        if conditioning_config is not None:
            total_prob = sum(conditioning_config.values())
            assert total_prob > 0, "conditioning_config probabilities must sum to a positive number"
            self.conditioning_config = {k: v / total_prob for k, v in conditioning_config.items()}
            log.info(f"Conditioning config: {self.conditioning_config}")

        super().__init__(
            lance_uri=lance_uri,
            credential_path=credential_path,
            resolution=resolution,
            tokenizer_config=tokenizer_config,
            cfg_dropout_rate=cfg_dropout_rate,
            caption_keys=caption_keys,
            required_caption_key=required_caption_key,
            global_shuffle_seed=global_shuffle_seed,
            num_download_threads=num_download_threads,
            max_samples_per_shard=max_samples_per_shard,
            datasource_name=datasource_name,
            sample_weight_column=sample_weight_column,
        )

    def _res_size_info(self) -> dict[str, Any]:
        return VIDEO_RES_SIZE_INFO

    def _media_columns(self) -> list[str]:
        # ``nb_frames`` is needed to bound whole-video caption windows.
        return [*_BASE_MEDIA_COLUMNS, "nb_frames", "framerate", "width", "height"]

    # ------------------------------------------------------------------ #
    # Caption / temporal-window construction (video-specific)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _chunks_to_windows(chunk_json_str: str, rewrite_ego: bool) -> list[dict[str, Any]]:
        """Convert a structured (chunked) caption column into caption_json windows.

        Each chunk becomes a single-caption window keyed ``caption_json`` so
        ``process_one_sample`` applies its structured-caption handling. Malformed
        chunks are skipped rather than failing the whole row.
        """
        windows: list[dict[str, Any]] = []
        try:
            chunks = json.loads(chunk_json_str)
        except (json.JSONDecodeError, TypeError):
            return windows
        if not isinstance(chunks, dict):
            return windows
        for chunk in chunks.values():
            if not isinstance(chunk, dict):
                continue
            inner_raw = chunk.get("caption")
            if not inner_raw or not isinstance(inner_raw, str):
                continue
            try:
                start_frame = int(chunk["start_frame"])
                end_frame = int(chunk["end_frame"])
            except (KeyError, TypeError, ValueError):
                continue
            if rewrite_ego:
                # Egocentric inner JSON carries ``cinematography`` + ``actions``;
                # promote the first action description to ``temporal_caption``.
                try:
                    inner = json.loads(inner_raw)
                    actions = inner.get("actions") or []
                    if not actions:
                        continue
                    rewritten = {
                        "cinematography": inner.get("cinematography"),
                        "temporal_caption": (
                            "Egocentric shot from a head-mounted camera. " + actions[0]["description"]
                        ),
                    }
                    inner_raw = json.dumps(rewritten)
                except (json.JSONDecodeError, KeyError, TypeError, IndexError):
                    continue
            windows.append(
                {
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "caption_json": inner_raw,
                    "caption_weights": {"caption_json": 1.0},
                }
            )
        return windows

    @staticmethod
    def _parse_t2w_windows(t2w_windows_json: str, nb_frames: int) -> list[dict[str, Any]]:
        """Parse ``t2w_windows`` into multi-caption temporal windows.

        Each source window may carry several caption variants (``qwen3_*``,
        ``cosmos_captioner_t2v_v1``, ...). Variants are kept on the same window
        with equal ``caption_weights`` so callers first pick a window uniformly,
        then ``sample_caption`` draws uniformly among present variants.
        ``cosmos_captioner_t2v_v1`` is remapped to ``caption_json`` for the
        structured-caption path in ``process_one_sample``.
        """
        out: list[dict[str, Any]] = []
        try:
            wins = json.loads(t2w_windows_json)
        except (json.JSONDecodeError, TypeError):
            return out
        if not isinstance(wins, list):
            return out
        skip_keys = {"start_frame", "end_frame", "temporal_interval", "caption_weights"}
        for win in wins:
            if not isinstance(win, dict):
                continue
            try:
                start_frame = int(win.get("start_frame", 0))
                end_frame = int(win.get("end_frame", nb_frames - 1))
            except (TypeError, ValueError):
                continue
            # Match json_sdg2p2 max_start_frame=1000: skip late windows.
            if start_frame > 1000:
                continue
            captions: dict[str, str] = {}
            for key, val in win.items():
                if key in skip_keys or not isinstance(val, str) or not val:
                    continue
                # Structured cosmos JSON — special-cased downstream as caption_json.
                out_key = "caption_json" if key == "cosmos_captioner_t2v_v1" else key
                captions[out_key] = val
            if not captions:
                continue
            out.append(
                {
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    **captions,
                    "caption_weights": {k: 1.0 for k in captions},
                }
            )
        return out

    def _windows_for_key(self, key: str, row: dict[str, Any], nb_frames: int, end_frame: int) -> list[dict[str, Any]]:
        """Build the candidate temporal windows contributed by a single caption column.

        - Dense (plain-text): one whole-video window.
        - Structured (chunked JSON): one window per chunk.
        - ``t2w_windows``: one window per temporal span (multiple captions each).
        """
        val = row.get(key)
        if not val:
            return []
        if key in self.STRUCTURED_BY_NAME:
            return self._chunks_to_windows(val, rewrite_ego=self.STRUCTURED_BY_NAME[key])
        if key == self.T2W_WINDOWS_KEY:
            return self._parse_t2w_windows(val, nb_frames)
        # Plain-text caption column (dense, no temporal sub-windows).
        return [
            {
                "start_frame": 0,
                "end_frame": end_frame,
                key: val,
                "caption_weights": {key: 1.0},
            }
        ]

    def _sample_caption_window(self, row: dict[str, Any]) -> tuple[dict[str, Any], int] | None:
        """Weighted caption-column pick, then uniform temporal-window pick.

        Sampling stages:
        1. Among ``caption_keys`` that yield at least one window on this row,
           pick a column with probability proportional to its configured weight.
           If ``_PREFERRED_CAPTIONER_KEY`` is present on the row, drop
           ``_FALLBACK_CAPTIONER_KEY`` from the pool so the long-clip captioner
           always wins over the shorter fallback when both are configured.
        2. Among that column's temporal windows (chunks / t2w spans / single
           dense window), pick one uniformly at random.
        3. Caption text within the window is chosen later via ``sample_caption``
           (uniform over present variants for ``t2w_windows``; single key otherwise).
        """
        nb_frames = int(row.get("nb_frames") or 0)
        end_frame = max(0, nb_frames - 1)
        # Long-clip seed21pro captioner supersedes the shorter cosmos-captioner
        # fallback when both are configured and the preferred column is present.
        skip_fallback = (
            _PREFERRED_CAPTIONER_KEY in self.caption_keys
            and _FALLBACK_CAPTIONER_KEY in self.caption_keys
            and bool(row.get(_PREFERRED_CAPTIONER_KEY))
        )
        candidates: list[tuple[float, list[dict[str, Any]]]] = []
        for key, weight in self.caption_keys.items():
            if skip_fallback and key == _FALLBACK_CAPTIONER_KEY:
                continue
            key_windows = self._windows_for_key(key, row, nb_frames, end_frame)
            if key_windows:
                candidates.append((weight, key_windows))
        if not candidates:
            return None
        weights = [w for w, _ in candidates]
        col_idx = random.choices(range(len(candidates)), weights=weights, k=1)[0]
        key_windows = candidates[col_idx][1]
        win_idx = random.randrange(len(key_windows))
        return key_windows[win_idx], win_idx

    def _full_span_sampling_plan(
        self,
        window_start: int,
        window_end: int,
        original_fps: float,
    ) -> tuple[list[int], float, float] | None:
        """Uniformly cover a complete caption window with a legal frame count.

        Cosmos video lengths must be ``temporal_compression_factor * N + 1``.
        The output therefore uses the largest legal count up to
        ``num_video_frames`` and includes both window endpoints. For very short
        high-FPS videos, the count is reduced further so their effective FPS is
        at most the loader's 36 FPS ceiling instead of dropping the sample.

        Returns:
            Frame indices, effective FPS, and average source-frame interval, or
            ``None`` for invalid source metadata.
        """
        if window_end < window_start or original_fps <= 0:
            return None

        source_steps = window_end - window_start
        if source_steps == 0:
            return [window_start], original_fps, 1.0

        max_output_steps = min(source_steps, self.num_video_frames - 1)
        max_output_steps -= max_output_steps % self.temporal_compression_factor

        # Downsample very short, high-FPS spans rather than rejecting them. The
        # multiple-of-TCF constraint keeps the VAE temporal shape legal.
        duration_seconds = source_steps / original_fps
        max_steps_at_fps_ceiling = math.floor(duration_seconds * _MAX_EFFECTIVE_FPS)
        max_steps_at_fps_ceiling -= max_steps_at_fps_ceiling % self.temporal_compression_factor
        output_steps = min(max_output_steps, max_steps_at_fps_ceiling)
        if output_steps <= 0:
            return [window_start], original_fps, 1.0

        relative_indices = np.rint(np.linspace(0, source_steps, output_steps + 1)).astype(np.int64)
        frame_indices = [window_start + int(index) for index in relative_indices]
        if len(set(frame_indices)) != len(frame_indices):
            raise AssertionError("Full-span sampling produced duplicate frame indices.")

        average_interval = source_steps / output_steps
        effective_fps = original_fps / average_interval
        return frame_indices, effective_fps, average_interval

    def process_one_sample(
        self,
        uuid: str,
        row: dict,
        media_path: str,
    ) -> dict | None:
        """Decode a video, sample a window + caption, and prepare a training sample."""
        # Pick a caption column (by caption_keys weight) then a temporal window
        # (uniform). Skip rows that yield no usable windows.
        selected = self._sample_caption_window(row)
        if selected is None:
            return None
        window, win_idx = selected
        source_dataset = row.get("source_dataset") or "unknown"

        # Decode all frames to (T, H, W, 3)
        video_info = get_video_metadata(media_path)
        original_fps = video_info["fps"]
        total_frames = video_info["total_frames"]

        window_start = window["start_frame"]
        window_end = min(window["end_frame"], total_frames - 1)

        frames_in_window = window_end - window_start + 1
        frame_indices: list[int] | None = None
        if self.temporal_sampling_mode == "full_span":
            sampling_plan = self._full_span_sampling_plan(window_start, window_end, original_fps)
            if sampling_plan is None:
                log.warning(
                    f"Skipping video {uuid} (source_dataset={source_dataset}) because its full-span window or "
                    f"FPS is invalid (window={window_start}-{window_end}, fps={original_fps}).",
                    rank0_only=False,
                )
                return None
            frame_indices, fps, temporal_interval = sampling_plan
            num_output_frames = len(frame_indices)
            start_frame = frame_indices[0]
            end_frame = frame_indices[-1]
        else:
            min_temporal_interval = max(1, (frames_in_window - 1) // (self.num_video_frames - 1))
            max_temporal_interval = max(1, (frames_in_window - 1) // (self.min_num_video_frames - 1))
            reason = None
            # Collect every (interval, fps, num_output_frames) that passes FPS + crop checks.
            valid_options: list[tuple[int, float, int]] = []
            for temporal_interval in range(min_temporal_interval, max_temporal_interval + 1):
                fps = original_fps / temporal_interval
                if source_dataset not in ["bridgev2p1_202505", "bridgev2p1"]:
                    # 9.5 to include 30fps / 3
                    if fps < 9.5 or fps > 36.0:
                        reason = "fps is outside the acceptable range [9.5, 36.0]"
                        continue

                num_output_frames = self.num_video_frames
                max_output_frames = (frames_in_window - 1) // temporal_interval + 1
                if max_output_frames < self.num_video_frames:
                    # Truncate temporally to temporal_compression_factor * N + 1
                    num_output_frames = (
                        max_output_frames - 1
                    ) // self.temporal_compression_factor * self.temporal_compression_factor + 1
                num_frames_before_downsample = (num_output_frames - 1) * temporal_interval + 1

                # Discard videos with excessive temporal cropping
                if (
                    frames_in_window - num_frames_before_downsample
                ) / temporal_interval > self.max_temporal_crop_frames:
                    reason = f"excessive temporal cropping ({frames_in_window} -> {num_frames_before_downsample})"
                    continue
                valid_options.append((temporal_interval, fps, num_output_frames))

            if not valid_options:
                log.warning(
                    f"Skipping video {uuid} (source_dataset={source_dataset}) "
                    f"because no valid temporal interval was found (frames_in_window={frames_in_window}, fps={original_fps}, "
                    f"min_temporal_interval={min_temporal_interval}, max_temporal_interval={max_temporal_interval}, reason={reason})",
                    rank0_only=False,
                )
                return None

            # Prefer shorter temporal intervals (higher effective FPS), matching the
            # exp(-2 * stride) bias used in video_parsing dynamic-FPS sampling.
            weights = [math.exp(-2.0 * ti) for ti, _, _ in valid_options]
            temporal_interval, fps, num_output_frames = random.choices(valid_options, weights=weights, k=1)[0]
            num_frames_before_downsample = (num_output_frames - 1) * temporal_interval + 1
            # Randomize the start frame within the window
            frames_to_drop = frames_in_window - num_frames_before_downsample
            start_offset = random.randint(
                max(0, frames_to_drop // 2 - 4),
                min(frames_to_drop, frames_to_drop // 2 + 4),
            )
            start_frame = window_start + start_offset
            end_frame = start_frame + num_frames_before_downsample - 1

        # Compute spatial crop
        input_w, input_h = video_info["width"], video_info["height"]
        input_aspect_ratio = get_aspect_ratio(input_w, input_h)
        selected_aspect_ratio = "16,9" if input_h <= input_w else "9,16"
        target_w, target_h = self.output_sizes[selected_aspect_ratio]
        if input_aspect_ratio == selected_aspect_ratio:
            use_letterbox = random.random() < 0.05
        else:
            use_letterbox = True
        if use_letterbox:
            # Letterbox: fit inside target, add black padding
            resize_ratio = min(target_w / input_w, target_h / input_h)
            resize_h, resize_w = (round(input_h * resize_ratio), round(input_w * resize_ratio))
            crop_y, crop_x = 0, 0
        else:
            resize_ratio = max(target_w / input_w, target_h / input_h)
            resize_h, resize_w = (round(input_h * resize_ratio), round(input_w * resize_ratio))
            crop_y, crop_x = (round((resize_h - target_h) / 2), round((resize_w - target_w) / 2))

        video_chunk = []
        selected_frame_indices = set(frame_indices) if frame_indices is not None else None
        for idx, frame in enumerate(ffmpeg_decode_video(media_path, scale_hw=(resize_h, resize_w), num_threads=2)):
            if idx < start_frame:
                continue
            elif idx <= end_frame:
                if selected_frame_indices is not None:
                    if idx in selected_frame_indices:
                        video_chunk.append(frame)
                elif (idx - start_frame) % temporal_interval == 0:
                    video_chunk.append(frame)
            else:
                break
        if frame_indices is not None and len(video_chunk) != num_output_frames:
            log.warning(
                f"Skipping video {uuid}: decoded {len(video_chunk)} of {num_output_frames} requested frames.",
                rank0_only=False,
            )
            return None
        # (T, H, W, 3)
        video_chunk = np.stack(video_chunk, axis=0)

        if use_letterbox:
            # Pad resized frames to target size with black bars
            pad_top = (target_h - resize_h) // 2
            pad_bottom = target_h - resize_h - pad_top
            pad_left = (target_w - resize_w) // 2
            pad_right = target_w - resize_w - pad_left
            video_chunk = np.pad(
                video_chunk, ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode="constant"
            )
        else:
            # Spatial center crop
            video_chunk = video_chunk[:, crop_y : crop_y + target_h, crop_x : crop_x + target_w, :]

        # Additional letterbox up to 5% of width and/or height
        if random.random() < 0.05:
            # top bottom
            margin = random.randint(1, target_h // 40)
            video_chunk[:, :margin, :, :] = 0
            video_chunk[:, -margin:, :, :] = 0  # assume margin > 0
        if random.random() < 0.05:
            # left right
            margin = random.randint(1, target_w // 40)
            video_chunk[:, :, :margin, :] = 0
            video_chunk[:, :, -margin:, :] = 0  # assume margin > 0

        # THWC -> CTHW
        video_chunk = np.transpose(video_chunk, (3, 0, 1, 2))
        video = torch.from_numpy(np.ascontiguousarray(video_chunk)).to(torch.uint8)
        padding_mask = torch.zeros((1, target_h, target_w), dtype=torch.float32)
        # image_size: [target_h, target_w, orig_h, orig_w] in pixel space, for the model to crop the video
        image_size = torch.tensor([target_h, target_w, target_h, target_w], dtype=torch.float32)

        num_decoded_frames = video.shape[1]

        # Sample caption from the window via the data-source's sampler.
        caption, caption_key = sample_caption(window)
        allow_fps_perturbation = False

        if caption_key == "caption_json":
            # Json to dict, with random field dropout
            caption_dict = json.loads(caption)
            if random.random() < 0.8:
                caption = random_dropout_caption_fields(caption_dict, drop_prob=0.05)
            else:
                caption = find_first_string_value(caption_dict, "temporal_caption")
                if caption is None:
                    log.warning(f"Failed to extract temporal_caption {uuid} {caption_dict}", rank0_only=False)
                    return None
                # Unicode normalization
                if random.random() < 0.5:
                    caption = normalize_unicode_to_ascii(caption)
                caption = {"temporal_caption": caption}
                # 50% chance to prepend the "transitions" field if present in the original json
                transitions = caption_dict.get("transitions")
                if transitions is not None:
                    if random.random() < 0.5 or len(transitions) > 1:
                        caption = {"transitions": transitions, **caption}
        else:  # Dense caption
            allow_fps_perturbation = True
            if caption_key == "seed21pro_fps2_thinking_low_set1":
                # 50% chance to strip ``[0.0s-1.7s]: `` timecodes.
                if random.random() < 0.5:
                    caption = _TIMECODE_PREFIX_RE.sub("", caption)
                allow_fps_perturbation = _TIMECODE_PREFIX_RE.search(caption) is None
            # Unicode normalization
            if random.random() < 0.5:
                caption = normalize_unicode_to_ascii(caption)
            caption = {"temporal_caption": caption}
        source_quality_strings = []
        if resize_ratio > 1.0:
            source_quality_strings.extend(
                [
                    "low resolution",
                    "upscaled",
                    "soft details",
                    "blurry details",
                ]
            )
        random.shuffle(source_quality_strings)
        if source_quality_strings:
            caption = {**caption, "source_quality": list(source_quality_strings)}

        drop_caption = self.cfg_dropout_rate > 0 and random.random() < self.cfg_dropout_rate
        cond_fps = fps if self.conditioning_fps < 0 else self.conditioning_fps
        if self.conditioning_fps_noise_std > 0 and (allow_fps_perturbation or drop_caption):
            noise_factor = np.exp(np.random.randn() * self.conditioning_fps_noise_std)
            cond_fps = cond_fps * noise_factor

        duration = int(num_decoded_frames / cond_fps)
        caption = self._jsonify_caption(
            caption,
            duration=f"{duration}s",
            fps=float(round(cond_fps)),  # It will look like {"fps": 24.0}
            resolution={"H": target_h, "W": target_w},
            aspect_ratio=selected_aspect_ratio,
        )
        if drop_caption:
            caption = _NULL_TEXT
        text_ids, caption = self._tokenize_caption(caption)

        num_cond = 0
        if self.conditioning_config is not None:
            num_frames_pixel = video.shape[1]
            t_latent = 1 + (num_frames_pixel - 1) // self.temporal_compression_factor
            frames_options = list(self.conditioning_config.keys())
            weights = list(self.conditioning_config.values())
            num_cond = random.choices(frames_options, weights=weights, k=1)[0]
            num_cond = min(num_cond, t_latent - 1)

        return dict(
            __key__=f"{uuid}_w{win_idx}",
            __url__=media_path,
            dataset_name=self.datasource_name,
            fps=original_fps,
            n_orig_video_frames=total_frames,
            chunk_index=win_idx,
            frame_start=start_frame,
            frame_end=end_frame,
            num_frames=video.shape[1],
            video=video,
            num_multiplier=temporal_interval,
            conditioning_fps=cond_fps,
            padding_mask=padding_mask,
            image_size=image_size,
            ai_caption=caption,
            sampled_caption_style=caption_key,
            text_token_ids=torch.tensor(text_ids),
            sequence_plan=SequencePlan(
                has_text=True,
                has_vision=True,
                condition_frame_indexes_vision=list(range(num_cond)),
            ),
        )


def get_lance_sft_video_dataset(
    lance_uri: str,
    credential_path: str = DEFAULT_CREDENTIAL_PATH,
    resolution: str = "480",
    num_video_frames: int = 253,
    tokenizer_config: Optional[Any] = None,
    cfg_dropout_rate: float = 0.1,
    conditioning_fps: float = -1,
    conditioning_fps_noise_std: float = 0.0,
    conditioning_config: dict[int, float] | None = None,
    temporal_compression_factor: int = 4,
    caption_keys: dict[str, float] | None = None,
    required_caption_key: str | None = None,
    global_shuffle_seed: int = 1234,
    num_download_threads: int = 4,
    max_samples_per_shard: int | None = None,
    datasource_name: str | None = None,
    sample_weight_column: str = "sample_weight",
    temporal_sampling_mode: str = "legacy",
    **kwargs,
) -> LanceSFTVideoDataset:
    """Create an SFT *video* dataset backed by a Lance table.

    Args:
        lance_uri: URI of the Lance table (see ``step_3_build_sft_lance.py``).
        credential_path: Path to S3-compatible (GCS) credentials used both to
            open the Lance table and to download the clips referenced by
            ``clip_url``.
        resolution: Output resolution bucket (e.g. "480", "720").
        num_video_frames: Target number of frames to extract per clip.
        tokenizer_config: Config for the tokenizer/processor.
        cfg_dropout_rate: Probability of dropping the caption for CFG.
        conditioning_fps: FPS used for duration/FPS conditioning. A negative
            value uses the clip's effective FPS.
        conditioning_fps_noise_std: Std of log-normal multiplicative noise on
            ``conditioning_fps``.
        conditioning_config: Weighted distribution over latent-frame counts for
            image-to-video conditioning (e.g. ``{1: 1.0}``).
        temporal_compression_factor: VAE temporal compression factor.
        caption_keys: Mapping of caption column name -> relative sampling weight,
            selecting which captions are used and how often each is drawn. Valid
            keys are the plain-text (dense) columns, the structured JSON columns
            (``caption_cosmos_captioner_t2v``, ``caption_ego_structured``), and
            ``t2w_windows``. A column is chosen by weight among those populated
            on the row; if that column has multiple temporal windows, one is
            chosen uniformly; for ``t2w_windows``, a caption variant is then
            sampled uniformly within the window. ``None``/empty uses every
            column at equal weight.
        required_caption_key: Optional caption column that must be populated for
            a video to be used. It is loaded and checked independently of
            ``caption_keys`` and does not affect caption sampling probabilities.
        global_shuffle_seed: Seed for the deterministic global shuffle applied
            before sharding rows across ranks/workers.
        num_download_threads: Number of background clip-download threads per
            data-loader worker.
        max_samples_per_shard: Optional cap on the number of rows kept per shard
            (useful for debugging / low-memory runs).
        datasource_name: Optional override for the emitted ``dataset_name``.
        sample_weight_column: Lance column used for per-row index replication
            (default ``sample_weight``; e.g. ``sample_weight_v2``).
        temporal_sampling_mode: ``"legacy"`` selects a near-contiguous integer
            stride; ``"full_span"`` uniformly samples both endpoints of the
            complete caption window.

    Returns:
        A ``LanceSFTVideoDataset`` instance.
    """
    if kwargs:
        log.info(f"Unknown kwargs for get_lance_sft_video_dataset: {kwargs}")
    assert resolution in VIDEO_RES_SIZE_INFO.keys(), "The provided resolution cannot be found in VIDEO_RES_SIZE_INFO."

    return LanceSFTVideoDataset(
        lance_uri=lance_uri,
        credential_path=credential_path,
        num_video_frames=num_video_frames,
        resolution=resolution,
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        conditioning_fps=conditioning_fps,
        conditioning_fps_noise_std=conditioning_fps_noise_std,
        conditioning_config=conditioning_config,
        temporal_compression_factor=temporal_compression_factor,
        caption_keys=caption_keys,
        required_caption_key=required_caption_key,
        global_shuffle_seed=global_shuffle_seed,
        num_download_threads=num_download_threads,
        max_samples_per_shard=max_samples_per_shard,
        datasource_name=datasource_name,
        sample_weight_column=sample_weight_column,
        temporal_sampling_mode=temporal_sampling_mode,
    )


if __name__ == "__main__":
    import os  # noqa: I001
    from pathlib import Path

    import torch.distributed as dist

    from cosmos_framework.configs.core.lazy_call import LazyCall as L
    from cosmos_framework.configs.base.defaults.reasoner import create_qwen2_tokenizer_with_download
    from cosmos_framework.datasets.generator.joint_dataloader import custom_collate_fn
    from cosmos_framework.datasets.generator.local_datasets.helper import save_video_frames_to_mp4

    debug_video_dir = Path("results/debug_lance")
    debug_video_dir.mkdir(parents=True, exist_ok=True)

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)

    if rank == 0:
        print(f"World size: {world_size}")

    tokenizer_config: Any = L(create_qwen2_tokenizer_with_download)(
        pretrained_model_name="Qwen/Qwen3-VL-8B-Instruct",
        config_variant="gcp",
    )

    dataset = get_lance_sft_video_dataset(
        resolution="480",
        num_video_frames=253,
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=0.1,
        conditioning_config={1: 1.0},
        conditioning_fps_noise_std=0.1,
        # Keep the in-memory shard tiny for local debugging.
        # max_samples_per_shard=200,
        required_caption_key="seed21pro_fps2_thinking_low_set1",
        # caption_keys=dict(seed21pro_fps2_thinking_low_set1=1.0),
        caption_keys=dict(
            caption_cosmos_captioner_t2v=0.0,
            caption_ego_structured=0.0,
            vid_captioning_cosmos_captioner_t2v_v1_seed21pro_set1_full_video_600_caption_cosmos_captioner_t2v=1.0,
        ),
    )
    print(f"\n[Rank {rank}] Dataset created successfully!")

    num_workers = 2
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        collate_fn=custom_collate_fn,
        in_order=False,
    )

    max_batches = 20
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= max_batches:
            break
        sample = {}
        for key, value in batch.items():
            if isinstance(value, list):
                sample[key] = value[0]
            elif isinstance(value, torch.Tensor):
                sample[key] = value[0]
            else:
                sample[key] = value

        print("-" * 100)
        print(f"[Rank {rank}] Batch {batch_idx + 1}")
        print(f"  UUID:          {sample.get('__key__', 'N/A')}")
        print(f"  Dataset:       {sample.get('dataset_name', 'N/A')}")
        print(f"  S3 Location:   {sample.get('__url__', 'N/A')}")
        print(f"  Caption style: {sample.get('sampled_caption_style', 'N/A')}")
        print(f"  FPS:           {sample.get('fps', 'N/A')} (conditioning: {sample.get('conditioning_fps', 'N/A')})")

        video_tensor = sample.get("video")
        if isinstance(video_tensor, torch.Tensor):
            _, T, H, W = video_tensor.shape
            print(f"  Video Shape:   {tuple(video_tensor.shape)} (C x T x H x W)")
            clip_id = str(sample.get("__key__", f"batch_{batch_idx}")).replace("/", "_")[:120]
            out_path = debug_video_dir / f"rank{rank}_{clip_id}.mp4"
            fps_val = float(sample.get("conditioning_fps", sample.get("fps", 24)))
            save_video_frames_to_mp4(video_tensor, str(out_path), fps=16, overlay_frame_id=True, fps_to_show=fps_val)
            print(f"  Saved video:   {out_path}")

        caption = sample.get("ai_caption", "")
        if caption:
            print(f"  Caption Len:   {len(caption)} chars")
            print(f"  Caption:       {caption[:500]}")

    dist.barrier()
    if rank == 0:
        print("\nAll ranks completed.")
    dist.destroy_process_group()

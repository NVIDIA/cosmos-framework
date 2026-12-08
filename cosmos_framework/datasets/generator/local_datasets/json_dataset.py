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

# SFT dataset loader — reads video metadata + captions from a JSONL file on S3.

import json
import os
import pickle
import queue
import random
import shutil
import tempfile
import threading
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image as _PIL_Image

from cosmos_framework.configs.core import instantiate as lazy_instantiate
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.datasets.generator.local_datasets.helper import (
    allocate_ranks_by_modality,
    download_from_s3,
    extract_tar_bytes_to_directory,
    ffmpeg_decode_video,
    get_aspect_ratio,
    get_aspect_ratio_for_image_stochastic,
    get_video_metadata,
    normalize_unicode_to_ascii,
    save_video_frames_to_mp4,
    transcode_video_with_crf,
)
from cosmos_framework.datasets.generator.local_datasets.sft_recipes.common import (
    SftEntry,
    TarEntry,
    s3_client_from_credential_path,
)

from cosmos_framework.datasets.generator.utils import IMAGE_RES_SIZE_INFO, VIDEO_RES_SIZE_INFO
from cosmos_framework.runtime.logging import log

_MAX_NUM_TOKENS = 4096  # Match json settings
_PREFETCH_TAR_DEPTH = 2
_PREFETCH_SFT_DEPTH = 8
_PREFETCH_END = "__PREFETCH_END__"
_NULL_TEXT = ""


@dataclass
class ExtractedMedia:
    """One media file extracted to a local tmpdir, ready for processing."""

    uuid: str
    media_path: str
    metas_path: str | None = None  # .json → metadata, .pkl/.pickle → caption
    metadata: dict[str, Any] | None = None  # set for SftEntry; already in memory


_IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})


def _random_dropout_caption_fields(node: Any, drop_prob: float) -> Any:
    """Recursively drop dict keys (and list elements) in a parsed caption JSON tree.

    Walks ``node`` in place:
      * For dicts, each key is dropped with probability ``drop_prob``; surviving
        values are recursed into.
      * For lists, each element is dropped with probability ``drop_prob``;
        surviving elements are recursed into.
      * Leaves (str/int/float/bool/None) are returned unchanged.

    Returns the (possibly-mutated) node so callers can rebind for the
    list-rebuild case.
    """
    if isinstance(node, dict):
        for key in list(node.keys()):
            if random.random() < drop_prob:
                node.pop(key)
            else:
                node[key] = _random_dropout_caption_fields(node[key], drop_prob)
        return node
    if isinstance(node, list):
        kept = []
        for item in node:
            if random.random() < drop_prob:
                continue
            kept.append(_random_dropout_caption_fields(item, drop_prob))
        return kept
    return node


def _contains_lone_surrogate(text: str) -> bool:
    """Return True if ``text`` contains any unpaired UTF-16 surrogate code point.

    Such strings (e.g. ``'\\udac0'``) can survive ``json.loads`` but raise
    ``UnicodeEncodeError: surrogates not allowed`` when later encoded to
    UTF-8 (e.g. inside the tokenizer's byte-level BPE). The cheapest check
    is to attempt a ``utf-8`` encode and catch the error.
    """
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def _find_first_string_value(node: Any, target_key: str) -> str | None:
    """Return the first string value for ``target_key`` anywhere in a JSON-like tree."""
    if isinstance(node, dict):
        value = node.get(target_key)
        if isinstance(value, str):
            return value
        for child in node.values():
            value = _find_first_string_value(child, target_key)
            if value is not None:
                return value
    if isinstance(node, list):
        for child in node:
            value = _find_first_string_value(child, target_key)
            if value is not None:
                return value
    return None


def sample_caption(
    source: dict[str, Any],
) -> tuple[str, str]:
    """
    Selects a single caption from a record using provided ``caption_weights``.

    The dictionary provided can either be a per-clip ``window`` or the top-level ``metadata``.
    This dictionary must contain:
      * Candidate caption fields (as string values)
      * ``caption_weights``: a mapping from caption field name to an unnormalized weight

    Only keys present in both the dictionary and ``caption_weights`` are considered.
    """
    weights = source.get("caption_weights")
    if not weights:
        raise ValueError(f"No caption_weights found in record (keys: {sorted(source.keys())})")
    # Only consider keys that are both present in the dict and in caption_weights
    keys = [k for k in weights if k in source]
    if not keys:
        raise ValueError(
            f"None of the caption_weights keys {sorted(weights.keys())} are present in the record "
            f"(record keys: {sorted(source.keys())})"
        )
    ws = [weights[k] for k in keys]
    # Randomly select a key according to the provided weights
    chosen = random.choices(keys, weights=ws, k=1)[0]
    return source[chosen], chosen


def _download_and_extract_tar_worker(
    tar_list_iterator: Iterator[TarEntry | SftEntry],
    result_queue: Any,
    stop_event: threading.Event,
) -> None:
    """Download + extract tar bundles (or individual SFT videos) in a background thread."""
    credential_path_to_client: dict[str, Any] = {}
    while not stop_event.is_set():
        tar_info: TarEntry | SftEntry | None = None
        tmpdir = None
        try:
            tar_info = next(tar_list_iterator)
            credential_path = tar_info.credential_path
            if credential_path not in credential_path_to_client:
                credential_path_to_client[credential_path] = s3_client_from_credential_path(credential_path)
            s3_client = credential_path_to_client[credential_path]
            tmpdir = tempfile.mkdtemp(dir="/dev/shm")

            if isinstance(tar_info, SftEntry):
                video_bytes = download_from_s3(s3_client, tar_info.s3_path)
                assert video_bytes is not None
                media_path = os.path.join(tmpdir, f"{tar_info.uuid}.mp4")
                with open(media_path, "wb") as f:
                    f.write(video_bytes)
                extracted_videos = [
                    ExtractedMedia(uuid=tar_info.uuid, media_path=media_path, metadata=tar_info.metadata)
                ]
            else:
                # For images, captions tar plays the role of metas tar.
                is_image_tar = tar_info.captions_s3_path is not None
                metas_path = tar_info.captions_s3_path if is_image_tar else tar_info.metas_s3_path
                assert metas_path is not None
                metas_bytes = download_from_s3(s3_client, metas_path)
                assert metas_bytes is not None
                extract_tar_bytes_to_directory(metas_bytes, tmpdir)

                content_tar_bytes = download_from_s3(s3_client, tar_info.content_s3_path)
                assert content_tar_bytes is not None
                extract_tar_bytes_to_directory(content_tar_bytes, tmpdir)

                _META_EXTS = {".json", ".pkl", ".pickle"}
                metas_stems: dict[str, str] = {}
                media_stems: dict[str, str] = {}
                for dirpath, _dirnames, filenames in os.walk(tmpdir):
                    rel_dir = os.path.relpath(dirpath, tmpdir)
                    for fname in filenames:
                        stem, ext = os.path.splitext(fname)
                        # Key includes subdir so that metas/media keys always match
                        # (e.g. "gpt4o_mini_spatial_relationships/702182").
                        key = stem if rel_dir == "." else f"{rel_dir}/{stem}"
                        fpath = os.path.join(dirpath, fname)
                        if ext.lower() in _META_EXTS:
                            metas_stems[key] = fpath
                        elif ext.lower() == ".mp4" or ext.lower() in _IMAGE_EXTS:
                            media_stems[key] = fpath
                        else:
                            raise ValueError(f"Unknown file type: {fpath}")

                paired = set(media_stems) & set(metas_stems)
                if len(paired) != len(media_stems) or len(paired) != len(metas_stems):
                    log.warning(
                        f"Some UUIDs are missing: {len(media_stems) - len(paired)} media, "
                        f"{len(metas_stems) - len(paired)} metas files\n{tar_info}",
                        rank0_only=False,
                    )
                extracted_videos = [
                    ExtractedMedia(
                        uuid=stem,
                        media_path=media_stems[stem],
                        metas_path=metas_stems[stem],
                    )
                    for stem in paired
                ]

            result_queue.put(
                {"tar_info": tar_info, "tmpdir": tmpdir, "extracted_videos": extracted_videos, "error": None}
            )
        except Exception as e:
            if tmpdir is not None:
                shutil.rmtree(tmpdir, ignore_errors=True)
            if isinstance(e, StopIteration):
                break
            result_queue.put({"tar_info": tar_info, "tmpdir": None, "error": repr(e)})
    result_queue.put({"end": _PREFETCH_END})


class SFTDataset(torch.utils.data.IterableDataset):
    """Dataset for loading SFT video clips with captions from JSONL metadata on S3."""

    def __init__(
        self,
        tar_list_by_datasource_name: dict[str, list[TarEntry | SftEntry]],
        ratio_by_datasource_name: dict[str, float],
        modality_by_datasource_name: dict[str, str],
        num_video_frames: int,
        resolution: str,
        tokenizer_config: Optional[Any] = None,
        cfg_dropout_rate: float = 0.0,
        conditioning_fps: float = 24,
        conditioning_fps_noise_std: float = 0.0,
        conditioning_config: dict[int, float] | None = None,
        temporal_compression_factor: int = 4,
    ):
        self.tar_list_by_datasource_name = tar_list_by_datasource_name
        self.ratio_by_datasource_name = ratio_by_datasource_name
        self.modality_by_datasource_name = modality_by_datasource_name
        self.num_video_frames = num_video_frames
        self.min_num_video_frames = 61
        self.max_temporal_crop_frames = 60
        self.resolution = resolution
        self.tokenizer_config = tokenizer_config
        self.cfg_dropout_rate = cfg_dropout_rate
        self.conditioning_fps = conditioning_fps
        self.conditioning_fps_noise_std = conditioning_fps_noise_std

        self.temporal_compression_factor = temporal_compression_factor
        self.conditioning_config: dict[int, float] | None = None
        if conditioning_config is not None:
            total_prob = sum(conditioning_config.values())
            assert total_prob > 0, "conditioning_config probabilities must sum to a positive number"
            self.conditioning_config = {k: v / total_prob for k, v in conditioning_config.items()}
            log.info(f"Conditioning config: {self.conditioning_config}")

        self._processor: Any = lazy_instantiate(self.tokenizer_config)
        self.video_cache = None

        # They will be set by the RankPartitionedDataLoader
        self.shard_world_size = None
        self.shard_rank = None
        self.shard_id = 0
        self.is_initialized = False
        self.output_sizes = VIDEO_RES_SIZE_INFO[resolution]

        # Set in ``__iter__`` after partitioning data ranks across datasources.
        self.datasource_name: str = ""
        self.tar_list: list[TarEntry | SftEntry] = []
        self.is_sft: bool = False

    def __len__(self) -> int:
        return 10000000  # dummy length

    def _jsonify_caption(self, caption: dict, **extra_fields: Any) -> str:
        """Wrap the caption in a ``{"description": ..., **extra_fields}`` JSON
        payload, mirroring the format produced by
        ``TextTransformForVideoJsonCaption`` + ``ResolutionTextInfo`` +
        ``DurationFPSTextTimeStamps``.
        """
        payload: dict[str, Any] = {**caption, **extra_fields}
        return json.dumps(payload, ensure_ascii=False)

    def _tokenize_caption(self, caption: str) -> tuple[list[int], str]:
        text_ids = self._processor.tokenize_text(
            caption,
            is_video=False,
            use_system_prompt=False,
        )
        if len(text_ids) > _MAX_NUM_TOKENS:
            log.warning(f"Text ids are too long, truncating: {len(text_ids)} > {_MAX_NUM_TOKENS}")
        text_ids = text_ids[:_MAX_NUM_TOKENS]
        return text_ids, caption

    def _process_image_sample(
        self,
        uuid: str,
        image_path: str,
        metadata: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Process a single image shard entry, mirroring get_image_datacollection + augmentor."""
        caption_type: str = metadata["caption_type"]
        try:
            pil_image = _PIL_Image.open(image_path).convert("RGB")
        except Exception as e:
            log.warning(f"Failed to decode image {uuid}: {e}", rank0_only=False)
            return None

        input_w, input_h = pil_image.size
        aspect_ratio = get_aspect_ratio_for_image_stochastic(input_w, input_h)
        image_output_sizes = IMAGE_RES_SIZE_INFO[self.resolution]
        if aspect_ratio not in image_output_sizes:
            return None

        target_w, target_h = image_output_sizes[aspect_ratio]
        resize_ratio = max(target_w / input_w, target_h / input_h)
        pil_image = pil_image.resize(
            (round(input_w * resize_ratio), round(input_h * resize_ratio)),
            _PIL_Image.Resampling.BICUBIC,
        )
        crop_x = round((pil_image.width - target_w) / 2)
        crop_y = round((pil_image.height - target_h) / 2)
        pil_image = pil_image.crop((crop_x, crop_y, crop_x + target_w, crop_y + target_h))

        img_np = np.transpose(np.array(pil_image), (2, 0, 1))
        image_tensor = torch.from_numpy(np.ascontiguousarray(img_np)).to(torch.uint8)

        caption, sampled_style = sample_caption(metadata)
        if sampled_style == "caption_json":
            # Image-tar captions are JSON-encoded dicts (matching the video path).
            # Parse, pick a representative field, normalize, then re-wrap as a dict so
            # ``_jsonify_caption`` can merge it with the resolution/aspect_ratio fields.
            caption_dict = json.loads(caption)
            if isinstance(caption_dict, list):
                # Sometimes the caption is a list with a single dict elements
                caption_dict = caption_dict[0]
            if not isinstance(caption_dict, dict):
                log.warning(f"caption_dict is not a dict! {caption_dict}")
                return None
            # text = caption_dict.get("comprehensive_t2i_caption")  # We have many bad jsons
            text = _find_first_string_value(caption_dict, "comprehensive_t2i_caption")
            if text is None:
                log.warning(f"Failed to extract comprehensive_t2i_caption {uuid} {caption_dict}", rank0_only=False)
                return None
        else:  # Dense caption
            text = caption
        if random.random() < 0.5:
            text = normalize_unicode_to_ascii(text)
        if _contains_lone_surrogate(text):
            log.warning(
                f"Skipping {uuid}: caption contains lone surrogate(s) (unencodable to utf-8): {text!r}",
                rank0_only=False,
            )
            return None
        caption = self._jsonify_caption(
            {"comprehensive_t2i_caption": text},
            resolution={"H": target_h, "W": target_w},
            aspect_ratio=aspect_ratio,
        )

        if self.cfg_dropout_rate > 0 and random.random() < self.cfg_dropout_rate:
            caption = _NULL_TEXT
        text_ids, caption = self._tokenize_caption(caption)

        return dict(
            __key__=uuid,
            __url__=image_path,
            dataset_name=self.datasource_name,
            images=image_tensor,
            padding_mask=torch.zeros((1, target_h, target_w), dtype=torch.float32),
            image_size=torch.tensor([target_h, target_w, target_h, target_w], dtype=torch.float32),
            ai_caption=caption,
            sampled_caption_style=sampled_style,
            text_token_ids=torch.tensor(text_ids),
            fps=24,
            num_frames=1,
        )

    def process_one_sample(
        self,
        uuid: str,
        metadata: dict,
        media_path: str,
    ) -> dict | None:
        """Process a single sample: decode video/image, sample a window + caption, prepare for training.

        Works uniformly for both recipe tar data (no t2w_windows — treats the
        full video as one window with caption_* keys) and SFT JSONL data
        (t2w_windows with per-window captions). Caption selection always
        goes through the module-level ``sample_caption``, which consults
        the record's own ``caption_weights`` dict.
        """
        # print(metadata)
        if "source_dataset" not in metadata:
            metadata["source_dataset"] = "unknown"

        # Dispatch image files to the dedicated image processing path.
        if any(media_path.lower().endswith(ext) for ext in _IMAGE_EXTS):
            return self._process_image_sample(uuid, media_path, metadata)

        # Decode all frames to (T, H, W, 3)
        video_info = get_video_metadata(media_path)
        original_fps = video_info["fps"]
        total_frames = video_info["total_frames"]

        # Resolve window
        win_idx = random.randrange(len(metadata["t2w_windows"]))
        window = metadata["t2w_windows"][win_idx]
        window_start = window["start_frame"]
        window_end = min(window["end_frame"], total_frames - 1)

        frames_in_window = window_end - window_start + 1

        min_temporal_interval = max(1, (frames_in_window - 1) // (self.num_video_frames - 1))
        max_temporal_interval = max(1, (frames_in_window - 1) // (self.min_num_video_frames - 1))
        success = False
        reason = None
        for temporal_interval in range(min_temporal_interval, max_temporal_interval + 1):
            fps = original_fps / temporal_interval
            # 11.5 to include 23.976 fps
            if fps < 11.5 or fps > 36.0:
                reason = "fps is outside the acceptable range [11.5, 36.0]"
                continue

            # Center-crop temporally within the window if the video is long enough
            num_output_frames = self.num_video_frames
            max_output_frames = (frames_in_window - 1) // temporal_interval + 1
            if max_output_frames < self.num_video_frames:
                # Truncate temporally to temporal_compression_factor * N + 1
                num_output_frames = (
                    max_output_frames - 1
                ) // self.temporal_compression_factor * self.temporal_compression_factor + 1
            num_frames_before_downsample = (num_output_frames - 1) * temporal_interval + 1
            # Randomize the start frame within the window
            frames_to_drop = frames_in_window - num_frames_before_downsample
            start_offset = random.randint(
                max(0, frames_to_drop // 2 - 4),
                min(frames_to_drop, frames_to_drop // 2 + 4),
            )
            # start_frame = window_start + (frames_in_window - num_frames_before_downsample) // 2
            start_frame = window_start + start_offset
            end_frame = start_frame + num_frames_before_downsample - 1

            # Discard videos with excessive temporal cropping
            if metadata["source_dataset"] not in ["nexar20260206"]:
                if (
                    frames_in_window - num_frames_before_downsample
                ) / temporal_interval > self.max_temporal_crop_frames:
                    reason = f"excessive temporal cropping ({frames_in_window} -> {num_frames_before_downsample})"
                    continue
            success = True
            break
        if not success:
            log.warning(
                f"Skipping video {uuid} (source_dataset={metadata['source_dataset']}) "
                f"because no valid temporal interval was found (frames_in_window={frames_in_window}, fps={original_fps}, "
                f"min_temporal_interval={min_temporal_interval}, max_temporal_interval={max_temporal_interval}, reason={reason})",
                rank0_only=False,
            )
            return None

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
        for idx, frame in enumerate(ffmpeg_decode_video(media_path, scale_hw=(resize_h, resize_w), num_threads=2)):
            if idx < start_frame:
                continue
            elif idx <= end_frame:
                if (idx - start_frame) % temporal_interval == 0:
                    video_chunk.append(frame)
            else:
                break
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

        crf = 0
        if random.random() < 0.02:
            # Simulate compression artifact
            crf = random.randint(28, 42)
            try:
                video_chunk = transcode_video_with_crf(video_chunk, crf=crf, fps=fps, num_threads=2)  # [T,H,W,C]
            except Exception as e:
                log.warning(f"Failed H.264 compression artifact simulation (crf={crf}): {e}", rank0_only=False)
                crf = 0

        # THWC -> CTHW
        video_chunk = np.transpose(video_chunk, (3, 0, 1, 2))
        video = torch.from_numpy(np.ascontiguousarray(video_chunk)).to(torch.uint8)
        padding_mask = torch.zeros((1, target_h, target_w), dtype=torch.float32)
        # image_size: [target_h, target_w, orig_h, orig_w] in pixel space, for the model to crop the video
        image_size = torch.tensor([target_h, target_w, target_h, target_w], dtype=torch.float32)

        num_decoded_frames = video.shape[1]

        # Sample caption from the window via the data-source's sampler.
        caption, caption_key = sample_caption(window)

        if caption_key == "caption_json":
            # Json to dict, with random field dropout
            caption_dict = json.loads(caption)
            if random.random() < 0.8:
                caption = _random_dropout_caption_fields(caption_dict, drop_prob=0.05)
            else:
                # caption = caption["temporal_caption"]
                caption = _find_first_string_value(caption_dict, "temporal_caption")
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
        if crf >= 36:
            source_quality_strings.extend(
                [
                    "compression artifacts",
                    "macroblocking artifacts",
                    "blocky artifacts",
                    "pixelation",
                    "low bitrate",
                ]
            )
        elif crf >= 28:
            source_quality_strings.extend(
                [
                    "compression artifacts",
                    "blocky artifacts",
                    "low bitrate",
                ]
            )
        random.shuffle(source_quality_strings)
        if source_quality_strings:
            caption = {**caption, "source_quality": list(source_quality_strings)}

        cond_fps = fps if self.conditioning_fps < 0 else self.conditioning_fps
        if self.conditioning_fps_noise_std > 0 and caption_key != "caption_json":  # caption_json need precise timestamp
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
        if self.cfg_dropout_rate > 0 and random.random() < self.cfg_dropout_rate:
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

    def _prefetched_extracted_tar_iterator(
        self,
        tar_list_iterator: Iterator[TarEntry | SftEntry],
    ) -> Iterator[tuple[TarEntry | SftEntry, str, list[ExtractedMedia]]]:
        prefetch_depth = _PREFETCH_SFT_DEPTH if self.is_sft else _PREFETCH_TAR_DEPTH
        result_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=prefetch_depth)
        stop_event = threading.Event()
        worker = threading.Thread(
            target=_download_and_extract_tar_worker,
            args=(tar_list_iterator, result_queue, stop_event),
            daemon=True,
        )
        worker.start()

        def _shutdown_worker() -> None:
            stop_event.set()
            worker.join(timeout=5)

        try:
            while True:
                result = result_queue.get()
                if result.get("end") == _PREFETCH_END:
                    return
                if result["error"] is not None:
                    raise RuntimeError(f"Failed to prefetch tar {result['tar_info']}: {result['error']}")
                yield result["tar_info"], result["tmpdir"], result["extracted_videos"]
        finally:
            _shutdown_worker()

    def process_all_tar(self, tar_list_iterator: Iterator[TarEntry | SftEntry]) -> Iterator[dict | None]:
        """Process all tar files (or individual SFT videos) in the iterator. Yields training samples."""
        for tar_info, tmpdir, extracted_videos in self._prefetched_extracted_tar_iterator(tar_list_iterator):
            try:
                if isinstance(tar_info, TarEntry):
                    log.info(f"Processing tar {tar_info.tar_key}", rank0_only=False)
                    random.shuffle(extracted_videos)
                caption_type = tar_info.caption_type if isinstance(tar_info, TarEntry) else None
                for ev in extracted_videos:
                    if ev.metadata is not None:
                        meta_data: dict[str, Any] = ev.metadata
                    elif ev.metas_path is not None:
                        _, ext = os.path.splitext(ev.metas_path)
                        if ext.lower() in (".pkl", ".pickle"):
                            with open(ev.metas_path, "rb") as fb:
                                meta_data = pickle.load(fb)
                            assert isinstance(meta_data, dict)
                            meta_data["caption_type"] = caption_type
                        else:
                            with open(ev.metas_path) as f:
                                meta_data = json.load(f)
                    else:
                        meta_data = {}
                    if isinstance(tar_info, TarEntry) and tar_info.metadata_preprocessor is not None:
                        meta_data = tar_info.metadata_preprocessor(meta_data)
                    yield self.process_one_sample(ev.uuid, meta_data, ev.media_path)
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)

    def _initialize_dataset(self):
        assert not self.is_initialized, "Dataset can only be initialized once."
        # Ranks of the same pp/tp/cp group will have the same dp rank and thus share the same group id.
        # zhao: Cosmos3 does not support TP/SP/CP
        if self.shard_world_size is not None:
            train_world_size = self.shard_world_size
            train_rank = self.shard_rank
            log.info(f"Using shard_world_size: {train_world_size} and shard_rank: {train_rank}", rank0_only=False)
        else:
            train_world_size = dist.get_world_size()
            train_rank = dist.get_rank()
        train_dp_rank = train_rank
        train_num_dp_groups = train_world_size
        train_dp_group_size = 1

        # Get data worker rank. Each trainer have multiple dataloaders
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            worker_rank = worker_info.id
            total_data_ranks = worker_info.num_workers * train_num_dp_groups
            data_rank = worker_rank + train_dp_rank * worker_info.num_workers
            seed = worker_info.seed
        else:
            log.warning("No data worker info found. Using default worker rank and number of workers.", rank0_only=False)
            total_data_ranks = train_num_dp_groups
            data_rank = train_dp_rank
            seed = 42

        log.info(
            f"train_world_size: {train_world_size}; "
            f"train_rank: {train_rank}; "
            f"train_dp_rank: {train_dp_rank}; "
            f"train_num_dp_groups: {train_num_dp_groups}; "
            f"train_dp_group_size: {train_dp_group_size}; "
            f"worker_info: {worker_info}; "
            f"total_data_ranks: {total_data_ranks}; "
            f"data_rank: {data_rank}; "
            f"seed: {seed}; "
            f"shard_id: {self.shard_id}; "
            f"shard_world_size: {self.shard_world_size}; "
            f"shard_rank: {self.shard_rank}",
            rank0_only=False,
        )

        # Partition data-loader ranks across datasources by ratio (>=1 rank each).
        datasource_names_sorted = sorted(self.tar_list_by_datasource_name.keys())
        assert total_data_ranks >= len(datasource_names_sorted), (
            f"total_data_ranks ({total_data_ranks}) must be >= number of datasources ({len(datasource_names_sorted)}) "
            "so each datasource gets at least one rank."
        )

        # Partition ranks across datasources, keeping image and video on separate dp_ranks.
        ordered_names, allocations, ordered_ratios = allocate_ranks_by_modality(
            total_data_ranks=total_data_ranks,
            train_num_dp_groups=train_num_dp_groups,
            datasource_names=datasource_names_sorted,
            ratio_by_name=self.ratio_by_datasource_name,
            modality_by_name=self.modality_by_datasource_name,
        )

        total_ratio = sum(ordered_ratios)
        expected_ratios = [r / total_ratio for r in ordered_ratios]
        actual_ratios = [a / total_data_ranks for a in allocations]
        lines = [f"SFTDataset data-rank allocation ({total_data_ranks} data ranks):"]
        start = 0
        for i, (name, alloc) in enumerate(zip(ordered_names, allocations)):
            end = start + alloc - 1
            lines.append(
                f"  {name} (ratio {ordered_ratios[i]}): ranks {start}-{end} ({alloc} ranks) "
                f"| expected {expected_ratios[i]:.2%}, actual {actual_ratios[i]:.2%}"
            )
            start += alloc
        log.info("\n".join(lines), rank0_only=False)

        cumulative = 0
        ds_idx = None  # Will be set in the loop
        rank_within_ds = None  # Will be set in the loop
        num_ranks_ds = None  # Will be set in the loop
        for i, alloc in enumerate(allocations):
            if data_rank < cumulative + alloc:
                ds_idx = i
                rank_within_ds = data_rank - cumulative
                num_ranks_ds = alloc
                break
            cumulative += alloc
        assert ds_idx is not None and num_ranks_ds is not None
        self.datasource_name = ordered_names[ds_idx]
        tar_list_ds = self.tar_list_by_datasource_name[self.datasource_name]
        # tar_list_ds is not shuffled, thus interleaving here.
        if len(tar_list_ds) < num_ranks_ds:
            log.warning(
                f"tar_list_ds is smaller than num_ranks_ds: {len(tar_list_ds)} < {num_ranks_ds}. Replicating instead of sharding.",
                rank0_only=False,
            )
            self.tar_list = tar_list_ds
        else:
            self.tar_list = tar_list_ds[rank_within_ds::num_ranks_ds]
        self.is_sft = len(self.tar_list) > 0 and isinstance(self.tar_list[0], SftEntry)
        log.info(
            f"data_rank={data_rank}: datasource={self.datasource_name!r}, "
            f"tar_shard rank_within_ds={rank_within_ds}, num_ranks_ds={num_ranks_ds}, "
            f"alloc_tars={len(self.tar_list)} (tar_list_ds {len(tar_list_ds)})",
            rank0_only=False,
        )
        self.is_initialized = True
        return data_rank

    def __iter__(self):
        data_rank = self._initialize_dataset()

        # Make sure the data within a DRank is identical (for CP)
        # rng = random.Random(data_rank + self.shard_id * 12345)
        rng = random.Random()  # Make sure data is different every time it resumes

        def tarlist_iterator():
            while True:
                rng.shuffle(self.tar_list)
                yield from self.tar_list

        for sample in self.process_all_tar(tarlist_iterator()):
            if sample is None:
                continue
            yield sample


def get_sft_dataset(
    resolution: str = "480",
    num_video_frames: int = 253,
    tokenizer_config: Optional[Any] = None,
    cfg_dropout_rate: float = 0.1,
    conditioning_fps: float = -1,
    conditioning_fps_noise_std: float = 0.1,
    conditioning_config: dict[int, float] | None = None,
    include_image_data: bool = True,
    temporal_compression_factor: int = 4,
    **kwargs,
) -> SFTDataset:
    """Create SFT video dataset from one or more JSONL files on S3.

    Args:
        resolution: Output resolution (e.g., "720", "480")
        num_video_frames: Number of frames to extract from each video.
            Videos with fewer frames are skipped at decode time.
            Use -1 to take native chunks from the t2w_window metadata.
        tokenizer_config: Config for the tokenizer
        cfg_dropout_rate: Dropout rate for the caption
        cfg_dropout_keep_metadata: If True, CFG dropout fires before appending
            duration/FPS/resolution text so that metadata is preserved during
            unconditional guidance.  If False (default), dropout fires after
            and clears the entire caption including metadata.
        conditioning_fps: FPS value used for duration/FPS conditioning.
            A positive value is used directly (default 24).  A negative
            value (e.g. ``-1``) means the actual effective FPS
            (``original_fps / temporal_interval``) is used instead.
        conditioning_fps_noise_std: Standard deviation of log-normal
            multiplicative noise applied to ``conditioning_fps``.  The FPS
            is multiplied by ``exp(N(0, std))``.  0.0 (default) disables
            the noise.
        conditioning_config: Weighted distribution mapping latent-frame counts
            to unnormalized probabilities for image-to-video conditioning.
            Example: ``{0: 0.7, 1: 0.2, 2: 0.1}``.  ``None`` disables
            conditioning (all frames are generation targets).
        include_image_data: If false, skip image datacollections in the
            recipe-backed loader so only video datasources are returned.
        temporal_compression_factor: VAE temporal compression factor used to
            convert pixel frame count to latent frame count.
    Returns:
        SFTDataset instance
    """
    log.info(f"Unknown kwargs for get_sft_dataset: {kwargs}")
    assert resolution in VIDEO_RES_SIZE_INFO.keys(), "The provided resolution cannot be found in VIDEO_RES_SIZE_INFO."

    raise RuntimeError("the SDG recipe loader is not available in the public release")



if __name__ == "__main__":
    import os  # noqa: I001
    from pathlib import Path

    from cosmos_framework.configs.core.lazy_call import LazyCall as L
    from cosmos_framework.configs.base.defaults.reasoner import create_qwen2_tokenizer_with_download
    from cosmos_framework.datasets.generator.joint_dataloader import custom_collate_fn

    # Output folder for debug videos (all ranks save; filenames include rank)
    debug_video_dir = Path("results/debug")
    debug_video_dir.mkdir(parents=True, exist_ok=True)

    # Initialize distributed environment
    dist.init_process_group(backend="nccl")

    # Get rank and world size
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    # Set device
    torch.cuda.set_device(local_rank)

    context_parallel_size = 1
    tensor_model_parallel_size = 1
    pipeline_model_parallel_size = 1
    data_parallel_size = world_size // (
        context_parallel_size * tensor_model_parallel_size * pipeline_model_parallel_size
    )

    if rank == 0:
        print(f"World size: {world_size}")
        print(f"Context parallel size: {context_parallel_size}")
        print(f"Tensor parallel size: {tensor_model_parallel_size}")
        print(f"Pipeline parallel size: {pipeline_model_parallel_size}")
        print(f"Data parallel size: {data_parallel_size}")

    tokenizer_config: Any = L(create_qwen2_tokenizer_with_download)(
        pretrained_model_name="Qwen/Qwen3-VL-8B-Instruct",
        config_variant="gcp",
    )

    # Create dataset
    dataset = get_sft_dataset(
        # resolution="704",
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=0.1,
        conditioning_config={1: 1.0},
    )

    print(f"\n[Rank {rank}] Dataset created successfully!")

    # Create DataLoader
    batch_size = 1
    num_workers = 4

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        collate_fn=custom_collate_fn,
        in_order=True,
    )

    print(f"\n[Rank {rank}] DataLoader created with:")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Num workers: {num_workers}")

    # Simulate training loop
    num_epochs = 2
    max_batches_per_epoch = 50

    for epoch in range(num_epochs):
        print(f"\n{'=' * 100}")
        print(f"[Rank {rank}] Starting Epoch {epoch + 1}/{num_epochs}")
        print(f"{'=' * 100}")

        batch_count = 0
        sample_count = 0

        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= max_batches_per_epoch:
                print(f"[Rank {rank}] Reached max batches limit ({max_batches_per_epoch}), stopping epoch...")
                break

            sample_count += 1
            batch_count += 1

            print(f"\n{'-' * 100}")
            print(f"[Rank {rank}] Batch {batch_idx + 1}")
            print(f"{'-' * 100}")

            # Extract single sample from batch (index 0)
            sample = {}
            for key, value in batch.items():
                if isinstance(value, list):
                    sample[key] = value[0]
                elif isinstance(value, torch.Tensor):
                    sample[key] = value[0]
                else:
                    sample[key] = value

            # Print sample information
            print(f"  UUID:          {sample.get('__key__', 'N/A')}")
            print(f"  Dataset:       {sample.get('dataset_name', 'N/A')}")
            print(f"  S3 Location:   {sample.get('__url__', 'N/A')}")
            print(f"  Caption style: {sample.get('sampled_caption_style', 'N/A')}")

            clip_id = sample.get("__key__", f"batch_{batch_idx}")
            ds_name = sample.get("dataset_name", "unknown")
            safe_name = f"{ds_name}_{clip_id}".replace("/", "_").replace("..", "_")[:120]

            # Media: image or video
            image_tensor = sample.get("images")
            video_tensor = sample.get("video")
            if image_tensor is not None and isinstance(image_tensor, torch.Tensor):
                _, H, W = image_tensor.shape
                print(f"  Image Shape:   {tuple(image_tensor.shape)} (C x H x W)")
                print(f"  Resolution:    {H}x{W}")
                out_path = debug_video_dir / f"rank{rank}_{safe_name}.png"
                img_np = image_tensor.permute(1, 2, 0).cpu().numpy()
                _PIL_Image.fromarray(img_np).save(str(out_path))
                print(f"  Saved image:   {out_path}")
            elif video_tensor is not None and isinstance(video_tensor, torch.Tensor):
                _, T, H, W = video_tensor.shape
                print(f"  Video Shape:   {tuple(video_tensor.shape)} (C x T x H x W)")
                print(f"  Resolution:    {H}x{W}")
                out_path = debug_video_dir / f"rank{rank}_{safe_name}.mp4"
                fps_val = float(sample.get("conditioning_fps", sample.get("fps", 24)))
                save_video_frames_to_mp4(
                    video_tensor, str(out_path), fps=16, overlay_frame_id=True, fps_to_show=fps_val
                )
                print(f"  Saved video:   {out_path}")

            # Sequence plan
            seq_plan = sample.get("sequence_plan")
            if seq_plan is not None:
                print(f"  SequencePlan:  cond_frames={seq_plan.condition_frame_indexes_vision}")

            # Frame / FPS info (video only)
            if video_tensor is not None:
                print(f"  Frame Range:   {sample.get('frame_start', 'N/A')} - {sample.get('frame_end', 'N/A')}")
                print(f"  FPS:           {sample.get('fps', 'N/A')}")
                print(f"  Cond FPS:      {sample.get('conditioning_fps', 'N/A')}")
                print(f"  Total Frames:  {sample.get('num_frames', 'N/A')}")

            # Caption information
            caption = sample.get("ai_caption", "")
            if caption:
                word_count = len(caption.split())
                print(f"  Caption Len:   {len(caption)} chars, {word_count} words")
                print(f"  Caption:\n{caption}")

            # Text token IDs
            text_token_ids = sample.get("text_token_ids")
            if text_token_ids is not None:
                if isinstance(text_token_ids, torch.Tensor):
                    text_token_ids = text_token_ids.cpu().tolist()
                num_tokens = len(text_token_ids)
                print(f"  text_token_ids: {num_tokens} tokens")
                preview_len = 15
                if num_tokens <= preview_len * 2:
                    print(f"  token_ids:      {text_token_ids}")
                else:
                    head = text_token_ids[:preview_len]
                    tail = text_token_ids[-preview_len:]
                    print(f"  token_ids:     {head} ... {tail}")
                # Decode for readability when tokenizer is available
                vlm_processor = getattr(dataset, "_processor", None)
                decode_fn = getattr(vlm_processor, "decode", None) if vlm_processor is not None else None
                if callable(decode_fn):
                    try:
                        decoded = decode_fn(text_token_ids, skip_special_tokens=False)
                        decoded_str = decoded if isinstance(decoded, str) else str(decoded)
                        decoded_preview = decoded_str[:120] + "..." if len(decoded_str) > 120 else decoded_str
                        decoded_preview = decoded_preview.replace("\n", " ")
                        print(f'  decoded:       "{decoded_preview}"')
                    except Exception:
                        pass

            print(f"{'-' * 100}")

            torch.cuda.synchronize()

        print(f"\n{'=' * 100}")
        print(f"[Rank {rank}] Epoch {epoch + 1} Summary:")
        print(f"  - Batches processed: {batch_count}")
        print(f"  - Samples processed: {sample_count}")
        print(f"{'=' * 100}")

        dist.barrier()
        if rank == 0:
            print(f"\nAll ranks completed Epoch {epoch + 1}")

    print(f"\n[Rank {rank}] Training simulation completed!")

    # Cleanup
    print(f"[Rank {rank}] Cleaning up...")
    dist.destroy_process_group()
    print(f"[Rank {rank}] Done!")

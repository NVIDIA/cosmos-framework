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

"""Lance SFT reader for multi-shot reference-to-video (R2V) training.

The target clip, its caption window, frame sampling and prompt formatting are
exactly those of :class:`LanceSFTVideoDataset`. Each row additionally lists its
reference images (``picture_uris_json``: element ``n - 1`` holds every rendered
version of ``<Picture n>``); one random version per picture is downloaded and
decoded while the sample is processed. Each snapshot table is read directly at
its latest version, which must equal the pinned version and row count.

Emitted samples follow the multi-item layout of video editing with references::

    video      = [ref_1 [C,1,H1,W1], ..., ref_N [C,1,HN,WN], target [C,T,H,W]]   (uint8)
    image_size = [one [4] tensor per item]

Every item before the last is a fully clean condition; the target is generated
and is the only item with a loss. Its leading latent frame is also clean with
probability ``first_frame_condition_prob`` (the reader's ``conditioning_config``).
``<Picture n>`` is bound to the n-th reference item purely by order, so an
optional shuffle permutes the references and renumbers the prompt's tags in one
pass. Rows without references emit ``video=[target]``, which packs exactly like
an ordinary video sample.
"""

from __future__ import annotations

import io
import json
import random
import re
from collections.abc import Sequence
from typing import Any, Optional

import numpy as np
import torch
from PIL import Image

from cosmos_framework.data.generator.processors.image_resize import get_max_pixels_resized_size
from cosmos_framework.datasets.generator.lance.multishot_r2v_reference_spec import (
    MULTISHOT_R2V_REFERENCE_CAPTION_KEY,
    MULTISHOT_R2V_REFERENCE_PICTURE_URIS_COLUMN,
)
from cosmos_framework.datasets.generator.local_datasets.helper import download_from_s3
from cosmos_framework.datasets.generator.local_datasets.lance_sft_dataset import (
    DEFAULT_CREDENTIAL_PATH,
)
from cosmos_framework.datasets.generator.local_datasets.sft_recipes.common import (
    s3_client_from_credential_path,
)
from cosmos_framework.datasets.generator.local_datasets.sft_recipes.lance_sft_video import (
    LanceSFTVideoDataset,
)
from cosmos_framework.datasets.generator.utils import VIDEO_RES_SIZE_INFO
from cosmos_framework.runtime.logging import log

# Area of one 480p frame (832x480): references keep roughly the target's per-frame token cost.
DEFAULT_MAX_REFERENCE_PIXELS: int = 832 * 480
# Wan2.2 VAE spatial compression (16) times the diffusion patch size (2).
DEFAULT_REFERENCE_SIZE_DIVISOR: int = 32
# Same probability as the reference-to-image recipe uses for its non-public data.
DEFAULT_REFERENCE_SHUFFLE_PROB: float = 0.15

# R2V prompts are longer than ordinary captions (up to ~3,000 words); the base reader's limit is 4,096.
DEFAULT_MAX_TEXT_TOKENS: int = 6144

_PICTURE_TAG_RE: re.Pattern[str] = re.compile(r"<Picture (\d+)>")
_MAX_SHUFFLE_ATTEMPTS: int = 5


def parse_picture_uris(value: object) -> list[list[str]]:
    """Parse ``picture_uris_json`` into one non-empty version list per ``<Picture n>``.

    Args:
        value: JSON text (or an already-decoded list) whose element ``n - 1`` lists
            the URIs of every rendered version of ``<Picture n>``.

    Returns:
        The version lists in picture order; empty when the row has no references.

    Raises:
        ValueError: If the value is missing or malformed.
    """
    if value is None:
        raise ValueError("picture_uris_json is NULL.")
    decoded = json.loads(value) if isinstance(value, (str, bytes)) else value
    if not isinstance(decoded, list):
        raise ValueError(f"picture_uris_json must be a JSON list, got {type(decoded).__name__}.")
    pictures: list[list[str]] = []
    for number, versions in enumerate(decoded, start=1):
        if not isinstance(versions, list) or not versions:
            raise ValueError(f"<Picture {number}> must list at least one rendered version.")
        if not all(isinstance(uri, str) and uri for uri in versions):
            raise ValueError(f"<Picture {number}> version URIs must be non-empty strings.")
        pictures.append(list(versions))
    return pictures


def sample_reference_order(num_references: int, shuffle_prob: float) -> list[int]:
    """Return the reference order for one sample: ``order[i]`` is the original index at position ``i``.

    With probability ``shuffle_prob`` a non-identity permutation is drawn (when one
    exists within a few attempts); otherwise the original order is kept.
    """
    identity = list(range(num_references))
    if num_references < 2 or shuffle_prob <= 0.0 or random.random() >= shuffle_prob:
        return identity
    for _ in range(_MAX_SHUFFLE_ATTEMPTS):
        candidate = random.sample(identity, num_references)
        if candidate != identity:
            return candidate
    return identity


def renumber_picture_tags(prompt: str, order: Sequence[int]) -> str:
    """Rewrite ``<Picture n>`` tags so they follow references reordered by ``order``.

    A single regex pass maps each original number to its new position, so swaps never
    cascade. Validating every tag against ``len(order)`` also rejects prompts that cite a
    picture the row does not provide.

    Raises:
        ValueError: If the prompt cites a picture outside ``1..len(order)``.
    """
    new_position = {original: position for position, original in enumerate(order)}

    def _replace(match: re.Match[str]) -> str:
        original = int(match.group(1)) - 1
        if original not in new_position:
            raise ValueError(f"prompt cites <Picture {original + 1}> but the row has {len(order)} reference(s).")
        return f"<Picture {new_position[original] + 1}>"

    return _PICTURE_TAG_RE.sub(_replace, prompt)


def load_reference_image(
    source: str | bytes,
    max_pixels: int = DEFAULT_MAX_REFERENCE_PIXELS,
    size_divisor: int = DEFAULT_REFERENCE_SIZE_DIVISOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode one reference image (a path or encoded bytes) into a uint8 one-frame clip and its ``image_size``.

    Images whose area exceeds ``max_pixels`` are downscaled with their aspect ratio kept;
    smaller images are never upscaled. Both sides are then floored to multiples of
    ``size_divisor`` so the VAE latent grid patchifies exactly.

    Returns:
        ``(clip, image_size)``: clip ``[C,1,H,W]`` uint8 and ``image_size`` ``[4]`` float32
        holding ``[H, W, H, W]`` (no padding, so content and canvas sizes agree).
    """
    with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as image:
        image.load()
        rgb = image.convert("RGB")
    width, height = get_max_pixels_resized_size(
        rgb.width, rgb.height, max_pixels=max_pixels, padding_constant=size_divisor
    )
    if (width, height) != rgb.size:
        rgb = rgb.resize((width, height), resample=Image.Resampling.BICUBIC)
    pixels = np.asarray(rgb, dtype=np.uint8)  # [H,W,C]
    clip = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1))).unsqueeze(1)  # [C,1,H,W]
    image_size = torch.tensor([height, width, height, width], dtype=torch.float32)  # [4]
    return clip, image_size


def check_snapshot_identity(
    uri: str, version: int, num_rows: int, expected_version: int, expected_num_rows: int
) -> None:
    """Raise unless an opened snapshot table is the pinned version with the pinned row count."""
    if version != expected_version or num_rows != expected_num_rows:
        raise ValueError(
            f"R2V snapshot {uri!r} is at version {version} with {num_rows:,} rows; this run is pinned to "
            f"version {expected_version} with {expected_num_rows:,} rows."
        )


class LanceSFTReferenceVideoDataset(LanceSFTVideoDataset):
    """Multi-shot video SFT samples conditioned on reference images (R2V)."""

    DEFAULT_DATASOURCE_NAME = "lance_sft_reference_video"

    # The prompt is a plain-text column: one window over the whole clip. Its [Shot n] headings and clip-relative
    # timecodes reach the caption unchanged (only seed21pro captions have timecodes stripped), and the reader
    # rejects FPS noise, so the caption's FPS matches them.
    ALL_CAPTION_KEYS = (*LanceSFTVideoDataset.ALL_CAPTION_KEYS, MULTISHOT_R2V_REFERENCE_CAPTION_KEY)

    def __init__(
        self,
        *,
        expected_version: int,
        expected_num_rows: int,
        max_text_tokens: int = DEFAULT_MAX_TEXT_TOKENS,
        picture_uris_column: str = MULTISHOT_R2V_REFERENCE_PICTURE_URIS_COLUMN,
        reference_shuffle_prob: float = DEFAULT_REFERENCE_SHUFFLE_PROB,
        max_reference_pixels: int = DEFAULT_MAX_REFERENCE_PIXELS,
        reference_size_divisor: int = DEFAULT_REFERENCE_SIZE_DIVISOR,
        max_reference_images: int | None = None,
        **video_kwargs: Any,
    ) -> None:
        """Create the reader.

        Args:
            expected_version: Version of the snapshot table; reading fails if its latest version differs.
            expected_num_rows: Row count of the snapshot table at that version.
            max_text_tokens: Maximum tokenized caption length before truncation.
            picture_uris_column: JSON column listing each picture's rendered versions.
            reference_shuffle_prob: Per-sample probability of permuting the references
                and renumbering the prompt's ``<Picture n>`` tags accordingly.
            max_reference_pixels: Area cap for each reference image; larger images are
                downscaled with their aspect ratio kept, smaller ones are not upscaled.
            reference_size_divisor: Each reference side is floored to this multiple.
            max_reference_images: Optional cap; rows citing more pictures are skipped,
                since truncation would leave prompt tags without images.
            **video_kwargs: Forwarded to :class:`LanceSFTVideoDataset`.
        """
        if video_kwargs.get("conditioning_fps_noise_std", 0.0) > 0:
            raise ValueError(
                "R2V prompts carry clip-relative timecodes; FPS noise would make the caption's FPS disagree with them."
            )
        if max_text_tokens < 1:
            raise ValueError(f"max_text_tokens must be positive, got {max_text_tokens}.")
        if not picture_uris_column:
            raise ValueError("picture_uris_column must name the reference-image column.")
        if not 0.0 <= reference_shuffle_prob <= 1.0:
            raise ValueError(f"reference_shuffle_prob must be in [0, 1], got {reference_shuffle_prob}.")
        if reference_size_divisor < 1:
            raise ValueError(f"reference_size_divisor must be positive, got {reference_size_divisor}.")
        if max_reference_pixels < reference_size_divisor * reference_size_divisor:
            raise ValueError(
                f"max_reference_pixels={max_reference_pixels} cannot hold one "
                f"{reference_size_divisor}x{reference_size_divisor} block."
            )
        if max_reference_images is not None and max_reference_images < 1:
            raise ValueError(f"max_reference_images must be positive when set, got {max_reference_images}.")
        self.picture_uris_column: str = picture_uris_column
        self.reference_shuffle_prob: float = float(reference_shuffle_prob)
        self.max_reference_pixels: int = int(max_reference_pixels)
        self.reference_size_divisor: int = int(reference_size_divisor)
        self.max_reference_images: int | None = max_reference_images
        self.expected_version: int = int(expected_version)
        self.expected_num_rows: int = int(expected_num_rows)
        self.max_text_tokens: int = int(max_text_tokens)
        self._reference_client: Any = None  # created lazily in each data-loader worker
        super().__init__(**video_kwargs)

    def _media_columns(self) -> list[str]:
        return [*super()._media_columns(), self.picture_uris_column]

    def _open_shard(self) -> tuple[Any, np.ndarray]:
        ds, indices = super()._open_shard()
        check_snapshot_identity(
            self.lance_uri, ds.version, ds.count_rows(), self.expected_version, self.expected_num_rows
        )
        if self.picture_uris_column not in self._load_columns:
            raise ValueError(
                f"R2V table {self.lance_uri!r} has no {self.picture_uris_column!r} column; "
                "reference images cannot be read."
            )
        return ds, indices

    def _tokenize_caption(self, caption: str) -> tuple[list[int], str]:
        """Tokenize like the base reader, truncating at ``max_text_tokens``."""
        text_ids = self._processor.tokenize_text(caption, is_video=False, use_system_prompt=False)
        if len(text_ids) > self.max_text_tokens:
            log.warning(f"Text ids are too long, truncating: {len(text_ids)} > {self.max_text_tokens}")
        return text_ids[: self.max_text_tokens], caption

    def _row_pictures(self, row: dict[str, Any]) -> list[list[str]]:
        pictures = parse_picture_uris(row.get(self.picture_uris_column))
        if self.max_reference_images is not None and len(pictures) > self.max_reference_images:
            raise ValueError(
                f"row cites {len(pictures)} pictures, above max_reference_images={self.max_reference_images}."
            )
        return pictures

    def _load_references(self, row: dict[str, Any]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Download and decode one randomly chosen rendered version of every picture, in picture order.

        Raises on a failed download; the base reader then logs and skips the sample.
        """
        if self._reference_client is None:
            self._reference_client = s3_client_from_credential_path(self.credential_path)
        references = []
        for versions in self._row_pictures(row):
            uri = random.choice(versions)
            data = download_from_s3(self._reference_client, uri)
            if not data:
                raise OSError(f"reference image download failed: {uri}")
            references.append(
                load_reference_image(
                    data, max_pixels=self.max_reference_pixels, size_divisor=self.reference_size_divisor
                )
            )
        return references

    def _renumbered_row(self, row: dict[str, Any], order: Sequence[int]) -> dict[str, Any]:
        """Copy of ``row`` whose caption columns cite pictures by their position in ``order``."""
        renumbered = dict(row)
        for key in self.caption_keys:
            if isinstance(row.get(key), str):
                renumbered[key] = renumber_picture_tags(row[key], order)
        return renumbered

    def process_one_sample(self, uuid: str, row: dict[str, Any], media_path: str) -> dict[str, Any] | None:
        """Decode the target clip as video SFT does, then prepend its reference images.

        Returns ``None`` to skip the sample, like the parent reader.
        """
        references = self._load_references(row)
        order = sample_reference_order(len(references), self.reference_shuffle_prob)
        sample = super().process_one_sample(uuid, self._renumbered_row(row, order), media_path)
        if sample is None:
            return None
        ordered = [references[index] for index in order]
        # Target last: the packer keeps every earlier item clean and applies the
        # sequence plan's conditioning frames to the final item only.
        sample["video"] = [*(clip for clip, _ in ordered), sample["video"]]  # N x [C,1,H,W] + [C,T,H,W]
        sample["image_size"] = [*(size for _, size in ordered), sample["image_size"]]  # (N + 1) x [4]
        return sample


def first_frame_conditioning(first_frame_condition_prob: float) -> dict[int, float]:
    """Map the first-frame probability to the reader's latent-frame conditioning distribution."""
    if not 0.0 <= first_frame_condition_prob <= 1.0:
        raise ValueError(f"first_frame_condition_prob must be in [0, 1], got {first_frame_condition_prob}.")
    distribution = {0: 1.0 - first_frame_condition_prob, 1: first_frame_condition_prob}
    return {frames: probability for frames, probability in distribution.items() if probability > 0.0}


def get_lance_sft_reference_video_dataset(
    *,
    lance_uri: str,
    expected_version: int,
    expected_num_rows: int,
    credential_path: str = DEFAULT_CREDENTIAL_PATH,
    resolution: str = "480",
    num_video_frames: int = 369,
    tokenizer_config: Optional[Any] = None,
    cfg_dropout_rate: float = 0.1,
    conditioning_fps: float = -1,
    conditioning_fps_noise_std: float = 0.0,
    first_frame_condition_prob: float = 0.0,
    temporal_compression_factor: int = 4,
    caption_keys: dict[str, float] | None = None,
    required_caption_key: str | None = MULTISHOT_R2V_REFERENCE_CAPTION_KEY,
    global_shuffle_seed: int = 1234,
    num_download_threads: int = 4,
    max_samples_per_shard: int | None = None,
    datasource_name: str | None = None,
    sample_weight_column: str = "",
    max_text_tokens: int = DEFAULT_MAX_TEXT_TOKENS,
    temporal_sampling_mode: str = "full_span",
    picture_uris_column: str = MULTISHOT_R2V_REFERENCE_PICTURE_URIS_COLUMN,
    reference_shuffle_prob: float = DEFAULT_REFERENCE_SHUFFLE_PROB,
    max_reference_pixels: int = DEFAULT_MAX_REFERENCE_PIXELS,
    reference_size_divisor: int = DEFAULT_REFERENCE_SIZE_DIVISOR,
    max_reference_images: int | None = None,
) -> LanceSFTReferenceVideoDataset:
    """Create the R2V reader; target-clip options match ``get_lance_sft_video_dataset``.

    Args:
        lance_uri: R2V snapshot table; every row is in the training population.
        expected_version: Snapshot table version; reading fails if the table's latest version differs.
        expected_num_rows: Snapshot table row count at that version.
        first_frame_condition_prob: Probability that the target's first latent frame
            is also a clean condition (references are always present). ``0`` trains
            pure reference-to-video.
        reference_shuffle_prob: Probability of permuting references and renumbering
            ``<Picture n>`` tags in the prompt.
        max_reference_pixels: Per-reference area cap; larger images are downscaled
            with their aspect ratio kept, smaller ones are never upscaled.
        reference_size_divisor: Each reference side is floored to this multiple.
        max_reference_images: Optional cap on cited pictures; larger rows are skipped.

    The remaining arguments are documented on ``get_lance_sft_video_dataset``.
    Without ``caption_keys`` the prompt column is used alone.
    """
    if resolution not in VIDEO_RES_SIZE_INFO:
        raise ValueError(f"Resolution {resolution!r} is not in VIDEO_RES_SIZE_INFO.")
    conditioning_config = first_frame_conditioning(first_frame_condition_prob)
    caption_keys = dict(caption_keys) if caption_keys else {MULTISHOT_R2V_REFERENCE_CAPTION_KEY: 1.0}
    log.info(
        f"R2V reader: first_frame_condition_prob={first_frame_condition_prob}, "
        f"reference_shuffle_prob={reference_shuffle_prob}, max_reference_pixels={max_reference_pixels}"
    )
    return LanceSFTReferenceVideoDataset(
        expected_version=expected_version,
        expected_num_rows=expected_num_rows,
        max_text_tokens=max_text_tokens,
        picture_uris_column=picture_uris_column,
        reference_shuffle_prob=reference_shuffle_prob,
        max_reference_pixels=max_reference_pixels,
        reference_size_divisor=reference_size_divisor,
        max_reference_images=max_reference_images,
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

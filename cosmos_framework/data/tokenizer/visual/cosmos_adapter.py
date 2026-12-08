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

"""Adapter module for sparse tensor data augmentation.

This module provides augmentors for converting images/videos to sparse tensor format.
It provides:

1. SparseTokenizerAugmentor - Wraps process_image() as an Imaginaire augmentor
2. Augmentation provider functions for training and validation
3. Integration with IterativeJointDataLoader for multi-source mixing

Usage:
    from projects.cosmos3.tokenizer.uniae.datasets.cosmos_adapter import (
        SparseImageAugmentor,
        SparseImageTextAugmentor,
        get_sparse_image_dataset,
    )
"""

import hashlib
import io
import json
import random
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from PIL import Image

from cosmos_framework.configs.core import LazyCall
from cosmos_framework.data.augmentors.augmentor import Augmentor
from cosmos_framework.data.decoders.torchcodec_video import decode_frames_nhwc_uint8, probe_video
from cosmos_framework.data.tokenizer.visual.safe_pickle import load_restricted_pickle
from cosmos_framework.data.tokenizer.visual.sample_identity import stateless_sample_occurrence_identity
from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
    TextTokenizer,
    process_image,
)

_ALL_CHUNK_SOURCE_PREFIXES = (
    "a2d2/",
    "agibot_",
    "agibot_hand_",
    "bridgev2p1_",
    "droid_success_",
    "gr00t_",
    "nexar/",
    "onex_",
    "openx_short_",
    "physical-ai-special_",
    "robomind_",
    "smartspace_",
)


def _validate_stateless_sample_rng_seed(seed: int | None) -> int | None:
    """Validate an optional per-occurrence reconstruction RNG seed."""
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 1 << 63:
        raise ValueError(f"stateless_sample_rng_seed must be an integer in [0, 2**63), got {seed!r}.")
    return seed


def _stateless_sample_rng_identity(data_dict: dict[str, Any], *, base_seed: int, domain: str) -> tuple[Any, ...]:
    """Return a stable identity for one reconstruction sample occurrence."""
    return (
        "cosmos3_tokenizer_reconstruction_stateless_rng_v2",
        domain,
        base_seed,
        *stateless_sample_occurrence_identity(
            data_dict,
            context="Stateless reconstruction augmentation",
        ),
    )


@contextmanager
def _stateless_sample_rng(
    data_dict: dict[str, Any],
    *,
    base_seed: int | None,
    domain: str,
) -> Iterator[None]:
    """Install and restore replayable Python, NumPy, and Torch CPU RNG state."""
    if base_seed is None:
        yield
        return
    identity = _stateless_sample_rng_identity(data_dict, base_seed=base_seed, domain=domain)
    payload = json.dumps(identity, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=32, person=b"cosmos3-rec-rng").digest()
    python_seed = int.from_bytes(digest[0:8], byteorder="big")
    numpy_seed = int.from_bytes(digest[8:16], byteorder="big") % (1 << 32)
    torch_seed = int.from_bytes(digest[16:24], byteorder="big") % (1 << 63)

    ambient_python_state = random.getstate()
    ambient_numpy_state = np.random.get_state()
    ambient_torch_state = torch.get_rng_state()  # [R]
    seeded_torch_generator = torch.Generator(device="cpu")
    seeded_torch_generator.manual_seed(torch_seed)
    seeded_torch_state = seeded_torch_generator.get_state()  # [R]
    random.seed(python_seed)
    np.random.seed(numpy_seed)
    torch.set_rng_state(seeded_torch_state)
    try:
        yield
    finally:
        random.setstate(ambient_python_state)
        np.random.set_state(ambient_numpy_state)
        torch.set_rng_state(ambient_torch_state)


class SparseImageAugmentor(Augmentor):
    """Augmentor that converts images to sparse tensor format (feats, coords).

    This augmentor wraps the tokenizer's process_image() function to integrate
    with the Imaginaire augmentation pipeline while producing sparse tensor output.

    Args:
        input_keys: List of input keys to read image from (e.g., ["images"])
        output_keys: Output keys (default: ["feats", "coords"])
        patch_size: Tuple of (Pt, Ph, Pw) for temporal and spatial patch sizes
        min_resolution: Minimum (H, W) resolution
        max_resolution: Maximum (H, W) resolution
        size_factor: Factor to make dimensions divisible by
        temporal_padding_to: Minimum temporal dimension
        padding_type: "zero" or "repeat" for temporal padding
        random_crop: Whether to randomly crop (vs center crop)
        random_resolution: Whether to randomly sample resolution
        patch_sample_ratio: Ratio of patches to sample [min, max] or single value
        max_seq_len: Maximum sequence length (raises error if exceeded)
        square_image_length: Target square image length (overrides min/max)
        horizontal_flip: Whether to apply random horizontal flip
        horizontal_flip_prob: Probability of horizontal flip (default: 0.5)
        downsample_strategy: Spatial downsampling strategy passed to process_image()
        media_image_key_by_source_prefix: Optional source-prefix routing for
            selecting an explicit Eagle media image key.
    """

    def __init__(
        self,
        input_keys: list[str],
        output_keys: list[str] | None = None,
        patch_size: tuple[int, int, int] = (1, 16, 16),
        min_resolution: tuple[int, int] = (64, 64),
        max_resolution: tuple[int, int] = (512, 512),
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        size_factor: int = 16,
        temporal_padding_to: int = 1,
        padding_type: str = "zero",
        random_crop: bool = True,
        random_resolution: bool = True,
        patch_sample_ratio: float | list[float] = 1.0,
        max_seq_len: int | None = None,
        square_image_length: int | None = None,
        horizontal_flip: bool = False,
        horizontal_flip_prob: float = 0.5,
        downsample_strategy: str = "single_pass",
        stateless_sample_rng_seed: int | None = None,
        media_image_key_by_source_prefix: dict[str, str] | None = None,
    ) -> None:
        output_keys = output_keys or ["feats", "coords"]
        super().__init__(input_keys, output_keys)

        self.patch_size = patch_size
        self.min_resolution = min_resolution
        self.max_resolution = max_resolution
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.size_factor = size_factor
        self.temporal_padding_to = temporal_padding_to
        self.padding_type = padding_type
        self.random_crop = random_crop
        self.random_resolution = random_resolution
        self.patch_sample_ratio = patch_sample_ratio
        self.max_seq_len = max_seq_len
        self.square_image_length = square_image_length
        self.horizontal_flip = horizontal_flip
        self.horizontal_flip_prob = horizontal_flip_prob
        self.downsample_strategy = downsample_strategy
        self.stateless_sample_rng_seed = _validate_stateless_sample_rng_seed(stateless_sample_rng_seed)
        self.media_image_key_by_source_prefix = dict(media_image_key_by_source_prefix or {})
        if any(not prefix for prefix in self.media_image_key_by_source_prefix):
            raise ValueError("media_image_key_by_source_prefix cannot contain an empty source prefix.")
        if any(not image_key for image_key in self.media_image_key_by_source_prefix.values()):
            raise ValueError("media_image_key_by_source_prefix cannot contain an empty media image key.")

    def _extract_image_from_eagle_media(self, media_data: Any, *, image_key: str | None = None) -> bytes:
        """Extract image bytes from eagle-style pickled media dict.

        Eagle datasets store media as pickled bytes containing a dict like:
        {"image_1": bytes, "video_1": bytes, ...}

        When ``image_key`` is provided, this method fails closed unless that
        exact byte-valued entry exists. Otherwise it preserves the legacy
        first-image fallback.
        """
        if isinstance(media_data, bytes):
            try:
                unpickled = load_restricted_pickle(media_data)
                if isinstance(unpickled, dict):
                    media_data = unpickled
                else:
                    if image_key is not None:
                        raise ValueError(
                            f"Source-routed Eagle media key {image_key!r} requires a pickled media mapping."
                        )
                    return media_data
            except Exception as exc:
                if image_key is not None:
                    raise ValueError(
                        f"Source-routed Eagle media key {image_key!r} requires a valid pickled media mapping."
                    ) from exc
                return media_data

        if isinstance(media_data, dict):
            if image_key is not None:
                if image_key not in media_data:
                    raise ValueError(
                        f"Required Eagle media key {image_key!r} is missing. Keys: {list(media_data.keys())}"
                    )
                image_value = media_data[image_key]
                if not isinstance(image_value, bytes):
                    raise TypeError(
                        f"Required Eagle media key {image_key!r} must contain bytes, got {type(image_value).__name__}."
                    )
                return image_value
            for key, value in media_data.items():
                if "image" in key.lower() and isinstance(value, bytes):
                    return value
            for key, value in media_data.items():
                if isinstance(value, bytes):
                    return value
            raise ValueError(f"No image bytes found in media dict. Keys: {list(media_data.keys())}")

        return media_data

    def _load_image(self, image_data: Any, *, media_image_key: str | None = None) -> torch.Tensor:
        """Load image from various formats to tensor.

        Handles:
        - PIL.Image
        - bytes (raw image or pickled eagle media dict)
        - np.ndarray / torch.Tensor
        - dict (eagle media format with image_* keys)
        - palette mode (P) images with transparency

        Args:
            image_data: Image in PIL, bytes, numpy, tensor, or eagle dict format

        Returns:
            Tensor of shape (H, W, C) with uint8 values [0, 255].
        """
        if isinstance(image_data, (bytes, dict)):
            image_data = self._extract_image_from_eagle_media(image_data, image_key=media_image_key)

        if isinstance(image_data, Image.Image):
            img = image_data
        elif isinstance(image_data, bytes):
            img = Image.open(io.BytesIO(image_data))
        elif isinstance(image_data, (np.ndarray, torch.Tensor)):
            if isinstance(image_data, torch.Tensor):
                image_data = image_data.numpy()
            if image_data.dtype != np.uint8:
                image_data = (image_data * 255).astype(np.uint8)
            img = Image.fromarray(image_data)
        else:
            raise ValueError(
                f"Unsupported image format: {type(image_data)}. "
                f"Expected PIL.Image, bytes, np.ndarray, torch.Tensor, or eagle media dict."
            )

        # Handle palette mode images with transparency
        if img.mode == "P" and "transparency" in img.info:
            image = img.convert("RGBA").convert("RGB")
        else:
            image = img.convert("RGB")

        return torch.from_numpy(np.array(image))  # [H,W,C]

    def _resolve_media_image_key(self, data_dict: dict[str, Any]) -> str | None:
        """Resolve an explicit media image key from WebDataset source metadata."""
        url_info = data_dict.get("__url__")
        meta = getattr(url_info, "meta", None)
        source_name = str(getattr(meta, "source", "") or "")
        matching_prefixes = [
            prefix for prefix in self.media_image_key_by_source_prefix if source_name.startswith(prefix)
        ]
        if not matching_prefixes:
            return None
        longest_prefix = max(matching_prefixes, key=len)
        return self.media_image_key_by_source_prefix[longest_prefix]

    def _process(self, data_dict: dict[str, Any]) -> dict[str, Any]:
        """Process image to sparse tensor format.

        Args:
            data_dict: Dictionary containing image data under input_keys[0]

        Returns:
            Updated dictionary with 'feats' and 'coords' tensors
        """
        image_key = self.input_keys[0]
        # Try primary key first, then fall back to alternatives
        if image_key in data_dict:
            image_data = data_dict[image_key]
        elif "media" in data_dict:
            image_data = data_dict["media"]
        elif "images" in data_dict:
            image_data = data_dict["images"]
        else:
            raise KeyError(
                f"Could not find image data. Tried keys: {image_key}, 'media', 'images'. Available: {list(data_dict.keys())}"
            )

        # Load image to tensor
        media_image_key = self._resolve_media_image_key(data_dict)
        image = self._load_image(image_data, media_image_key=media_image_key)  # [H,W,C]

        # Optional horizontal flip
        if self.horizontal_flip and np.random.random() < self.horizontal_flip_prob:
            image = torch.flip(image, dims=[1])  # Flip width dimension

        # Convert to sparse format
        feats, coords = process_image(
            image,
            patch_size=self.patch_size,
            min_resolution=self.min_resolution,
            max_resolution=self.max_resolution,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
            square_image_length=self.square_image_length,
            size_factor=self.size_factor,
            random_crop=self.random_crop,
            random_time=0,
            patch_sample_ratio=self.patch_sample_ratio,
            padding_type=self.padding_type,
            temporal_padding_to=self.temporal_padding_to,
            random_resolution=self.random_resolution,
            downsample_strategy=self.downsample_strategy,
        )

        # Validate output
        if coords.numel() == 0 or feats.numel() == 0:
            raise ValueError("Generated empty coordinates or features tensor")

        if self.max_seq_len is not None and coords.shape[0] > self.max_seq_len:
            return None

        # Update data dict with output tensors
        data_dict["feats"] = feats
        data_dict["coords"] = coords

        # Remove original keys to avoid collate issues with PIL images
        for key in self.input_keys:
            if key in data_dict:
                del data_dict[key]

        return data_dict

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any]:
        """Process one image under optional replayable reconstruction RNG state."""
        with _stateless_sample_rng(
            data_dict,
            base_seed=self.stateless_sample_rng_seed,
            domain="image-reconstruction-v1",
        ):
            return self._process(data_dict)


class SparseImageTextAugmentor(Augmentor):
    """Augmentor that converts image-text pairs to sparse tensor format.

    This augmentor handles image-text pairs, producing:
    - feats, coords: Sparse image representation
    - text_inputs, text_targets: Tokenized text sequences

    Args:
        input_keys: List of input keys [image_key, text_key, ...]
        output_keys: Output keys (default: ["feats", "coords", "text_inputs", "text_targets"])
        patch_size: Tuple of (Pt, Ph, Pw) for temporal and spatial patch sizes
        min_resolution: Minimum (H, W) resolution
        max_resolution: Maximum (H, W) resolution
        min_pixels: Optional minimum area budget for aspect-ratio-preserving resize
        max_pixels: Optional maximum area budget for aspect-ratio-preserving resize
        size_factor: Factor to make dimensions divisible by
        temporal_padding_to: Minimum temporal dimension
        padding_type: "zero" or "repeat" for temporal padding
        random_crop: Whether to randomly crop
        random_resolution: Whether to randomly sample resolution
        patch_sample_ratio: Ratio of patches to sample
        max_seq_len: Maximum sequence length
        square_image_length: Target square image length
        text_field: List of text field names to sample from
        text_field_rate: Probability for each text field
        text_context_length: Maximum text token length
        tokenizer_name: Name of tokenizer ("siglip2", "gemma3", "qwen3")
        horizontal_flip: Whether to apply random horizontal flip
        horizontal_flip_prob: Probability of horizontal flip
        downsample_strategy: Spatial downsampling strategy passed to process_image()
    """

    def __init__(
        self,
        input_keys: list[str],
        output_keys: list[str] | None = None,
        patch_size: tuple[int, int, int] = (1, 16, 16),
        min_resolution: tuple[int, int] = (64, 64),
        max_resolution: tuple[int, int] = (512, 512),
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        size_factor: int = 16,
        temporal_padding_to: int = 1,
        padding_type: str = "zero",
        random_crop: bool = True,
        random_resolution: bool = True,
        patch_sample_ratio: float | list[float] = [1.0, 1.0],
        max_seq_len: int | None = None,
        square_image_length: int | None = None,
        text_field: list[str] | None = None,
        text_field_rate: list[float] | None = None,
        text_context_length: int = 64,
        tokenizer_name: str = "siglip2",
        caption_variant: str | list[str] = "random",
        horizontal_flip: bool = False,
        horizontal_flip_prob: float = 0.5,
        downsample_strategy: str = "single_pass",
    ) -> None:
        output_keys = output_keys or ["feats", "coords", "text_inputs", "text_targets"]
        super().__init__(input_keys, output_keys)

        # Image processing params
        self.patch_size = patch_size
        self.min_resolution = min_resolution
        self.max_resolution = max_resolution
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.size_factor = size_factor
        self.temporal_padding_to = temporal_padding_to
        self.padding_type = padding_type
        self.random_crop = random_crop
        self.random_resolution = random_resolution
        self.patch_sample_ratio = patch_sample_ratio
        self.max_seq_len = max_seq_len
        self.square_image_length = square_image_length
        self.horizontal_flip = horizontal_flip
        self.horizontal_flip_prob = horizontal_flip_prob
        self.downsample_strategy = downsample_strategy

        # Text processing params
        self.text_field = text_field or ["caption"]
        self.text_field_rate = np.array(text_field_rate or [1.0])
        self.normalized_rates = self.text_field_rate / self.text_field_rate.sum()
        self.text_context_length = text_context_length
        # Caption variant: specific variant name, list of variants to sample from, or "random" for all
        self.caption_variant = caption_variant

        # Initialize tokenizer
        self.tokenizer = TextTokenizer(
            tokenizer_name=tokenizer_name,
            context_length=text_context_length,
            image_placeholder="<image>",
        )

    def _extract_image_from_eagle_media(self, media_data: Any) -> bytes:
        """Extract image bytes from eagle-style pickled media dict."""
        if isinstance(media_data, bytes):
            try:
                unpickled = load_restricted_pickle(media_data)
                if isinstance(unpickled, dict):
                    media_data = unpickled
                else:
                    return media_data
            except Exception:
                return media_data

        if isinstance(media_data, dict):
            for key, value in media_data.items():
                if "image" in key.lower() and isinstance(value, bytes):
                    return value
            for key, value in media_data.items():
                if isinstance(value, bytes):
                    return value
            raise ValueError(f"No image bytes found in media dict. Keys: {list(media_data.keys())}")

        return media_data

    def _load_image(self, image_data: Any) -> torch.Tensor:
        """Load image from various formats to tensor.

        Handles palette mode (P) images with transparency by converting
        to RGBA first.
        """
        if isinstance(image_data, dict):
            image_data = self._extract_image_from_eagle_media(image_data)
        elif isinstance(image_data, bytes):
            try:
                unpickled = load_restricted_pickle(image_data)
                if isinstance(unpickled, dict):
                    image_data = self._extract_image_from_eagle_media(unpickled)
            except Exception:
                pass

        if isinstance(image_data, Image.Image):
            img = image_data
        elif isinstance(image_data, bytes):
            img = Image.open(io.BytesIO(image_data))
        elif isinstance(image_data, (np.ndarray, torch.Tensor)):
            if isinstance(image_data, torch.Tensor):
                image_data = image_data.numpy()
            if image_data.dtype != np.uint8:
                image_data = (image_data * 255).astype(np.uint8)
            img = Image.fromarray(image_data)
        else:
            raise ValueError(f"Unsupported image format: {type(image_data)}")

        # Handle palette mode images with transparency
        if img.mode == "P" and "transparency" in img.info:
            image = img.convert("RGBA").convert("RGB")
        else:
            image = img.convert("RGB")

        return torch.from_numpy(np.array(image))

    def _process_text(self, data_dict: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """Process text fields and return tokenized input/target.

        Handles multiple caption formats:
        1. Dict with caption variants: {'qwen2p5_7b_short': '...', 'qwen2p5_7b_medium': '...', ...}
        2. Nested dict: {'caption': {'qwen2p5_7b_short': '...', ...}} or {'captions': {...}}
        3. Simple string or bytes

        Uses self.caption_variant to select which variant:
        - Specific variant name (e.g., "qwen2p5_7b_short") uses that variant
        - List of variants (e.g., ["qwen2p5_7b_short", "qwen2p5_7b_medium"]) randomly samples one
        - "random" randomly selects from all available variants

        Different dataset types have different caption formats:
        - nonsensitive (webdataset_image_v5): structured short/medium/long
          caption variants
        - nonsensitive_full_images (webdataset_edify_image_v3): provider-
          specific full-caption variants
        - nonsensitive_sft_images: caption field
        """
        import json

        # Known caption variant keys by dataset type.
        # nonsensitive: webdataset_image_v5
        QWEN_VARIANTS = ["qwen2p5_7b_short", "qwen2p5_7b_medium", "qwen2p5_7b_long"]
        # nonsensitive_full_images: full-caption image datasets
        FULL_VARIANTS = ["kosmos_2", "vfc", "llava"]
        # Legacy caption v2 format
        CAPTION_V2_VARIANTS = ["caption_short", "caption_medium", "caption_long"]
        ALL_VARIANTS = QWEN_VARIANTS + FULL_VARIANTS + CAPTION_V2_VARIANTS

        def extract_caption_text(text_data: Any, variant: str | list[str]) -> str | None:
            """Extract caption text from various formats using the specified variant.

            Args:
                text_data: The caption data (dict, string, or bytes)
                variant: Which variant to use. Can be:
                    - "random": randomly select from all available variants
                    - A specific variant name (e.g., "qwen2p5_7b_short")
                    - A list of variant names to randomly sample from
            """
            if text_data is None:
                return None

            # Handle bytes
            if isinstance(text_data, bytes):
                text_data = text_data.decode("utf-8")

            # Handle dict format
            if isinstance(text_data, dict):
                # Check for nested 'caption' or 'captions' key first
                inner_data = text_data
                if "caption" in text_data and isinstance(text_data["caption"], dict):
                    inner_data = text_data["caption"]
                elif "captions" in text_data and isinstance(text_data["captions"], dict):
                    inner_data = text_data["captions"]

                # Now extract from inner_data based on variant setting
                if isinstance(inner_data, dict):
                    if variant == "random":
                        # Find available variants from ALL_VARIANTS and randomly select
                        available = [k for k in ALL_VARIANTS if k in inner_data and inner_data[k]]
                        if available:
                            selected = np.random.choice(available)
                            return inner_data[selected]
                    elif isinstance(variant, list):
                        # Find available variants from the provided list and randomly select
                        available = [k for k in variant if k in inner_data and inner_data[k]]
                        if available:
                            selected = np.random.choice(available)
                            return inner_data[selected]
                    else:
                        # Use specific variant if available
                        if variant in inner_data and inner_data[variant]:
                            return inner_data[variant]

                    # Fallback: try common keys
                    for key in ["text", "prompt", "description", "caption"]:
                        if key in inner_data and isinstance(inner_data[key], str) and inner_data[key]:
                            return inner_data[key]

                    # Last resort: return first non-empty string value
                    for v in inner_data.values():
                        if isinstance(v, str) and v:
                            return v

                elif isinstance(inner_data, str) and inner_data:
                    return inner_data

                return None

            # Handle string format
            if isinstance(text_data, str):
                # Try to parse as JSON
                try:
                    parsed = json.loads(text_data)
                    if isinstance(parsed, list) and parsed:
                        return str(parsed[0])
                    elif isinstance(parsed, str):
                        return parsed
                    elif isinstance(parsed, dict):
                        return extract_caption_text(parsed, variant)
                except json.JSONDecodeError:
                    pass
                return text_data if text_data else None

            return None

        # Find valid text fields
        valid_field_idx = []
        for idx, field in enumerate(self.text_field):
            if field in data_dict:
                caption = extract_caption_text(data_dict[field], self.caption_variant)
                if caption and len(caption) > 0:
                    valid_field_idx.append(idx)

        if len(valid_field_idx) == 0:
            raise ValueError(
                f"All text fields are empty. Available keys: {list(data_dict.keys())}, "
                f"text_field: {self.text_field}, caption_variant: {self.caption_variant}"
            )

        # Sample from valid fields based on text_field_rate
        valid_text_field = [self.text_field[idx] for idx in valid_field_idx]
        valid_rates = self.normalized_rates[np.array(valid_field_idx)]
        valid_rates = valid_rates / valid_rates.sum()

        chosen_field = np.random.choice(valid_text_field, p=valid_rates)

        # Get and extract caption text
        caption_text = extract_caption_text(data_dict[chosen_field], self.caption_variant)
        if caption_text is None:
            raise ValueError(f"Failed to extract caption from field {chosen_field}")

        # Tokenize
        encoded_input = self.tokenizer(caption_text)[0]
        encoded_target = encoded_input.clone()

        # Pad/truncate to context length
        if len(encoded_input) > self.text_context_length:
            encoded_input = encoded_input[: self.text_context_length]
            encoded_target = encoded_target[: self.text_context_length]
        elif len(encoded_input) < self.text_context_length:
            pad_len = self.text_context_length - len(encoded_input)
            encoded_input = torch.nn.functional.pad(encoded_input, (0, pad_len), value=self.tokenizer.pad_token_id)
            encoded_target = torch.nn.functional.pad(encoded_target, (0, pad_len), value=self.tokenizer.pad_token_id)

        return encoded_input, encoded_target

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any]:
        """Process image-text pair to sparse tensor format.

        Args:
            data_dict: Dictionary containing image and text data

        Returns:
            Updated dictionary with feats, coords, text_inputs, text_targets
        """
        image_key = self.input_keys[0]
        if image_key in data_dict:
            image_data = data_dict[image_key]
        elif "media" in data_dict:
            image_data = data_dict["media"]
        elif "images" in data_dict:
            image_data = data_dict["images"]
        else:
            raise KeyError(
                f"Could not find image data. Tried keys: {image_key}, 'media', 'images'. Available: {list(data_dict.keys())}"
            )

        # Load image
        image = self._load_image(image_data)

        # Optional horizontal flip
        if self.horizontal_flip and np.random.random() < self.horizontal_flip_prob:
            image = torch.flip(image, dims=[1])

        # Convert to sparse format
        feats, coords = process_image(
            image,
            patch_size=self.patch_size,
            min_resolution=self.min_resolution,
            max_resolution=self.max_resolution,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
            square_image_length=self.square_image_length,
            size_factor=self.size_factor,
            random_crop=self.random_crop,
            patch_sample_ratio=self.patch_sample_ratio,
            padding_type=self.padding_type,
            temporal_padding_to=self.temporal_padding_to,
            random_resolution=self.random_resolution,
            downsample_strategy=self.downsample_strategy,
        )

        # Validate
        if coords.numel() == 0 or feats.numel() == 0:
            raise ValueError("Generated empty coordinates or features tensor")

        if self.max_seq_len is not None and coords.shape[0] > self.max_seq_len:
            return None

        # Process text
        text_inputs, text_targets = self._process_text(data_dict)

        # Update data dict with output tensors
        data_dict["feats"] = feats
        data_dict["coords"] = coords
        data_dict["text_inputs"] = text_inputs
        data_dict["text_targets"] = text_targets

        # Remove original keys to avoid collate issues with PIL images and pickle dicts
        for key in self.input_keys:
            if key in data_dict:
                del data_dict[key]

        return data_dict


class SparseVideoAugmentor(Augmentor):
    """Augmentor that converts videos to sparse tensor format.

    Similar to SparseImageAugmentor but handles video input with
    temporal dimension. Supports random frame count and stride selection
    for varied temporal sampling.

    Args:
        input_keys: List of input keys [video_key]
        output_keys: Output keys (default: ["feats", "coords"])
        patch_size: Tuple of (Pt, Ph, Pw) for temporal and spatial patch sizes
        min_resolution: Minimum (H, W) resolution
        max_resolution: Maximum (H, W) resolution
        size_factor: Factor to make dimensions divisible by
        temporal_padding_to: Minimum temporal dimension
        padding_type: "zero" or "repeat" for temporal padding
        random_crop: Whether to randomly crop
        random_resolution: Whether to randomly sample resolution
        patch_sample_ratio: Ratio of patches to sample
        max_seq_len: Maximum sequence length
        num_frames: Number of frames to sample (used if random_frame is None)
        random_frame: List of possible frame counts to randomly sample from
            (e.g., [4, 8, 12, 16, 20, 24, 32]). If None, uses num_frames.
        random_stride: List of possible strides between frames
            (e.g., [4, 5, 6, 7, 8, 9, 10, 11, 12]). If None, uses linear sampling.
        min_stride: Minimum stride between frames
        overlap_sampling_probability: Probability of sampling a contiguous window from
            a deployment-style overlapping start grid instead of the random stride sampler.
        overlap_window_frames: Candidate contiguous window lengths for overlap sampling.
        overlap_step_frames: Start-step sizes paired with overlap_window_frames.
        horizontal_flip: Whether to apply random horizontal flip
        horizontal_flip_prob: Probability of horizontal flip
        downsample_strategy: Spatial downsampling strategy passed to process_image()
        source_chunk_num_frames: Optional tokenizer-local source chunk size
        fallback_source_chunk_num_frames: Optional fallback source chunk size
        fallback_min_pixels: Optional fallback area lower bound
        fallback_max_pixels: Optional fallback area upper bound
        fallback_probability: Probability of taking the hidden fallback path
        video_decoder_name: Shared imaginaire decoder selected in dataset_provider
    """

    def __init__(
        self,
        input_keys: list[str],
        output_keys: list[str] | None = None,
        patch_size: tuple[int, int, int] = (4, 16, 16),
        min_resolution: tuple[int, int] = (64, 64),
        max_resolution: tuple[int, int] = (512, 512),
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        size_factor: int = 16,
        temporal_padding_to: int = 4,
        padding_type: str = "zero",
        random_crop: bool = True,
        random_resolution: bool = True,
        patch_sample_ratio: float | list[float] = 1.0,
        max_seq_len: int | None = None,
        num_frames: int = 17,
        random_frame: list[int] | None = None,
        random_stride: list[int] | None = None,
        min_stride: int = 0,
        overlap_sampling_probability: float = 0.0,
        overlap_window_frames: list[int] | None = None,
        overlap_step_frames: list[int] | None = None,
        horizontal_flip: bool = False,
        horizontal_flip_prob: float = 0.5,
        downsample_strategy: str = "single_pass",
        source_chunk_num_frames: int | None = None,
        fallback_source_chunk_num_frames: int | None = None,
        fallback_min_pixels: int | None = None,
        fallback_max_pixels: int | None = None,
        fallback_probability: float = 0.0,
        video_decoder_name: str = "video_decoder_basic",
        stateless_sample_rng_seed: int | None = None,
    ) -> None:
        output_keys = output_keys or ["feats", "coords"]
        super().__init__(input_keys, output_keys)

        self.patch_size = patch_size
        self.min_resolution = min_resolution
        self.max_resolution = max_resolution
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.size_factor = size_factor
        self.temporal_padding_to = temporal_padding_to
        self.padding_type = padding_type
        self.random_crop = random_crop
        self.random_resolution = random_resolution
        self.patch_sample_ratio = patch_sample_ratio
        self.max_seq_len = max_seq_len
        self.num_frames = num_frames
        self.random_frame = random_frame
        self.random_stride = random_stride
        self.min_stride = min_stride
        self.overlap_sampling_probability = overlap_sampling_probability
        self.overlap_window_frames = overlap_window_frames
        self.overlap_step_frames = overlap_step_frames
        self.horizontal_flip = horizontal_flip
        self.horizontal_flip_prob = horizontal_flip_prob
        self.downsample_strategy = downsample_strategy
        self.source_chunk_num_frames = source_chunk_num_frames
        self.fallback_source_chunk_num_frames = fallback_source_chunk_num_frames
        self.fallback_min_pixels = fallback_min_pixels
        self.fallback_max_pixels = fallback_max_pixels
        self.fallback_probability = fallback_probability
        self.video_decoder_name = video_decoder_name
        self.stateless_sample_rng_seed = _validate_stateless_sample_rng_seed(stateless_sample_rng_seed)
        self._validate_overlap_sampling_config()

    def _validate_overlap_sampling_config(self) -> None:
        """Validate optional deployment-style overlapping window sampling settings."""
        if not 0.0 <= self.overlap_sampling_probability <= 1.0:
            raise ValueError(
                f"overlap_sampling_probability must be in [0, 1], got {self.overlap_sampling_probability}."
            )
        if self.overlap_window_frames is None and self.overlap_step_frames is None:
            if self.overlap_sampling_probability > 0.0:
                raise ValueError("overlap_sampling_probability requires overlap_window_frames and overlap_step_frames.")
            return
        if self.overlap_window_frames is None or self.overlap_step_frames is None:
            raise ValueError("overlap_window_frames and overlap_step_frames must be provided together.")
        if len(self.overlap_window_frames) != len(self.overlap_step_frames):
            raise ValueError(
                "overlap_window_frames and overlap_step_frames must have matching lengths; "
                f"got {len(self.overlap_window_frames)} and {len(self.overlap_step_frames)}."
            )
        if self.overlap_sampling_probability > 0.0 and not self.overlap_window_frames:
            raise ValueError("overlap_window_frames and overlap_step_frames must not be empty when overlap is enabled.")
        for window_frames, step_frames in zip(self.overlap_window_frames, self.overlap_step_frames):
            if window_frames <= 0:
                raise ValueError(f"overlap_window_frames must be positive, got {window_frames}.")
            if step_frames <= 0:
                raise ValueError(f"overlap_step_frames must be positive, got {step_frames}.")
            if step_frames > window_frames:
                raise ValueError(
                    f"overlap_step_frames must not exceed overlap_window_frames, got {step_frames}>{window_frames}."
                )

    def _sample_overlap_frame_indices(self, total_frames: int, is_training: bool) -> list[int] | None:
        """Sample one contiguous window from an overlapping deployment-style start grid."""
        if (
            not is_training
            or self.overlap_sampling_probability <= 0.0
            or self.overlap_window_frames is None
            or self.overlap_step_frames is None
        ):
            return None
        if random.random() >= self.overlap_sampling_probability:
            return None

        frame_budget = min(total_frames, self.num_frames)
        eligible_pairs = [
            (window_frames, step_frames)
            for window_frames, step_frames in zip(self.overlap_window_frames, self.overlap_step_frames)
            if window_frames <= frame_budget
        ]
        if not eligible_pairs:
            return None

        window_frames, step_frames = random.choice(eligible_pairs)
        last_start = total_frames - window_frames
        if last_start <= 0:
            start_idx = 0
        else:
            start_candidates = list(range(0, last_start + 1, step_frames))
            if start_candidates[-1] != last_start:
                start_candidates.append(last_start)
            start_idx = random.choice(start_candidates)
        return list(range(start_idx, start_idx + window_frames))

    def _sample_frame_indices(self, total_frames: int, is_training: bool = True) -> list[int]:
        """Sample frame indices based on random_frame and random_stride settings.

        Frame selection logic:
        1. Filter random_frame to only include values <= total_frames
        2. Randomly select target frame count from filtered list
        3. Apply random stride sampling

        Args:
            total_frames: Total number of frames in the video
            is_training: Whether in training mode (enables random sampling)

        Returns:
            List of frame indices to sample
        """
        overlap_indices = self._sample_overlap_frame_indices(total_frames, is_training)
        if overlap_indices is not None:
            return overlap_indices

        # Determine target frame count
        if self.random_frame is not None and is_training:
            # Filter to only include frame counts that fit in the video
            eligible_frames = [f for f in self.random_frame if f <= total_frames]
            if eligible_frames:
                target_frames = random.choice(eligible_frames)
            else:
                # No eligible configured count - fall back to the current bounded frame budget.
                target_frames = min(self.num_frames, total_frames)
        else:
            target_frames = self.num_frames

        # Determine stride
        if self.random_stride is not None and is_training:
            stride = random.choice(self.random_stride)
            stride = max(stride, self.min_stride) if self.min_stride > 0 else stride

            # Calculate span needed: (target_frames - 1) * stride + 1
            span_needed = (target_frames - 1) * stride + 1

            if span_needed <= total_frames:
                # Can fit the requested span - random start position
                start_idx = random.randint(0, total_frames - span_needed)
                frame_indices = list(range(start_idx, start_idx + span_needed, stride))
            else:
                # Video too short - fallback to linear sampling
                frame_indices = np.linspace(0, total_frames - 1, min(target_frames, total_frames), dtype=int).tolist()
        else:
            # Linear sampling (original behavior)
            if total_frames > target_frames:
                frame_indices = np.linspace(0, total_frames - 1, target_frames, dtype=int).tolist()
            else:
                frame_indices = list(range(total_frames))

        # Ensure we don't exceed num_frames
        if len(frame_indices) > self.num_frames:
            frame_indices = frame_indices[: self.num_frames]

        return frame_indices

    def _resolve_effective_spatial_shape(
        self,
        height: int,
        width: int,
        min_resolution: tuple[int, int],
        max_resolution: tuple[int, int],
        min_pixels: int | None,
        max_pixels: int | None,
    ) -> tuple[int, int]:
        """Resolve the largest spatial shape that one train window may use for token budgeting."""
        current_pixels = max(height * width, 1)

        if min_pixels is not None and max_pixels is not None:
            if current_pixels < min_pixels:
                target_pixels = float(min_pixels)
            elif current_pixels > max_pixels:
                target_pixels = float(max_pixels)
            else:
                target_pixels = float(current_pixels)
            scale_factor = float(np.sqrt(target_pixels / current_pixels))
            resize_height = max(int(round(height * scale_factor)), self.size_factor)
            resize_width = max(int(round(width * scale_factor)), self.size_factor)
            if current_pixels < min_pixels:
                resize_height = max(int(np.ceil(resize_height / self.size_factor) * self.size_factor), self.size_factor)
                resize_width = max(int(np.ceil(resize_width / self.size_factor) * self.size_factor), self.size_factor)
            else:
                resize_height = max(resize_height // self.size_factor * self.size_factor, self.size_factor)
                resize_width = max(resize_width // self.size_factor * self.size_factor, self.size_factor)
            return resize_height, resize_width

        effective_height = min(height, max_resolution[0])
        effective_width = min(width, max_resolution[1])
        effective_height = max(effective_height, min_resolution[0]) // self.size_factor * self.size_factor
        effective_width = max(effective_width, min_resolution[1]) // self.size_factor * self.size_factor
        return max(effective_height, self.size_factor), max(effective_width, self.size_factor)

    def _get_token_budget_capped_num_frames(
        self,
        height: int,
        width: int,
        total_frames: int,
        min_resolution: tuple[int, int],
        max_resolution: tuple[int, int],
        min_pixels: int | None,
        max_pixels: int | None,
    ) -> int:
        """Return the largest frame count that can fit within ``max_seq_len``."""
        if self.max_seq_len is None:
            return total_frames

        pt, ph, pw = self.patch_size
        effective_height, effective_width = self._resolve_effective_spatial_shape(
            height=height,
            width=width,
            min_resolution=min_resolution,
            max_resolution=max_resolution,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        spatial_tokens = max((effective_height // ph) * (effective_width // pw), 1)
        max_temporal_blocks = self.max_seq_len // spatial_tokens
        max_frames = max_temporal_blocks * pt
        max_frames = min(max_frames, total_frames)
        return max_frames

    def _extract_source_name(self, data_dict: dict[str, Any]) -> str:
        """Resolve tokenizer video source name from WebDataset metadata when available."""
        url_info = data_dict.get("__url__")
        meta = getattr(url_info, "meta", None)
        source_name = getattr(meta, "source", "")
        return str(source_name) if source_name is not None else ""

    def _source_uses_all_chunks(self, source_name: str) -> bool:
        """Return whether one source should sample from all source chunks."""
        return any(source_name.startswith(prefix) for prefix in _ALL_CHUNK_SOURCE_PREFIXES)

    def _resolve_sampling_profile(
        self,
    ) -> tuple[int | None, tuple[int, int], tuple[int, int], int | None, int | None]:
        """Resolve the active chunk and resize policy for one sample."""
        use_fallback = (
            self.fallback_source_chunk_num_frames is not None
            and self.fallback_probability > 0.0
            and random.random() < self.fallback_probability
        )
        if use_fallback:
            return (
                self.fallback_source_chunk_num_frames,
                self.min_resolution,
                self.max_resolution,
                self.fallback_min_pixels,
                self.fallback_max_pixels,
            )
        return (
            self.source_chunk_num_frames,
            self.min_resolution,
            self.max_resolution,
            self.min_pixels,
            self.max_pixels,
        )

    def _build_chunk_ranges(self, total_frames: int, chunk_frames: int) -> list[tuple[int, int]]:
        """Build sequential source-chunk windows for one decoded video."""
        if chunk_frames <= 0 or total_frames <= chunk_frames:
            return [(0, total_frames)]

        chunk_ranges = [
            (chunk_start, min(chunk_start + chunk_frames, total_frames))
            for chunk_start in range(0, total_frames - chunk_frames + 1, chunk_frames)
        ]
        last_chunk_end = chunk_ranges[-1][1] if chunk_ranges else 0
        remainder_frames = total_frames - last_chunk_end
        min_tail_frames = min(self.random_frame) if self.random_frame is not None else self.patch_size[0]
        if remainder_frames >= max(chunk_frames // 2, min_tail_frames):
            chunk_ranges.append((last_chunk_end, total_frames))
        return chunk_ranges or [(0, total_frames)]

    def _select_chunk_range(
        self,
        total_frames: int,
        chunk_frames: int | None,
        source_name: str,
    ) -> tuple[int, int]:
        """Select the active source chunk for one training sample."""
        if chunk_frames is None:
            return 0, total_frames

        chunk_ranges = self._build_chunk_ranges(total_frames=total_frames, chunk_frames=chunk_frames)
        if not self._source_uses_all_chunks(source_name):
            return chunk_ranges[0]
        return random.choice(chunk_ranges)

    def _decode_video_bytes(
        self,
        video_bytes: bytes,
        data_dict: dict[str, Any],
    ) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int], int | None, int | None]:
        """Decode one raw video sample and apply tokenizer-local chunk routing."""
        metadata = probe_video(video_bytes, num_threads=4, include_dimensions=True)
        total_frames = metadata.num_frames
        if total_frames < self.patch_size[0]:
            raise ValueError(f"Video has too few frames for patch size {self.patch_size[0]}: {total_frames}")

        sample_profile = self._resolve_sampling_profile()
        chunk_frames, min_resolution, max_resolution, min_pixels, max_pixels = sample_profile
        source_name = self._extract_source_name(data_dict)
        chunk_start, chunk_end = self._select_chunk_range(
            total_frames=total_frames,
            chunk_frames=chunk_frames,
            source_name=source_name,
        )
        chunk_total_frames = chunk_end - chunk_start

        height, width = metadata.height, metadata.width
        if height is None or width is None:
            raise ValueError("Video metadata missing dimensions.")
        max_budget_frames = self._get_token_budget_capped_num_frames(
            height=height,
            width=width,
            total_frames=chunk_total_frames,
            min_resolution=min_resolution,
            max_resolution=max_resolution,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        if max_budget_frames < self.patch_size[0]:
            raise ValueError("Video clip does not fit within the sparse token budget.")

        original_random_frame = self.random_frame
        original_num_frames = self.num_frames
        try:
            if self.random_frame is not None:
                self.random_frame = [frames for frames in self.random_frame if frames <= max_budget_frames]
            self.num_frames = min(self.num_frames, max_budget_frames)
            frame_indices = self._sample_frame_indices(chunk_total_frames, is_training=self.random_crop)
        finally:
            self.random_frame = original_random_frame
            self.num_frames = original_num_frames

        frame_indices = [chunk_start + frame_index for frame_index in frame_indices]
        video_frames, _ = decode_frames_nhwc_uint8(video_bytes, frame_indices, num_threads=4)  # [T,H,W,C]
        video = torch.from_numpy(video_frames)  # [T,H,W,C]
        return video, min_resolution, max_resolution, min_pixels, max_pixels

    def _process(self, data_dict: dict[str, Any]) -> dict[str, Any]:
        """Process video to sparse tensor format.

        Args:
            data_dict: Dictionary containing video data

        Returns:
            Updated dictionary with 'feats' and 'coords' tensors
        """
        video_key = self.input_keys[0]
        if video_key in data_dict:
            video = data_dict[video_key]
        elif "media" in data_dict:
            video = data_dict["media"]
        elif "videos" in data_dict:
            video = data_dict["videos"]
        else:
            raise KeyError(
                f"Could not find video data. Tried keys: {video_key}, 'media', 'videos'. Available: {list(data_dict.keys())}"
            )

        effective_min_resolution = self.min_resolution
        effective_max_resolution = self.max_resolution
        effective_min_pixels = self.min_pixels
        effective_max_pixels = self.max_pixels

        # Handle dict output from imaginaire video decoders.
        if isinstance(video, dict):
            video = video.get("video", video.get("media", None))
            if video is None:
                raise KeyError(
                    f"Video dict does not contain 'video' or 'media' key. Keys: {list(data_dict[video_key].keys())}"
                )

        used_raw_video_bytes = isinstance(video, (bytes, bytearray))
        if used_raw_video_bytes:
            (
                video,
                effective_min_resolution,
                effective_max_resolution,
                effective_min_pixels,
                effective_max_pixels,
            ) = self._decode_video_bytes(bytes(video), data_dict)

        # Ensure tensor format: (T, H, W, C)
        if isinstance(video, np.ndarray):
            video = torch.from_numpy(video)  # [T,H,W,C] or [C,T,H,W] or [T,C,H,W]

        # Handle different tensor formats
        if video.dim() == 4:
            if video.shape[-1] == 3:  # (T, H, W, C)
                pass
            elif video.shape[0] == 3:  # (C, T, H, W) - from video_decoder_basic
                video = video.permute(1, 2, 3, 0)  # [T,H,W,C]
            elif video.shape[1] == 3:  # (T, C, H, W)
                video = video.permute(0, 2, 3, 1)  # [T,H,W,C]

        # Tensor-decoded inputs still use the legacy in-memory frame sampling path.
        if not used_raw_video_bytes and not isinstance(video, torch.Tensor):
            raise ValueError(f"Unsupported decoded video type: {type(video)}")
        if not used_raw_video_bytes:
            total_frames = video.shape[0]
            max_budget_frames = self._get_token_budget_capped_num_frames(
                height=int(video.shape[1]),
                width=int(video.shape[2]),
                total_frames=total_frames,
                min_resolution=effective_min_resolution,
                max_resolution=effective_max_resolution,
                min_pixels=effective_min_pixels,
                max_pixels=effective_max_pixels,
            )
            if max_budget_frames < self.patch_size[0]:
                return None

            original_random_frame = self.random_frame
            original_num_frames = self.num_frames
            try:
                if self.random_frame is not None:
                    self.random_frame = [frames for frames in self.random_frame if frames <= max_budget_frames]
                self.num_frames = min(self.num_frames, max_budget_frames)
                frame_indices = self._sample_frame_indices(total_frames, is_training=self.random_crop)
            finally:
                self.random_frame = original_random_frame
                self.num_frames = original_num_frames
            video = video[frame_indices]  # [T,H,W,C]

        # Optional horizontal flip
        if self.horizontal_flip and np.random.random() < self.horizontal_flip_prob:
            video = torch.flip(video, dims=[2])  # [T,H,W,C]

        # Convert to sparse format
        feats, coords = process_image(
            video,
            patch_size=self.patch_size,
            min_resolution=effective_min_resolution,
            max_resolution=effective_max_resolution,
            min_pixels=effective_min_pixels,
            max_pixels=effective_max_pixels,
            square_image_length=None,
            size_factor=self.size_factor,
            random_crop=self.random_crop,
            random_time=0,
            patch_sample_ratio=self.patch_sample_ratio,
            padding_type=self.padding_type,
            temporal_padding_to=self.temporal_padding_to,
            random_resolution=self.random_resolution,
            downsample_strategy=self.downsample_strategy,
        )

        # Validate
        if coords.numel() == 0 or feats.numel() == 0:
            raise ValueError("Generated empty coordinates or features tensor")

        if self.max_seq_len is not None and coords.shape[0] > self.max_seq_len:
            return None

        # Update data dict with output tensors
        data_dict["feats"] = feats
        data_dict["coords"] = coords

        # Remove original keys to avoid collate issues
        for key in self.input_keys:
            if key in data_dict:
                del data_dict[key]

        return data_dict

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any]:
        """Process one video under optional replayable reconstruction RNG state."""
        with _stateless_sample_rng(
            data_dict,
            base_seed=self.stateless_sample_rng_seed,
            domain="video-reconstruction-v1",
        ):
            return self._process(data_dict)


# =============================================================================
# Augmentation provider functions
# =============================================================================


def sparse_image_train_augmentations(
    input_keys: list[str],
    patch_size: tuple[int, int, int] = (1, 16, 16),
    min_resolution: tuple[int, int] = (64, 64),
    max_resolution: tuple[int, int] = (512, 512),
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    size_factor: int = 16,
    temporal_padding_to: int = 1,
    random_resolution: bool = True,
    horizontal_flip: bool = False,
    patch_sample_ratio: float | list[float] = 1.0,
    max_seq_len: int = 32768,
    downsample_strategy: str = "single_pass",
    stateless_sample_rng_seed: int | None = None,
    media_image_key_by_source_prefix: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Get augmentations for sparse image training.

    Args:
        input_keys: Input keys for image data (e.g., ["images"])
        patch_size: Patch size (Pt, Ph, Pw)
        min_resolution: Minimum resolution
        max_resolution: Maximum resolution
        size_factor: Size factor for dimension alignment
        temporal_padding_to: Minimum temporal dimension (4 for video S1)
        random_resolution: Whether to sample random resolution
        horizontal_flip: Whether to apply horizontal flip
        patch_sample_ratio: Ratio of patches to sample. Default 1.0 (no sampling).
        max_seq_len: Maximum sequence length. Default 32768.
        downsample_strategy: Spatial downsampling strategy for resize operations.
        media_image_key_by_source_prefix: Optional source-prefix routing for
            selecting an explicit Eagle media image key.

    Returns:
        Dictionary of augmentation LazyCall objects
    """
    return {
        "to_sparse": LazyCall(SparseImageAugmentor)(
            input_keys=input_keys,
            patch_size=patch_size,
            min_resolution=min_resolution,
            max_resolution=max_resolution,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            size_factor=size_factor,
            temporal_padding_to=temporal_padding_to,
            random_crop=True,
            random_resolution=random_resolution,
            horizontal_flip=horizontal_flip,
            patch_sample_ratio=patch_sample_ratio,
            max_seq_len=max_seq_len,
            downsample_strategy=downsample_strategy,
            stateless_sample_rng_seed=stateless_sample_rng_seed,
            media_image_key_by_source_prefix=media_image_key_by_source_prefix,
        ),
    }


def sparse_image_val_augmentations(
    input_keys: list[str],
    patch_size: tuple[int, int, int] = (1, 16, 16),
    min_resolution: tuple[int, int] = (64, 64),
    max_resolution: tuple[int, int] = (512, 512),
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    size_factor: int = 16,
    temporal_padding_to: int = 1,
    downsample_strategy: str = "single_pass",
) -> dict[str, Any]:
    """Get augmentations for sparse image validation.

    No random crop, no random resolution, no horizontal flip.
    """
    return {
        "to_sparse": LazyCall(SparseImageAugmentor)(
            input_keys=input_keys,
            patch_size=patch_size,
            min_resolution=min_resolution,
            max_resolution=max_resolution,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            size_factor=size_factor,
            temporal_padding_to=temporal_padding_to,
            random_crop=False,
            random_resolution=False,
            horizontal_flip=False,
            downsample_strategy=downsample_strategy,
        ),
    }


def sparse_image_text_train_augmentations(
    input_keys: list[str],
    patch_size: tuple[int, int, int] = (1, 16, 16),
    min_resolution: tuple[int, int] = (64, 64),
    max_resolution: tuple[int, int] = (512, 512),
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    size_factor: int = 16,
    temporal_padding_to: int = 1,
    text_field: list[str] | None = None,
    text_field_rate: list[float] | None = None,
    text_context_length: int = 64,
    tokenizer_name: str = "siglip2",
    caption_variant: str | list[str] = "random",
    horizontal_flip: bool = False,
    patch_sample_ratio: float | list[float] = [1.0, 1.0],
    max_seq_len: int = 32768,
    downsample_strategy: str = "single_pass",
) -> dict[str, Any]:
    """Get augmentations for sparse image-text training.

    Args:
        temporal_padding_to: Minimum temporal dimension (4 for video S1)
        caption_variant: Which caption variant to use. Options:
            - "random": randomly select from all available variants (qwen2p5_7b_short/medium/long)
            - Specific variant name (e.g., "qwen2p5_7b_short", "qwen2p5_7b_medium", "qwen2p5_7b_long")
            - List of variant names to randomly sample from (e.g., ["qwen2p5_7b_short", "qwen2p5_7b_medium"])
        patch_sample_ratio: Ratio of patches to sample [min, max]. Default [1.0, 1.0] (no sampling).
        max_seq_len: Maximum sequence length. Default 32768.
        downsample_strategy: Spatial downsampling strategy for resize operations.
    """
    return {
        "to_sparse": LazyCall(SparseImageTextAugmentor)(
            input_keys=input_keys,
            patch_size=patch_size,
            min_resolution=min_resolution,
            max_resolution=max_resolution,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            size_factor=size_factor,
            temporal_padding_to=temporal_padding_to,
            random_crop=True,
            random_resolution=True,
            patch_sample_ratio=patch_sample_ratio,
            max_seq_len=max_seq_len,
            text_field=text_field,
            text_field_rate=text_field_rate,
            text_context_length=text_context_length,
            tokenizer_name=tokenizer_name,
            caption_variant=caption_variant,
            horizontal_flip=horizontal_flip,
            downsample_strategy=downsample_strategy,
        ),
    }


def replayable_image_caption_process_fn(
    patch_size: tuple[int, int, int] = (4, 16, 16),
    min_resolution: tuple[int, int] = (64, 64),
    max_resolution: tuple[int, int] = (512, 512),
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    size_factor: int = 16,
    temporal_padding_to: int = 4,
    text_field: list[str] | None = None,
    text_field_rate: list[float] | None = None,
    text_context_length: int = 2048,
    tokenizer_name: str = "qwen3",
    spatial_pool_size: int = 2,
    random_crop: bool = False,
    random_resolution: bool = False,
    horizontal_flip: bool = False,
    patch_sample_ratio: float | list[float] = [1.0, 1.0],
    max_seq_len: int | None = None,
    image_placeholder: str = "<image>",
    downsample_strategy: str = "single_pass",
    stateless_sample_rng_seed: int | None = None,
    use_distinct_media_tokens: bool = False,
    tokenizer_revision: str | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any] | None]:
    """Build direct-caption preprocessing under replayable per-sample RNG state."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        keep_aspect_ratio_image_caption_process_fn,
    )

    validated_seed = _validate_stateless_sample_rng_seed(stateless_sample_rng_seed)
    process_fn = keep_aspect_ratio_image_caption_process_fn(
        patch_size=patch_size,
        min_resolution=min_resolution,
        max_resolution=max_resolution,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        size_factor=size_factor,
        temporal_padding_to=temporal_padding_to,
        text_field=text_field,
        text_field_rate=text_field_rate,
        text_context_length=text_context_length,
        tokenizer_name=tokenizer_name,
        tokenizer_revision=tokenizer_revision,
        image_placeholder=image_placeholder,
        spatial_pool_size=spatial_pool_size,
        random_crop=random_crop,
        random_resolution=random_resolution,
        horizontal_flip=horizontal_flip,
        patch_sample_ratio=patch_sample_ratio,
        max_seq_len=max_seq_len,
        downsample_strategy=downsample_strategy,
        use_distinct_media_tokens=use_distinct_media_tokens,
    )

    def process_caption(data_dict: dict[str, Any]) -> dict[str, Any] | None:
        """Process one direct-caption row without depending on ambient worker RNG."""
        with _stateless_sample_rng(
            data_dict,
            base_seed=validated_seed,
            domain="image-caption-v1",
        ):
            return process_fn(data_dict)

    return process_caption


def sparse_image_caption_train_augmentations(
    input_keys: list[str],
    patch_size: tuple[int, int, int] = (4, 16, 16),
    min_resolution: tuple[int, int] = (64, 64),
    max_resolution: tuple[int, int] = (512, 512),
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    size_factor: int = 16,
    temporal_padding_to: int = 4,
    text_field: list[str] | None = None,
    text_field_rate: list[float] | None = None,
    text_context_length: int = 2048,
    tokenizer_name: str = "qwen3",
    spatial_pool_size: int = 2,
    random_crop: bool = False,
    random_resolution: bool = False,
    horizontal_flip: bool = False,
    patch_sample_ratio: float | list[float] = [1.0, 1.0],
    max_seq_len: int | None = None,
    image_placeholder: str = "<image>",
    downsample_strategy: str = "single_pass",
    stateless_sample_rng_seed: int | None = None,
    use_distinct_media_tokens: bool = False,
    tokenizer_revision: str | None = None,
) -> dict[str, Any]:
    """Get augmentations for sparse image-caption training (S3 text decoder).

    Uses keep_aspect_ratio_image_caption_process_fn which produces
    {feats, coords, text_inputs, text_targets, image_patch_indices}
    matching the Qwen3-VL format for next-token prediction.

    Args:
        spatial_pool_size: Spatial merge size for calculate_pooled_patch_count.
            Must match model's SpatialPatchMerger (default 2 for 2x2).
        tokenizer_name: Tokenizer for caption text (default "qwen3" for Qwen3-0.6B).
        tokenizer_revision: Exact HuggingFace tokenizer snapshot revision.
        text_context_length: Maximum caption length in tokens (default 2048).
        random_crop: Whether to crop images randomly instead of preserving the full frame.
        random_resolution: Whether to sample image resolution randomly.
        downsample_strategy: Spatial downsampling strategy for resize operations.
        stateless_sample_rng_seed: Optional base seed for replayable per-sample
            caption selection and image preprocessing.
    """
    return {
        "to_sparse": LazyCall(replayable_image_caption_process_fn)(
            patch_size=patch_size,
            min_resolution=min_resolution,
            max_resolution=max_resolution,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            size_factor=size_factor,
            temporal_padding_to=temporal_padding_to,
            text_field=text_field,
            text_field_rate=text_field_rate,
            text_context_length=text_context_length,
            tokenizer_name=tokenizer_name,
            tokenizer_revision=tokenizer_revision,
            image_placeholder=image_placeholder,
            spatial_pool_size=spatial_pool_size,
            random_crop=random_crop,
            random_resolution=random_resolution,
            horizontal_flip=horizontal_flip,
            patch_sample_ratio=patch_sample_ratio,
            max_seq_len=max_seq_len,
            downsample_strategy=downsample_strategy,
            stateless_sample_rng_seed=stateless_sample_rng_seed,
            use_distinct_media_tokens=use_distinct_media_tokens,
        ),
    }


def sparse_vlm_image_vqa_train_augmentations(
    input_keys: list[str],
    patch_size: tuple[int, int, int] = (4, 16, 16),
    min_resolution: tuple[int, int] = (64, 64),
    max_resolution: tuple[int, int] = (512, 512),
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    size_factor: int = 16,
    temporal_padding_to: int = 4,
    max_seq_len: int | None = None,
    tokenizer_name: str = "nemotron_2b",
    spatial_pool_size: int = 2,
    random_crop: bool = False,
    random_resolution: bool = False,
    horizontal_flip: bool = False,
    patch_sample_ratio: float | list[float] = [1.0, 1.0],
    texts_key: str = "texts",
    media_key: str = "media",
    random_select_conversation: bool = False,
    image_key: str = "image",
    images_key: str = "images",
    video_key: str = "video",
    videos_key: str = "videos",
    downsample_strategy: str = "single_pass",
    num_frames: int = 24,
    random_frame: list[int] | None = None,
    random_stride: list[int] | None = None,
    min_stride: int = 0,
    reject_thinking: bool = True,
    strip_thinking: bool = False,
    system_prompt: str = "You are a helpful assistant.",
    strip_original_system_prompt: bool = False,
    floating_number_format_url_patterns: tuple[str, ...] = ("3d_grounding_av",),
    floating_number_decimal_places: int = 2,
    describe_anything_url_patterns: tuple[str, ...] = ("describe-anything-dataset",),
    describe_anything_output_format: str = "random",
    multi_image_total_budget_url_patterns: tuple[str, ...] = (
        "cauldron_nlvr2",
        "cauldron_multihiertt",
        "MMDU",
        "mmdu",
        "cauldron_raven_2",
        "multi_page_ocr",
        "mgrounding",
        "refspatial_2d_choice",
        "refspatial_2d_reasoning",
    ),
    multi_image_total_max_pixels: int = 2_500_000,
    multi_image_min_pixels_per_image: int = 3136,
    multi_image_size_factor: int = 16,
    row_level_media_budget: bool = False,
    timestamp_url_patterns: tuple[str, ...] = (
        "av_reasoning_localization",
        "tl_2dvlm",
        "tl_activitynet",
        "tl_agibot_fisheye",
        "tl_yt_cctv_warehouse",
        "vcf_grounding_anet",
        "vcf_timeit_",
    ),
    timestamp_caption_url_patterns: tuple[str, ...] = ("tl_2dvlm_recaption",),
    timestamp_without_end_url_patterns: tuple[str, ...] = ("tl_nexar",),
    timestamp_subject_tracking_url_patterns: tuple[str, ...] = ("tl_plm_sav",),
    timestamp_without_augment_message_url_patterns: tuple[str, ...] = ("rl_distill_tl_0729",),
    timestamp_output_format: str = "random",
    timestamp_base_output_format: str | None = None,
    timestamp_caption_output_format: str | None = None,
    timestamp_without_end_output_format: str | None = None,
    timestamp_subject_tracking_output_format: str | None = None,
    timestamp_format: str = "random",
    timestamp_min_fps_thres: int = 2,
    timestamp_target_fps: float = 4.0,
    timestamp_max_video_token_length: int = 8192,
    timestamp_random_augmentation: bool = False,
    timestamp_frame_count_random_range: list[int] | None = None,
    timestamp_force_overlay_text: bool = True,
    timestamp_processor_name: str = "TokenizerEncoder",
    timestamp_processor_min_height_width: int = 64,
    timestamp_processor_patch_size: int = 16,
    timestamp_processor_temporal_patch_size: int = 1,
    timestamp_processor_merge_size: int = 2,
    timestamp_frame_merge_size: int = 1,
    plain_video_decode_like_vlm: bool = False,
    plain_video_target_fps: float = 4.0,
    plain_video_max_video_token_length: int = 8192,
    plain_video_random_augmentation: bool = False,
    plain_video_frame_count_random_range: list[int] | None = None,
    plain_video_processor_name: str = "TokenizerEncoder",
    plain_video_processor_min_height_width: int = 64,
    plain_video_processor_patch_size: int = 16,
    plain_video_processor_temporal_patch_size: int = 1,
    plain_video_processor_merge_size: int = 2,
    isolated_video_decode: bool = False,
    video_framewise_image_encoding: bool = False,
    use_worker_local_python_rng: bool = False,
    stateless_sample_python_rng_seed: int | None = None,
    use_distinct_media_tokens: bool = False,
    tokenizer_revision: str | None = None,
) -> dict[str, Any]:
    """Get augmentations for filtered VLM-row image-VQA training."""
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        image_vqa_process_fn,
    )
    from cosmos_framework.data.tokenizer.visual.vlm_image_vqa_adapter import (
        VLMToTokenizerImageVQAAugmentor,
    )

    del input_keys
    return {
        "vlm_to_tokenizer_vqa": LazyCall(VLMToTokenizerImageVQAAugmentor)(
            texts_key=texts_key,
            media_key=media_key,
            random_select_conversation=random_select_conversation,
            use_worker_local_python_rng=use_worker_local_python_rng,
            stateless_sample_python_rng_seed=stateless_sample_python_rng_seed,
            reject_thinking=reject_thinking,
            strip_thinking=strip_thinking,
            floating_number_format_url_patterns=floating_number_format_url_patterns,
            floating_number_decimal_places=floating_number_decimal_places,
            describe_anything_url_patterns=describe_anything_url_patterns,
            describe_anything_output_format=describe_anything_output_format,
            multi_image_total_budget_url_patterns=multi_image_total_budget_url_patterns,
            multi_image_total_max_pixels=multi_image_total_max_pixels,
            multi_image_min_pixels_per_image=multi_image_min_pixels_per_image,
            multi_image_size_factor=multi_image_size_factor,
            row_level_media_budget=row_level_media_budget,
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
            plain_video_decode_like_vlm=plain_video_decode_like_vlm,
            plain_video_target_fps=plain_video_target_fps,
            plain_video_max_video_token_length=plain_video_max_video_token_length,
            plain_video_random_augmentation=plain_video_random_augmentation,
            plain_video_frame_count_random_range=plain_video_frame_count_random_range,
            plain_video_processor_name=plain_video_processor_name,
            plain_video_processor_min_height_width=plain_video_processor_min_height_width,
            plain_video_processor_patch_size=plain_video_processor_patch_size,
            plain_video_processor_temporal_patch_size=plain_video_processor_temporal_patch_size,
            plain_video_processor_merge_size=plain_video_processor_merge_size,
            isolated_video_decode=isolated_video_decode,
        ),
        "to_sparse": LazyCall(image_vqa_process_fn)(
            patch_size=patch_size,
            min_resolution=min_resolution,
            max_resolution=max_resolution,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            size_factor=size_factor,
            temporal_padding_to=temporal_padding_to,
            random_crop=random_crop,
            random_resolution=random_resolution,
            horizontal_flip=horizontal_flip,
            patch_sample_ratio=patch_sample_ratio,
            max_seq_len=max_seq_len,
            tokenizer_name=tokenizer_name,
            tokenizer_revision=tokenizer_revision,
            spatial_pool_size=spatial_pool_size,
            image_key=image_key,
            images_key=images_key,
            video_key=video_key,
            videos_key=videos_key,
            conversation_key="conversations",
            system_prompt=system_prompt,
            strip_original_system_prompt=strip_original_system_prompt,
            downsample_strategy=downsample_strategy,
            num_frames=num_frames,
            random_frame=random_frame,
            random_stride=random_stride,
            min_stride=min_stride,
            video_framewise_image_encoding=video_framewise_image_encoding,
            use_distinct_media_tokens=use_distinct_media_tokens,
        ),
    }


def sparse_video_train_augmentations(
    input_keys: list[str],
    patch_size: tuple[int, int, int] = (4, 16, 16),
    min_resolution: tuple[int, int] = (64, 64),
    max_resolution: tuple[int, int] = (512, 512),
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    size_factor: int = 16,
    temporal_padding_to: int = 4,
    random_resolution: bool = True,
    num_frames: int = 24,
    random_frame: list[int] | None = None,
    random_stride: list[int] | None = None,
    min_stride: int = 0,
    overlap_sampling_probability: float = 0.0,
    overlap_window_frames: list[int] | None = None,
    overlap_step_frames: list[int] | None = None,
    horizontal_flip: bool = False,
    patch_sample_ratio: float | list[float] = 1.0,
    max_seq_len: int | None = None,
    downsample_strategy: str = "single_pass",
    source_chunk_num_frames: int | None = None,
    fallback_source_chunk_num_frames: int | None = None,
    fallback_min_pixels: int | None = None,
    fallback_max_pixels: int | None = None,
    fallback_probability: float = 0.0,
    video_decoder_name: str = "video_decoder_basic",
    stateless_sample_rng_seed: int | None = None,
) -> dict[str, Any]:
    """Get augmentations for sparse video training.

    Args:
        input_keys: Input keys for video data
        patch_size: Patch size (Pt, Ph, Pw)
        min_resolution: Minimum resolution
        max_resolution: Maximum resolution
        min_pixels: Optional minimum area budget for any-resolution resizing
        max_pixels: Optional maximum area budget for any-resolution resizing
        size_factor: Size factor for dimension alignment
        temporal_padding_to: Minimum temporal dimension
        random_resolution: Whether to sample random resolution within one bucket
        num_frames: Maximum number of frames to sample
        random_frame: List of frame counts to randomly sample from
            (e.g., [4, 8, 12, 16, 20, 24, 32]). If None, uses num_frames.
        random_stride: List of stride values to randomly sample from
            (e.g., [4, 5, 6, 7, 8, 9, 10, 11, 12]). If None, uses linear sampling.
        min_stride: Minimum stride between frames
        overlap_sampling_probability: Probability of using deployment-style overlapping
            contiguous windows instead of random stride sampling
        overlap_window_frames: Candidate contiguous window lengths for overlap sampling
        overlap_step_frames: Start-step sizes paired with overlap_window_frames
        horizontal_flip: Whether to apply horizontal flip
        patch_sample_ratio: Ratio of patches to sample
        max_seq_len: Maximum sequence length
        downsample_strategy: Spatial downsampling strategy for resize operations
        source_chunk_num_frames: Optional tokenizer-local source chunk length
        fallback_source_chunk_num_frames: Optional fallback source chunk length
        fallback_min_pixels: Optional fallback pixel-budget lower bound
        fallback_max_pixels: Optional fallback pixel-budget upper bound
        fallback_probability: Probability of taking the hidden fallback branch
        video_decoder_name: Shared imaginaire decoder used ahead of sparse processing
    """
    return {
        "to_sparse": LazyCall(SparseVideoAugmentor)(
            input_keys=input_keys,
            patch_size=patch_size,
            min_resolution=min_resolution,
            max_resolution=max_resolution,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            size_factor=size_factor,
            temporal_padding_to=temporal_padding_to,
            random_crop=True,
            random_resolution=random_resolution,
            num_frames=num_frames,
            random_frame=random_frame,
            random_stride=random_stride,
            min_stride=min_stride,
            overlap_sampling_probability=overlap_sampling_probability,
            overlap_window_frames=overlap_window_frames,
            overlap_step_frames=overlap_step_frames,
            horizontal_flip=horizontal_flip,
            patch_sample_ratio=patch_sample_ratio,
            max_seq_len=max_seq_len,
            downsample_strategy=downsample_strategy,
            source_chunk_num_frames=source_chunk_num_frames,
            fallback_source_chunk_num_frames=fallback_source_chunk_num_frames,
            fallback_min_pixels=fallback_min_pixels,
            fallback_max_pixels=fallback_max_pixels,
            fallback_probability=fallback_probability,
            video_decoder_name=video_decoder_name,
            stateless_sample_rng_seed=stateless_sample_rng_seed,
        ),
    }

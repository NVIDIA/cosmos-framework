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

"""Dataset provider for sparse tokenizer training.

This module provides dataset factory functions that integrate:
- Data source management (dataset definitions, wdinfo functions)
- Sparse tensor augmentors

Usage:
    from projects.cosmos3.tokenizer.uniae.datasets.dataset_provider import (
        get_sparse_image_dataset,
        get_sparse_image_text_dataset,
        get_sparse_video_dataset,
    )

    # Get dataset with sparse output
    dataset = get_sparse_image_dataset(
        dataset_name="image_text_20260115",
        object_store="s3",
        is_train=True,
    )
"""

import hashlib
import os
import re
from dataclasses import dataclass, field, replace
from typing import Any

import torch

from cosmos_framework.configs.core import LazyCall, LazyDict
from cosmos_framework.configs.core.config import ObjectStoreConfig
from cosmos_framework.data.decoders.image import pil_loader
from cosmos_framework.data.decoders.pickle import pkl_decoder
from cosmos_framework.data.decoders.video_decoder import construct_video_decoder

# Import sparse augmentors
from cosmos_framework.data.tokenizer.visual.cosmos_adapter import (
    SparseVideoAugmentor,
    sparse_image_caption_train_augmentations,
    sparse_image_text_train_augmentations,
    sparse_image_train_augmentations,
    sparse_image_val_augmentations,
    sparse_video_train_augmentations,
    sparse_vlm_image_vqa_train_augmentations,
)
from cosmos_framework.data.tokenizer.visual.dataloader_context import (
    resolve_dataloader_multiprocessing_context,
)
from cosmos_framework.data.tokenizer.visual.distributors import (
    NoReplaceShardlistBasic,
    ShardlistBasic,
    ShardlistMultiAspectRatioInfinite,
)
from cosmos_framework.data.tokenizer.visual.error_handlers import (
    skip_known_corrupt_image_decoding_errors,
    skip_known_corrupt_object_store_tar_errors,
)
from cosmos_framework.data.tokenizer.visual.recipe_dataset_provider import (
    get_tokenizer_dataset_infos_from_datacollection,
)

# Import tokenizer-specific data sources
from cosmos_framework.data.tokenizer.visual.tokenizer_data_sources import (
    create_dataset_infos_from_recipe_entries,
    get_eval_credentials,
    get_eval_dataset_path,
    get_local_eval_dataset_glob,
    get_tokenizer_image_wdinfos,
    get_tokenizer_video_wdinfos,
)
from cosmos_framework.data.tokenizer.visual.webdataset_runtime import Dataset
from cosmos_framework.data.webdataset.schema import DatasetConfig, DatasetInfo
from cosmos_framework.runtime.logging import log


def _resolve_dataloader_multiprocessing_context(num_workers: int) -> str | None:
    """Return the multiprocessing context for closure-heavy tokenizer dataloaders."""
    return resolve_dataloader_multiprocessing_context(num_workers)


_SHUFFLE_SEED_KEY_NAMESPACE = "cosmos3_tokenizer_sparse_dataset_v1"
_SHUFFLE_SEED_HASH_MODULUS = 2_147_483_647
_SHUFFLE_SEED_KEY_PATTERN = re.compile(r"^[a-z0-9_]+$")
_IMAGE_CAPTION_DEFAULT_TOKENIZER_NAME = "qwen3"
_VLM_VQA_DEFAULT_TOKENIZER_NAME = "nemotron_2b"
_QWEN3_TEXT_VOCAB_SIZE = 151_936
_NEMOTRON_2B_TEXT_VOCAB_SIZE = 131_072
_PAD_TOKEN_FALLBACK_WARNED_TOKENIZERS: set[str] = set()
_DATALOADER_GENERATOR_MAX_SEED = (1 << 63) - 1


def _validate_dataloader_generator_integer(value: int, *, label: str) -> int:
    """Return a non-boolean, non-negative int64-compatible seed component."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    if value < 0 or value > _DATALOADER_GENERATOR_MAX_SEED:
        raise ValueError(f"{label} must be between 0 and {_DATALOADER_GENERATOR_MAX_SEED}")
    return value


def _parse_dataloader_generator_env_rank(rank_text: str) -> int:
    """Parse the canonical non-negative decimal RANK environment value."""
    if re.fullmatch(r"[0-9]+", rank_text) is None:
        raise ValueError("RANK must be a non-negative decimal integer")
    return _validate_dataloader_generator_integer(int(rank_text), label="RANK")


def _resolve_dataloader_generator_global_rank() -> int:
    """Resolve global rank from initialized distributed state or fail-closed RANK."""
    env_rank_text = os.environ.get("RANK")
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        distributed_rank = _validate_dataloader_generator_integer(
            torch.distributed.get_rank(),
            label="distributed global rank",
        )
        if env_rank_text is not None and _parse_dataloader_generator_env_rank(env_rank_text) != distributed_rank:
            raise RuntimeError("Initialized distributed rank does not match RANK")
        return distributed_rank
    if env_rank_text is None:
        raise RuntimeError("Rank-stable DataLoader generator requires initialized torch.distributed or RANK")
    return _parse_dataloader_generator_env_rank(env_rank_text)


def create_rank_stable_dataloader_generator(base_seed: int | None = None) -> torch.Generator | None:
    """Create a CPU DataLoader generator deterministically seeded by global rank.

    ``None`` preserves DataLoader's existing global-generator behavior. A concrete
    seed is combined with the distributed global rank so PyTorch derives stable,
    rank-distinct worker seeds for Python, NumPy, Torch, and worker-side collation.
    """
    if base_seed is None:
        return None
    validated_base_seed = _validate_dataloader_generator_integer(base_seed, label="base_seed")
    global_rank = _resolve_dataloader_generator_global_rank()
    effective_seed = validated_base_seed + global_rank
    if effective_seed > _DATALOADER_GENERATOR_MAX_SEED:
        raise ValueError("base_seed plus global rank exceeds the supported seed range")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(effective_seed)
    return generator


def _stable_shuffle_seed_offset(shuffle_seed_key: str) -> int:
    """Convert a semantic shuffle seed key into a stable positive offset."""
    normalized_key = shuffle_seed_key.strip()
    if not normalized_key:
        raise ValueError("shuffle_seed_key must be a non-empty string when provided")
    if _SHUFFLE_SEED_KEY_PATTERN.fullmatch(normalized_key) is None:
        raise ValueError(f"shuffle_seed_key must match {_SHUFFLE_SEED_KEY_PATTERN.pattern!r}, got {shuffle_seed_key!r}")
    digest = hashlib.blake2s(
        f"{_SHUFFLE_SEED_KEY_NAMESPACE}:{normalized_key}".encode("utf-8"),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, "big") % _SHUFFLE_SEED_HASH_MODULUS + 1


def _resolve_shuffle_seed_offset(shuffle_seed_offset: int, shuffle_seed_key: str | None) -> int:
    """Resolve the numeric distributor seed offset from explicit offset or semantic key."""
    if shuffle_seed_offset < 0:
        raise ValueError(f"shuffle_seed_offset must be non-negative, got {shuffle_seed_offset}")
    if shuffle_seed_key is None:
        return shuffle_seed_offset
    if shuffle_seed_offset != 0:
        raise ValueError("Provide either shuffle_seed_key or shuffle_seed_offset, not both")
    return _stable_shuffle_seed_offset(shuffle_seed_key)


@dataclass
class SparseDatasetConfig:
    """Configuration for sparse tokenizer datasets.

    Attributes:
        patch_size: Tuple of (Pt, Ph, Pw) for patch sizes
        min_resolution: Minimum (H, W) resolution
        max_resolution: Maximum (H, W) resolution
        min_pixels: Optional minimum total pixel budget for aspect-ratio-preserving
            any-resolution resizing. When set together with ``max_pixels``, this
            takes precedence over the side-based resolution bounds.
        max_pixels: Optional maximum total pixel budget for aspect-ratio-preserving
            any-resolution resizing.
        size_factor: Factor to make dimensions divisible by
        temporal_padding_to: Minimum temporal dimension
        random_resolution: Whether to randomly sample resolution
        horizontal_flip: Whether to apply horizontal flip
        text_context_length: Maximum text token length
        tokenizer_name: Name of tokenizer for text processing
        tokenizer_revision: Exact HuggingFace snapshot revision for text processing
        tokenizer_snapshot_path: Optional private local tokenizer snapshot used by reportable evaluation
        max_seq_len: Maximum sequence length
        patch_sample_ratio: Ratio of patches to sample [min, max] or single float
        distributor_type: Type of shard distributor:
            - "basic": ShardlistBasic - allows mixed aspect ratios in same batch (default)
            - "multi_aspect_ratio": ShardlistMultiAspectRatioInfinite - single aspect ratio per worker
            - "no_replace": NoReplaceShardlistBasic - deterministic weighted epochs without replacement
        no_replace_coherent_source_groups: Whether no-replacement training
            epochs should group each global-worker URL block by datasource.
        no_replace_coherent_source_groups_per_worker: Whether each DataLoader
            worker stream should be source-coherent across ranks independently.
        no_replace_coherent_source_group_size: Optional number of ranks per
            coherent group when per-worker source grouping is enabled.
        no_replace_coherent_source_random_block_interval: Optional interval at
            which an original random global-worker URL block is retained.
        no_replace_coherent_source_alternate_group_size: Optional coherent rank
            group size applied to blocks selected by that interval.
        no_replace_source_coverage_first: Whether to promote one TAR from each
            expected source into the shortest possible worker-local epoch prefix.
        no_replace_source_coverage_expected_sources: Frozen positive-weight
            source manifest required by source-coverage-first ordering.
        no_replace_resumable_shuffle: Whether deterministic sample shuffling
            should use bounded replay windows with checkpointable cursors.
        no_replace_resumable_shuffle_dephase_workers: Whether logical workers
            should use nearby distinct bounded-window sizes and rank-aware first
            windows to avoid synchronized object-store refills while preserving
            deterministic exact resume.
        sample_shuffle_buffer_size: Number of training samples in each sample-
            shuffle window. Validation always uses a one-sample window.
        detshuffle: Whether to use deterministic WebDataset sample shuffling
            after shard expansion.
        shuffle_seed_key: Semantic key for deterministic shard/source shuffle
            seeds. Prefer this in experiment configs to decorrelate task streams
            over the same collection without hard-coding numeric seed offsets.
            Treat this as part of the recipe; changing it mid-run invalidates
            sample-order resume.
        shuffle_seed_offset: Low-level deterministic offset for shard/source
            shuffle seeds. Kept for tests and direct debugging; do not combine
            with ``shuffle_seed_key``.
        random_frame: List of frame counts for video (e.g., [4, 8, 12, 16, 20, 24, 32])
        random_stride: List of stride values for video (e.g., [4, 5, 6, 7, 8, 9, 10, 11, 12])
        min_stride: Minimum stride between video frames
        overlap_sampling_probability: Probability of sampling contiguous video windows
            from a deployment-style overlapping start grid.
        overlap_window_frames: Candidate contiguous window lengths for overlap sampling.
        overlap_step_frames: Start-step sizes paired with overlap_window_frames.
        downsample_strategy: Spatial downsampling strategy for resize operations
        video_framewise_image_encoding: Whether VQA videos should preserve the
            upstream smart-video sampling budget and encode every sampled frame
            independently through UniAE's image input layout, with one
            timestamped SigNeMo-style LLM vision block per retained frame.
        video_decoder_name: Shared imaginaire decoder name used before tokenizer-local
            sparse video processing.
        source_chunk_num_frames: Optional tokenizer-local source chunk length.
        fallback_source_chunk_num_frames: Optional fallback source chunk length used
            for hidden routing within one public task.
        fallback_min_pixels: Optional fallback pixel-budget lower bound.
        fallback_max_pixels: Optional fallback pixel-budget upper bound.
        fallback_probability: Probability of taking the hidden fallback branch.
        stateless_sample_rng_seed: Optional base seed for per-occurrence Python,
            NumPy, and Torch reconstruction augmentation RNG.
        media_image_key_by_source_prefix: Optional source-prefix routing for
            selecting one explicit image key from an Eagle-style media mapping.
            Sources without a matching prefix retain the legacy first-image
            behavior.
        use_distinct_media_tokens: Whether text-decoder inputs use separate
            image and video placeholder IDs instead of one generic visual ID.
    """

    patch_size: tuple[int, int, int] = (1, 16, 16)
    min_resolution: tuple[int, int] = (64, 64)
    max_resolution: tuple[int, int] = (512, 512)
    min_pixels: int | None = None
    max_pixels: int | None = None
    size_factor: int = 16
    temporal_padding_to: int = 1
    random_resolution: bool = True
    horizontal_flip: bool = False
    text_context_length: int = 64
    tokenizer_name: str = "siglip2"
    # Note: image_text_20260115 uses captions_qwen2p5_7b_v4, other datasets may use caption
    text_field: list[str] = field(default_factory=lambda: ["captions_qwen2p5_7b_v4"])
    text_field_rate: list[float] = field(default_factory=lambda: [1.0])
    # Caption variant: "random" or specific variant like "qwen2p5_7b_short", "qwen2p5_7b_medium", "qwen2p5_7b_long"
    caption_variant: str = "random"
    # Sequence length limit
    max_seq_len: int = 32768
    # Patch sampling ratio: single float or [min, max] range
    patch_sample_ratio: list[float] = field(default_factory=lambda: [1.0, 1.0])
    # Distributor type: "basic" or "multi_aspect_ratio"
    distributor_type: str = "basic"
    no_replace_coherent_source_groups: bool = False
    no_replace_coherent_source_groups_per_worker: bool = False
    no_replace_coherent_source_group_size: int | None = None
    no_replace_coherent_source_random_block_interval: int | None = None
    no_replace_coherent_source_alternate_group_size: int | None = None
    no_replace_source_coverage_first: bool = False
    no_replace_source_coverage_expected_sources: tuple[str, ...] = ()
    no_replace_resumable_shuffle: bool = False
    no_replace_resumable_shuffle_dephase_workers: bool = False
    sample_shuffle_buffer_size: int = 100
    detshuffle: bool = False
    shuffle_seed_key: str | None = None
    shuffle_seed_offset: int = 0
    # Spatial pool size for SpatialPatchMerger (used by caption preprocessor).
    # Must match model's spatial_pool_size. Default 1 = no pooling.
    spatial_pool_size: int = 1
    # Video-specific parameters
    num_frames: int = 24  # Maximum number of frames to sample per video clip
    random_frame: list[int] | None = None
    random_stride: list[int] | None = None
    min_stride: int = 0
    overlap_sampling_probability: float = 0.0
    overlap_window_frames: list[int] | None = None
    overlap_step_frames: list[int] | None = None
    downsample_strategy: str = "single_pass"
    video_framewise_image_encoding: bool = False
    video_decoder_name: str = "video_decoder_basic"
    source_chunk_num_frames: int | None = None
    fallback_source_chunk_num_frames: int | None = None
    fallback_min_pixels: int | None = None
    fallback_max_pixels: int | None = None
    fallback_probability: float = 0.0
    stateless_sample_rng_seed: int | None = None
    media_image_key_by_source_prefix: dict[str, str] = field(default_factory=dict)
    use_distinct_media_tokens: bool = False
    tokenizer_revision: str | None = None
    tokenizer_snapshot_path: str | None = None


def _require_tokenizer_dataset_info(
    dataset_info: list[DatasetInfo] | None,
    *,
    dataset_name: str,
    object_store: str,
    dataset_resolution_type: str,
    media_type: str,
) -> list[DatasetInfo]:
    """Return dataset infos or raise a direct tokenizer-local registry error."""
    if dataset_info is None:
        raise ValueError(
            f"Unknown tokenizer {media_type} dataset {dataset_name!r} "
            f"for object_store={object_store!r}, dataset_resolution_type={dataset_resolution_type!r}. "
            "Register it in tokenizer_data_sources.py or pass explicit DatasetInfo."
        )
    return dataset_info


def _image_input_keys() -> list[str]:
    """Return tokenizer image input keys."""
    return ["images"]


def _video_input_keys() -> list[str]:
    """Return tokenizer video input keys."""
    return ["video"]


def _construct_video_decoder(
    video_sequence_length: int,
    video_decoder_name: str = "video_decoder_basic",
) -> Any:
    """Build the tokenizer video decoder from the shared imaginaire implementation."""
    return construct_video_decoder(
        video_decoder_name=video_decoder_name,
        sequence_length=video_sequence_length,
    )


def _get_iterative_joint_dataloader_class() -> type[Any]:
    """Resolve the joint dataloader class from the shared cosmos3 implementation."""
    from cosmos_framework.datasets.generator.reasoner.joint_dataloader import IterativeJointDataLoader

    return IterativeJointDataLoader


def _collect_source_sampling_weights(dataset_info: list[Any]) -> dict[str, float] | None:
    """Collect per-source sampling weights from DatasetInfo metadata.

    Returns None if no per-source weighting is configured.
    """
    source_weights: dict[str, float] = {}

    for dset_info in dataset_info:
        source = getattr(dset_info, "source", "")
        if not isinstance(source, str) or not source:
            continue

        opts = getattr(dset_info, "opts", {}) or {}
        sampling_rate_raw = opts.get("sampling_rate", 1.0)
        try:
            sampling_rate = float(sampling_rate_raw)
        except (TypeError, ValueError):
            sampling_rate = 1.0

        if source in source_weights:
            # Keep the latest value if there is any inconsistency across shards.
            source_weights[source] = sampling_rate
        else:
            source_weights[source] = sampling_rate

    if not source_weights:
        return None

    if all(abs(weight - 1.0) < 1e-8 for weight in source_weights.values()):
        return None

    return source_weights


def _normalize_object_store_config(object_store_config: Any) -> ObjectStoreConfig:
    """Restore ObjectStoreConfig after Hydra/OmegaConf converts it to a dict."""
    if isinstance(object_store_config, ObjectStoreConfig):
        return object_store_config
    if isinstance(object_store_config, dict):
        return ObjectStoreConfig(
            enabled=bool(object_store_config.get("enabled", False)),
            credentials=str(object_store_config.get("credentials", "")),
            bucket=str(object_store_config.get("bucket", "")),
        )
    if all(hasattr(object_store_config, attr) for attr in ("enabled", "credentials", "bucket")):
        return ObjectStoreConfig(
            enabled=bool(object_store_config.enabled),
            credentials=str(object_store_config.credentials),
            bucket=str(object_store_config.bucket),
        )
    raise TypeError(f"Unsupported object_store_config type: {type(object_store_config).__name__}")


def _normalize_dataset_info_entry(dataset_info: Any) -> DatasetInfo:
    """Restore DatasetInfo after Hydra/OmegaConf converts it to a dict."""
    if isinstance(dataset_info, DatasetInfo):
        return dataset_info
    if isinstance(dataset_info, dict):
        object_store_config = dataset_info.get("object_store_config")
        if object_store_config is None:
            raise ValueError("DatasetInfo dict requires an object_store_config field")
        return DatasetInfo(
            object_store_config=_normalize_object_store_config(object_store_config),
            wdinfo=list(dataset_info.get("wdinfo", [])),
            opts=dict(dataset_info.get("opts") or {}),
            per_dataset_keys=list(dataset_info.get("per_dataset_keys") or []),
            source=str(dataset_info.get("source", "")),
        )
    if all(hasattr(dataset_info, attr) for attr in ("object_store_config", "wdinfo")):
        return DatasetInfo(
            object_store_config=_normalize_object_store_config(dataset_info.object_store_config),
            wdinfo=list(dataset_info.wdinfo),
            opts=dict(getattr(dataset_info, "opts", {}) or {}),
            per_dataset_keys=list(getattr(dataset_info, "per_dataset_keys", []) or []),
            source=str(getattr(dataset_info, "source", "")),
        )
    raise TypeError(f"Unsupported DatasetInfo type: {type(dataset_info).__name__}")


def _normalize_dataset_info(dataset_info: list[Any]) -> list[DatasetInfo]:
    """Return DatasetInfo objects for runtime code that expects attribute access.

    OmegaConf can materialize dataclass configs as dicts; the WebDataset runtime
    expects DatasetInfo/ObjectStoreConfig attributes.
    """
    return [_normalize_dataset_info_entry(entry) for entry in dataset_info]


def _resolve_vlm_vqa_sparse_config(config: SparseDatasetConfig | None) -> SparseDatasetConfig:
    """Return a VLM VQA config with a Nemotron text-tokenizer default.

    SparseDatasetConfig defaults to ``siglip2`` for tokenizer-native image/text
    paths. VLM-VQA treats that default as unspecified and remaps it to Nemotron;
    callers can set ``tokenizer_name`` explicitly to bypass this remap.
    """
    if config is None:
        return SparseDatasetConfig(tokenizer_name=_VLM_VQA_DEFAULT_TOKENIZER_NAME)

    # Read the dataclass default dynamically so this resolver stays correct if SparseDatasetConfig changes.
    dataclass_default_tokenizer = SparseDatasetConfig.__dataclass_fields__["tokenizer_name"].default
    tokenizer_name = (config.tokenizer_name or "").strip()
    if tokenizer_name in {"", dataclass_default_tokenizer}:
        return replace(config, tokenizer_name=_VLM_VQA_DEFAULT_TOKENIZER_NAME)
    return config


def _resolve_image_caption_sparse_config(config: SparseDatasetConfig | None) -> SparseDatasetConfig:
    """Return one config shared by caption preprocessing and collation."""
    if config is None:
        return SparseDatasetConfig(tokenizer_name=_IMAGE_CAPTION_DEFAULT_TOKENIZER_NAME)
    return config


def get_sparse_image_dataset(
    dataset_name: str = "image_text_20260115",
    object_store: str = "s3",
    is_train: bool = True,
    dataset_resolution_type: str = "all",
    config: SparseDatasetConfig | None = None,
    dataset_info: list[DatasetInfo] | None = None,
) -> Dataset:
    """Get sparse image dataset.

    Args:
        dataset_name: Name of the image dataset
        object_store: Object store to use ("s3", "pdx")
        is_train: Whether this is for training (affects augmentations)
        dataset_resolution_type: Resolution filtering ("all", "gt720p", "gt1080p")
        config: Sparse dataset configuration

    Returns:
        Dataset configured for sparse tokenizer training
    """
    config = config or SparseDatasetConfig()

    if dataset_info is None:
        dataset_info = get_tokenizer_image_wdinfos(
            dataset_name=dataset_name,
            object_store=object_store,
            dataset_resolution_type=dataset_resolution_type,
        )
        dataset_info = _require_tokenizer_dataset_info(
            dataset_info,
            dataset_name=dataset_name,
            object_store=object_store,
            dataset_resolution_type=dataset_resolution_type,
            media_type="image",
        )
    keys_list = _image_input_keys()  # ["images"]

    # Select augmentations based on train/val
    if is_train:
        augmentations = sparse_image_train_augmentations(
            input_keys=keys_list,
            patch_size=config.patch_size,
            min_resolution=config.min_resolution,
            max_resolution=config.max_resolution,
            min_pixels=config.min_pixels,
            max_pixels=config.max_pixels,
            size_factor=config.size_factor,
            temporal_padding_to=config.temporal_padding_to,
            random_resolution=config.random_resolution,
            horizontal_flip=config.horizontal_flip,
            patch_sample_ratio=config.patch_sample_ratio,
            max_seq_len=config.max_seq_len,
            downsample_strategy=config.downsample_strategy,
            stateless_sample_rng_seed=config.stateless_sample_rng_seed,
            media_image_key_by_source_prefix=config.media_image_key_by_source_prefix,
        )
    else:
        augmentations = sparse_image_val_augmentations(
            input_keys=keys_list,
            patch_size=config.patch_size,
            min_resolution=config.min_resolution,
            max_resolution=config.max_resolution,
            min_pixels=config.min_pixels,
            max_pixels=config.max_pixels,
            size_factor=config.size_factor,
            temporal_padding_to=config.temporal_padding_to,
            downsample_strategy=config.downsample_strategy,
        )

    return _create_sparse_dataset(
        dataset_info=dataset_info,
        keys_list=keys_list,
        augmentations=augmentations,
        is_train=is_train,
        distributor_type=config.distributor_type,
        detshuffle=config.detshuffle,
        no_replace_resumable_shuffle=config.no_replace_resumable_shuffle,
        no_replace_resumable_shuffle_dephase_workers=config.no_replace_resumable_shuffle_dephase_workers,
        sample_shuffle_buffer_size=config.sample_shuffle_buffer_size,
        shuffle_seed_key=config.shuffle_seed_key,
        shuffle_seed_offset=config.shuffle_seed_offset,
        no_replace_coherent_source_groups=config.no_replace_coherent_source_groups,
        no_replace_coherent_source_groups_per_worker=config.no_replace_coherent_source_groups_per_worker,
        no_replace_coherent_source_group_size=config.no_replace_coherent_source_group_size,
        no_replace_coherent_source_random_block_interval=config.no_replace_coherent_source_random_block_interval,
        no_replace_coherent_source_alternate_group_size=config.no_replace_coherent_source_alternate_group_size,
        no_replace_source_coverage_first=config.no_replace_source_coverage_first,
        no_replace_source_coverage_expected_sources=config.no_replace_source_coverage_expected_sources,
        no_replace_state_namespace=dataset_name,
    )


def get_sparse_image_text_dataset(
    dataset_name: str = "image_text_20260115",
    object_store: str = "s3",
    is_train: bool = True,
    dataset_resolution_type: str = "all",
    config: SparseDatasetConfig | None = None,
) -> Dataset:
    """Get sparse image-text dataset.

    Args:
        dataset_name: Name of the image dataset
        object_store: Object store to use
        is_train: Whether this is for training
        dataset_resolution_type: Resolution filtering
        config: Sparse dataset configuration

    Returns:
        Dataset configured for sparse image-text training
    """
    config = config or SparseDatasetConfig()

    # Check tokenizer registry first, then fall back to cosmos registry
    dataset_info = get_tokenizer_image_wdinfos(
        dataset_name=dataset_name,
        object_store=object_store,
        dataset_resolution_type=dataset_resolution_type,
    )
    dataset_info = _require_tokenizer_dataset_info(
        dataset_info,
        dataset_name=dataset_name,
        object_store=object_store,
        dataset_resolution_type=dataset_resolution_type,
        media_type="image-text",
    )
    # Include both image and text field keys for image-text training
    keys_list = _image_input_keys() + config.text_field  # ["images", "caption", ...]

    # Image-text augmentations
    if is_train:
        augmentations = sparse_image_text_train_augmentations(
            input_keys=keys_list,
            patch_size=config.patch_size,
            min_resolution=config.min_resolution,
            max_resolution=config.max_resolution,
            min_pixels=config.min_pixels,
            max_pixels=config.max_pixels,
            size_factor=config.size_factor,
            temporal_padding_to=config.temporal_padding_to,
            text_field=config.text_field,
            text_field_rate=config.text_field_rate,
            text_context_length=config.text_context_length,
            tokenizer_name=config.tokenizer_name,
            caption_variant=config.caption_variant,
            horizontal_flip=config.horizontal_flip,
            patch_sample_ratio=config.patch_sample_ratio,
            max_seq_len=config.max_seq_len,
            downsample_strategy=config.downsample_strategy,
        )
    else:
        # For validation, use simpler augmentations
        augmentations = sparse_image_val_augmentations(
            input_keys=keys_list,
            patch_size=config.patch_size,
            min_resolution=config.min_resolution,
            max_resolution=config.max_resolution,
            min_pixels=config.min_pixels,
            max_pixels=config.max_pixels,
            size_factor=config.size_factor,
            temporal_padding_to=config.temporal_padding_to,
            downsample_strategy=config.downsample_strategy,
        )

    return _create_sparse_dataset(
        dataset_info=dataset_info,
        keys_list=keys_list,
        augmentations=augmentations,
        is_train=is_train,
        distributor_type=config.distributor_type,
        detshuffle=config.detshuffle,
        no_replace_resumable_shuffle=config.no_replace_resumable_shuffle,
        no_replace_resumable_shuffle_dephase_workers=config.no_replace_resumable_shuffle_dephase_workers,
        sample_shuffle_buffer_size=config.sample_shuffle_buffer_size,
        shuffle_seed_key=config.shuffle_seed_key,
        shuffle_seed_offset=config.shuffle_seed_offset,
        no_replace_coherent_source_groups=config.no_replace_coherent_source_groups,
        no_replace_coherent_source_groups_per_worker=config.no_replace_coherent_source_groups_per_worker,
        no_replace_coherent_source_group_size=config.no_replace_coherent_source_group_size,
        no_replace_coherent_source_random_block_interval=config.no_replace_coherent_source_random_block_interval,
        no_replace_coherent_source_alternate_group_size=config.no_replace_coherent_source_alternate_group_size,
        no_replace_source_coverage_first=config.no_replace_source_coverage_first,
        no_replace_source_coverage_expected_sources=config.no_replace_source_coverage_expected_sources,
        no_replace_state_namespace=dataset_name,
    )


def get_sparse_image_caption_dataset(
    dataset_name: str = "image_caption_llava_ov_3m",
    object_store: str = "s3",
    is_train: bool = True,
    dataset_resolution_type: str = "all",
    config: SparseDatasetConfig | None = None,
    dataset_info: list[DatasetInfo] | None = None,
) -> Dataset:
    """Get sparse image-caption dataset for text decoder (ITG) training.

    Uses keep_aspect_ratio_image_caption_process_fn which produces
    {feats, coords, text_inputs, text_targets, image_patch_indices}.
    """
    if not is_train:
        raise NotImplementedError(
            "Sparse image-caption datasets currently only support the training preprocessing path."
        )

    config = _resolve_image_caption_sparse_config(config)

    if dataset_info is None:
        dataset_info = get_tokenizer_image_wdinfos(
            dataset_name=dataset_name,
            object_store=object_store,
            dataset_resolution_type=dataset_resolution_type,
        )
        dataset_info = _require_tokenizer_dataset_info(
            dataset_info,
            dataset_name=dataset_name,
            object_store=object_store,
            dataset_resolution_type=dataset_resolution_type,
            media_type="image-caption",
        )

    keys_list = ["image"] + config.text_field

    augmentations = sparse_image_caption_train_augmentations(
        input_keys=keys_list,
        patch_size=config.patch_size,
        min_resolution=config.min_resolution,
        max_resolution=config.max_resolution,
        min_pixels=config.min_pixels,
        max_pixels=config.max_pixels,
        size_factor=config.size_factor,
        temporal_padding_to=config.temporal_padding_to,
        text_field=config.text_field,
        text_field_rate=config.text_field_rate,
        text_context_length=config.text_context_length,
        tokenizer_name=config.tokenizer_name,
        tokenizer_revision=config.tokenizer_revision,
        spatial_pool_size=config.spatial_pool_size,
        random_crop=False,
        random_resolution=False,
        horizontal_flip=config.horizontal_flip,
        patch_sample_ratio=config.patch_sample_ratio,
        # Do NOT pad individual samples — the pack collate handles padding.
        # If max_seq_len were passed here, every sample would be padded before
        # packing and could consume an entire aggregate pack by itself.
        max_seq_len=None,
        downsample_strategy=config.downsample_strategy,
        stateless_sample_rng_seed=config.stateless_sample_rng_seed,
        use_distinct_media_tokens=config.use_distinct_media_tokens,
    )

    return _create_sparse_dataset(
        dataset_info=dataset_info,
        keys_list=keys_list,
        augmentations=augmentations,
        is_train=is_train,
        distributor_type=config.distributor_type,
        detshuffle=config.detshuffle,
        no_replace_resumable_shuffle=config.no_replace_resumable_shuffle,
        no_replace_resumable_shuffle_dephase_workers=config.no_replace_resumable_shuffle_dephase_workers,
        sample_shuffle_buffer_size=config.sample_shuffle_buffer_size,
        shuffle_seed_key=config.shuffle_seed_key,
        shuffle_seed_offset=config.shuffle_seed_offset,
        no_replace_coherent_source_groups=config.no_replace_coherent_source_groups,
        no_replace_coherent_source_groups_per_worker=config.no_replace_coherent_source_groups_per_worker,
        no_replace_coherent_source_group_size=config.no_replace_coherent_source_group_size,
        no_replace_coherent_source_random_block_interval=config.no_replace_coherent_source_random_block_interval,
        no_replace_coherent_source_alternate_group_size=config.no_replace_coherent_source_alternate_group_size,
        no_replace_source_coverage_first=config.no_replace_source_coverage_first,
        no_replace_source_coverage_expected_sources=config.no_replace_source_coverage_expected_sources,
        no_replace_state_namespace=dataset_name,
    )


def get_sparse_video_dataset(
    dataset_name: str = "video_rec_20260201",
    object_store: str = "s3",
    is_train: bool = True,
    dataset_resolution_type: str = "gt720p",
    config: SparseDatasetConfig | None = None,
    dataset_info: list[DatasetInfo] | None = None,
) -> Dataset:
    """Get sparse video dataset.

    Args:
        dataset_name: Name of the video dataset
        object_store: Object store to use
        is_train: Whether this is for training
        dataset_resolution_type: Resolution filtering
        config: Sparse dataset configuration (includes num_frames)

    Returns:
        Dataset configured for sparse video training
    """
    config = config or SparseDatasetConfig(
        patch_size=(4, 16, 16),
        temporal_padding_to=4,
    )
    num_frames = config.num_frames

    if dataset_info is None:
        dataset_info = get_tokenizer_video_wdinfos(
            dataset_name=dataset_name,
            object_store=object_store,
            dataset_resolution_type=dataset_resolution_type,
        )
        dataset_info = _require_tokenizer_dataset_info(
            dataset_info,
            dataset_name=dataset_name,
            object_store=object_store,
            dataset_resolution_type=dataset_resolution_type,
            media_type="video",
        )
    keys_list = _video_input_keys()  # ["video"]

    # Video augmentations
    if is_train:
        augmentations = sparse_video_train_augmentations(
            input_keys=keys_list,
            patch_size=config.patch_size,
            min_resolution=config.min_resolution,
            max_resolution=config.max_resolution,
            min_pixels=config.min_pixels,
            max_pixels=config.max_pixels,
            size_factor=config.size_factor,
            temporal_padding_to=config.temporal_padding_to,
            random_resolution=config.random_resolution,
            num_frames=num_frames,
            random_frame=config.random_frame,
            random_stride=config.random_stride,
            min_stride=config.min_stride,
            overlap_sampling_probability=config.overlap_sampling_probability,
            overlap_window_frames=config.overlap_window_frames,
            overlap_step_frames=config.overlap_step_frames,
            horizontal_flip=config.horizontal_flip,
            patch_sample_ratio=config.patch_sample_ratio,
            max_seq_len=config.max_seq_len,
            downsample_strategy=config.downsample_strategy,
            source_chunk_num_frames=config.source_chunk_num_frames,
            fallback_source_chunk_num_frames=config.fallback_source_chunk_num_frames,
            fallback_min_pixels=config.fallback_min_pixels,
            fallback_max_pixels=config.fallback_max_pixels,
            fallback_probability=config.fallback_probability,
            video_decoder_name=config.video_decoder_name,
            stateless_sample_rng_seed=config.stateless_sample_rng_seed,
        )
    else:
        # For validation, no augmentation randomness
        augmentations = {
            "to_sparse": LazyCall(SparseVideoAugmentor)(
                input_keys=keys_list,
                patch_size=config.patch_size,
                min_resolution=config.min_resolution,
                max_resolution=config.max_resolution,
                min_pixels=config.min_pixels,
                max_pixels=config.max_pixels,
                size_factor=config.size_factor,
                temporal_padding_to=config.temporal_padding_to,
                random_crop=False,
                random_resolution=config.random_resolution,
                num_frames=num_frames,
                random_frame=None,
                random_stride=None,
                overlap_sampling_probability=0.0,
                overlap_window_frames=None,
                overlap_step_frames=None,
                horizontal_flip=False,
                downsample_strategy=config.downsample_strategy,
                source_chunk_num_frames=config.source_chunk_num_frames,
                fallback_source_chunk_num_frames=config.fallback_source_chunk_num_frames,
                fallback_min_pixels=config.fallback_min_pixels,
                fallback_max_pixels=config.fallback_max_pixels,
                fallback_probability=config.fallback_probability,
                video_decoder_name=config.video_decoder_name,
            ),
        }

    # Calculate sequence_length for video decoder
    # Need enough frames to support: max_target_frames * max_stride
    max_target_frames = num_frames
    if config.random_frame:
        max_target_frames = max(max_target_frames, max(config.random_frame))
    if config.overlap_window_frames:
        max_target_frames = max(max_target_frames, max(config.overlap_window_frames))

    max_stride = 1
    if config.random_stride:
        max_stride = max(config.random_stride)
    elif config.min_stride:
        max_stride = config.min_stride

    # Calculate: (max_target_frames - 1) * max_stride + 1 frames needed
    # Add buffer for random start position
    video_sequence_length = (max_target_frames - 1) * max_stride + 1 + max_stride

    return _create_sparse_dataset(
        dataset_info=dataset_info,
        keys_list=keys_list,
        augmentations=augmentations,
        is_train=is_train,
        is_video=True,
        distributor_type=config.distributor_type,
        detshuffle=config.detshuffle,
        no_replace_resumable_shuffle=config.no_replace_resumable_shuffle,
        no_replace_resumable_shuffle_dephase_workers=config.no_replace_resumable_shuffle_dephase_workers,
        sample_shuffle_buffer_size=config.sample_shuffle_buffer_size,
        shuffle_seed_key=config.shuffle_seed_key,
        shuffle_seed_offset=config.shuffle_seed_offset,
        no_replace_coherent_source_groups=config.no_replace_coherent_source_groups,
        no_replace_coherent_source_groups_per_worker=config.no_replace_coherent_source_groups_per_worker,
        no_replace_coherent_source_group_size=config.no_replace_coherent_source_group_size,
        no_replace_coherent_source_random_block_interval=config.no_replace_coherent_source_random_block_interval,
        no_replace_coherent_source_alternate_group_size=config.no_replace_coherent_source_alternate_group_size,
        no_replace_source_coverage_first=config.no_replace_source_coverage_first,
        no_replace_source_coverage_expected_sources=config.no_replace_source_coverage_expected_sources,
        video_sequence_length=video_sequence_length,
        no_replace_state_namespace=dataset_name,
    )


def _create_sparse_dataset(
    dataset_info: list[Any],
    keys_list: list[str],
    augmentations: dict[str, Any],
    is_train: bool = True,
    is_video: bool = False,
    distributor_type: str = "basic",
    detshuffle: bool = False,
    no_replace_resumable_shuffle: bool = False,
    no_replace_resumable_shuffle_dephase_workers: bool = False,
    shuffle_seed_key: str | None = None,
    shuffle_seed_offset: int = 0,
    no_replace_coherent_source_groups: bool = False,
    no_replace_coherent_source_groups_per_worker: bool = False,
    no_replace_coherent_source_group_size: int | None = None,
    no_replace_coherent_source_random_block_interval: int | None = None,
    no_replace_coherent_source_alternate_group_size: int | None = None,
    no_replace_source_coverage_first: bool = False,
    no_replace_source_coverage_expected_sources: tuple[str, ...] = (),
    sample_shuffle_buffer_size: int = 100,
    video_sequence_length: int = 128,
    no_replace_state_namespace: str = "default",
) -> Dataset:
    """Create sparse dataset from data info.

    Args:
        dataset_info: List of DatasetInfo objects
        keys_list: Input keys to load
        augmentations: Augmentation configuration (LazyCall dicts)
        is_train: Whether this is for training (affects shuffle, buffer)
        is_video: Whether this is a video dataset
        distributor_type: Type of shard distributor:
            - "basic": ShardlistBasic - allows mixed aspect ratios in same batch
            - "multi_aspect_ratio": ShardlistMultiAspectRatioInfinite - single aspect per worker
            - "no_replace": NoReplaceShardlistBasic - deterministic weighted epochs without replacement
        detshuffle: Whether to use deterministic WebDataset sample shuffling
            after shard expansion.
        no_replace_resumable_shuffle: Whether deterministic no-replace sample
            shuffling should use bounded checkpointable replay windows.
        no_replace_resumable_shuffle_dephase_workers: Whether logical workers
            should use nearby distinct bounded-window sizes and rank-aware first
            windows to avoid synchronized object-store refills.
        shuffle_seed_key: Semantic key used to derive a deterministic
            shard/source shuffle seed offset.
        shuffle_seed_offset: Deterministic offset applied to shard/source shuffle
            seeds. Different offsets decorrelate task streams over shared data.
        no_replace_coherent_source_groups: Whether each global-worker URL block
            should come from one datasource when using the no-replace distributor.
        no_replace_coherent_source_groups_per_worker: Whether each DataLoader
            worker stream should use its own rank-coherent datasource blocks.
        no_replace_coherent_source_group_size: Optional number of ranks in each
            per-worker coherent datasource group.
        no_replace_coherent_source_random_block_interval: Optional interval at
            which a shuffled global-worker block remains ungrouped.
        no_replace_coherent_source_alternate_group_size: Optional coherent rank
            group size used for blocks selected by that interval.
        no_replace_source_coverage_first: Whether to place one TAR from every
            expected source in the shortest possible worker-local prefix.
        no_replace_source_coverage_expected_sources: Frozen source manifest
            that the resolved positive-weight no-replace stream must match.
        sample_shuffle_buffer_size: Number of samples in each training shuffle
            window. Validation always uses a one-sample window.
        video_sequence_length: Number of frames to load from video decoder.
            Should be >= num_frames * max_stride to support the desired sampling.

    Returns:
        Configured Dataset object
    """
    dataset_info = _normalize_dataset_info(dataset_info)
    if (
        isinstance(sample_shuffle_buffer_size, bool)
        or not isinstance(sample_shuffle_buffer_size, int)
        or sample_shuffle_buffer_size < 1
    ):
        raise ValueError(f"sample_shuffle_buffer_size must be a positive integer, got {sample_shuffle_buffer_size!r}.")

    # Select appropriate decoders
    if is_video:
        decoders = [
            _construct_video_decoder(
                video_sequence_length=video_sequence_length,
                video_decoder_name=getattr(augmentations.get("to_sparse"), "video_decoder_name", "video_decoder_basic"),
            ),
            pkl_decoder,
        ]
    else:
        decoders = [pil_loader, pkl_decoder]

    resolved_shuffle_seed_offset = _resolve_shuffle_seed_offset(shuffle_seed_offset, shuffle_seed_key)

    # Select distributor based on type
    if distributor_type == "basic":
        # ShardlistBasic: allows mixed aspect ratios in same batch
        # Good for sparse tensor training where coords handle variable sizes
        distributor = ShardlistBasic(
            shuffle=is_train,
            split_by_node=True,
            split_by_worker=True,
            resume_flag=True,
            verbose=False,
            is_infinite_loader=True,
            shuffle_seed_offset=resolved_shuffle_seed_offset,
        )
    elif distributor_type == "multi_aspect_ratio":
        # ShardlistMultiAspectRatioInfinite: single aspect ratio per worker
        # Legacy behavior for dense tensor compatibility
        data_weight_dict = _collect_source_sampling_weights(dataset_info)
        distributor = ShardlistMultiAspectRatioInfinite(
            shuffle=is_train,
            split_by_node=True,
            split_by_worker=True,
            resume_flag=True,
            verbose=False,
            data_weight_dict=data_weight_dict,
            shuffle_seed_offset=resolved_shuffle_seed_offset,
            state_namespace=shuffle_seed_key or no_replace_state_namespace,
        )
    elif distributor_type == "no_replace":
        data_weight_dict = _collect_source_sampling_weights(dataset_info)
        distributor = NoReplaceShardlistBasic(
            data_weight_dict=data_weight_dict,
            shuffle=is_train,
            split_by_node=True,
            split_by_worker=True,
            resume_flag=True,
            verbose=False,
            is_infinite_loader=is_train,
            shuffle_seed_offset=resolved_shuffle_seed_offset,
            state_namespace=no_replace_state_namespace,
            coherent_source_groups=no_replace_coherent_source_groups,
            coherent_source_groups_per_worker=no_replace_coherent_source_groups_per_worker,
            coherent_source_group_size=no_replace_coherent_source_group_size,
            coherent_source_random_block_interval=no_replace_coherent_source_random_block_interval,
            coherent_source_alternate_group_size=no_replace_coherent_source_alternate_group_size,
            source_coverage_first=no_replace_source_coverage_first,
            source_coverage_expected_sources=no_replace_source_coverage_expected_sources,
        )
    else:
        raise ValueError(
            f"Unknown distributor_type: {distributor_type}. Supported: 'basic', 'multi_aspect_ratio', 'no_replace'"
        )

    dataset_config = DatasetConfig(
        keys=keys_list,
        buffer_size=sample_shuffle_buffer_size if is_train else 1,
        streaming_download=True,
        dataset_info=dataset_info,
        distributor=distributor,
        decoders=decoders,
        augmentation=augmentations,
        remove_extension_from_keys=True,
        sample_keys_full_list_path=None,
    )
    dataset_config.detshuffle = detshuffle
    dataset_config.no_replace_resumable_shuffle = no_replace_resumable_shuffle
    dataset_config.no_replace_resumable_shuffle_dephase_workers = no_replace_resumable_shuffle_dephase_workers

    return Dataset(
        config=dataset_config,
        handler=skip_known_corrupt_object_store_tar_errors,
        decoder_handler=skip_known_corrupt_image_decoding_errors,
    )


# =============================================================================
# Helper functions to build datasets
# =============================================================================


def _build_sparse_image_dataset(
    dataset_name: str = "image_text_20260115",
    object_store: str = "s3",
    is_train: bool = True,
    dataset_resolution_type: str = "all",
    config: SparseDatasetConfig | None = None,
    dataset_info: list[DatasetInfo] | None = None,
) -> Any:
    """Build and return the WebDataset for sparse image training.

    This helper is needed because DataLoader requires the built IterableDataset,
    not the Dataset wrapper object.
    """
    dataset = get_sparse_image_dataset(
        dataset_name=dataset_name,
        object_store=object_store,
        is_train=is_train,
        dataset_resolution_type=dataset_resolution_type,
        config=config,
        dataset_info=dataset_info,
    )
    return dataset.build_dataset()


def _build_sparse_image_text_dataset(
    dataset_name: str = "image_text_20260115",
    object_store: str = "s3",
    is_train: bool = True,
    dataset_resolution_type: str = "all",
    config: SparseDatasetConfig | None = None,
) -> Any:
    """Build and return the WebDataset for sparse image-text training."""
    dataset = get_sparse_image_text_dataset(
        dataset_name=dataset_name,
        object_store=object_store,
        is_train=is_train,
        dataset_resolution_type=dataset_resolution_type,
        config=config,
    )
    return dataset.build_dataset()


def _build_sparse_image_caption_dataset(
    dataset_name: str = "image_caption_llava_ov_3m",
    object_store: str = "s3",
    is_train: bool = True,
    dataset_resolution_type: str = "all",
    config: SparseDatasetConfig | None = None,
    dataset_info: list[DatasetInfo] | None = None,
) -> Any:
    """Build and return the WebDataset for sparse image-caption training."""
    dataset = get_sparse_image_caption_dataset(
        dataset_name=dataset_name,
        object_store=object_store,
        is_train=is_train,
        dataset_resolution_type=dataset_resolution_type,
        config=config,
        dataset_info=dataset_info,
    )
    return dataset.build_dataset()


def get_sparse_vlm_image_vqa_dataset(
    dataset_name: str = "vlm_image_vqa_placeholder",
    is_train: bool = True,
    config: SparseDatasetConfig | None = None,
    max_seq_len: int = 8192,
    dataset_info: list[DatasetInfo] | None = None,
    pad_to_max_seq_len: bool = True,
    reject_thinking: bool = True,
    strip_thinking: bool = False,
    system_prompt: str = "You are a helpful assistant.",
    strip_original_system_prompt: bool = False,
    random_select_conversation: bool = False,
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
    ),
    timestamp_without_end_url_patterns: tuple[str, ...] = ("tl_nexar",),
    timestamp_subject_tracking_url_patterns: tuple[str, ...] = ("tl_plm_sav",),
    timestamp_caption_url_patterns: tuple[str, ...] = ("tl_2dvlm_recaption",),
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
    use_worker_local_python_rng: bool = False,
    stateless_sample_python_rng_seed: int | None = None,
) -> Dataset:
    """Get sparse image-VQA dataset backed by VLM texts/media rows.

    The input rows are VLM-shaped (``texts`` and ``media``). The augmentation
    chain adapts supported rows into the existing tokenizer VQA contract before
    calling ``image_vqa_process_fn``.
    """
    if not is_train:
        raise NotImplementedError("Sparse VLM image-VQA datasets only support the training preprocessing path.")
    if dataset_info is None:
        raise ValueError(
            f"Sparse VLM image-VQA dataset {dataset_name!r} requires explicit DatasetInfo. "
            "Use get_sparse_vlm_image_vqa_dataloader."
        )

    config = _resolve_vlm_vqa_sparse_config(config)
    keys_list = ["texts", "media"]

    augmentations = sparse_vlm_image_vqa_train_augmentations(
        input_keys=keys_list,
        patch_size=config.patch_size,
        min_resolution=config.min_resolution,
        max_resolution=config.max_resolution,
        min_pixels=config.min_pixels,
        max_pixels=config.max_pixels,
        size_factor=config.size_factor,
        temporal_padding_to=config.temporal_padding_to,
        random_crop=False,
        random_resolution=False,
        max_seq_len=max_seq_len if pad_to_max_seq_len else None,
        tokenizer_name=config.tokenizer_name,
        tokenizer_revision=config.tokenizer_revision,
        spatial_pool_size=config.spatial_pool_size,
        horizontal_flip=config.horizontal_flip,
        patch_sample_ratio=config.patch_sample_ratio,
        downsample_strategy=config.downsample_strategy,
        video_framewise_image_encoding=config.video_framewise_image_encoding,
        num_frames=config.num_frames,
        random_frame=config.random_frame,
        random_stride=config.random_stride,
        min_stride=config.min_stride,
        reject_thinking=reject_thinking,
        strip_thinking=strip_thinking,
        system_prompt=system_prompt,
        strip_original_system_prompt=strip_original_system_prompt,
        random_select_conversation=random_select_conversation,
        use_worker_local_python_rng=use_worker_local_python_rng,
        stateless_sample_python_rng_seed=stateless_sample_python_rng_seed,
        use_distinct_media_tokens=config.use_distinct_media_tokens,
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
        timestamp_without_end_url_patterns=timestamp_without_end_url_patterns,
        timestamp_subject_tracking_url_patterns=timestamp_subject_tracking_url_patterns,
        timestamp_caption_url_patterns=timestamp_caption_url_patterns,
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
    )

    return _create_sparse_dataset(
        dataset_info=dataset_info,
        keys_list=keys_list,
        augmentations=augmentations,
        is_train=is_train,
        distributor_type=config.distributor_type,
        detshuffle=config.detshuffle,
        no_replace_resumable_shuffle=config.no_replace_resumable_shuffle,
        no_replace_resumable_shuffle_dephase_workers=config.no_replace_resumable_shuffle_dephase_workers,
        sample_shuffle_buffer_size=config.sample_shuffle_buffer_size,
        shuffle_seed_key=config.shuffle_seed_key,
        shuffle_seed_offset=config.shuffle_seed_offset,
        no_replace_coherent_source_groups=config.no_replace_coherent_source_groups,
        no_replace_coherent_source_groups_per_worker=config.no_replace_coherent_source_groups_per_worker,
        no_replace_coherent_source_group_size=config.no_replace_coherent_source_group_size,
        no_replace_coherent_source_random_block_interval=config.no_replace_coherent_source_random_block_interval,
        no_replace_coherent_source_alternate_group_size=config.no_replace_coherent_source_alternate_group_size,
        no_replace_source_coverage_first=config.no_replace_source_coverage_first,
        no_replace_source_coverage_expected_sources=config.no_replace_source_coverage_expected_sources,
        no_replace_state_namespace=dataset_name,
    )


def _build_sparse_image_caption_dataset_from_datacollection(
    datacollection_name: str,
    object_store: str = "s3",
    is_train: bool = True,
    dataset_resolution_type: str = "all",
    config: SparseDatasetConfig | None = None,
    split: str = "train",
    is_production_database: bool = False,
) -> Any:
    """Build and return a sparse image-caption dataset from a recipe datacollection."""
    dataset_info = get_tokenizer_dataset_infos_from_datacollection(
        datacollection_name=datacollection_name,
        object_store=object_store,
        data_type="image",
        dataset_resolution_type=dataset_resolution_type,
        split=split,
        is_production_database=is_production_database,
    )
    dataset = get_sparse_image_caption_dataset(
        dataset_name=datacollection_name,
        object_store=object_store,
        is_train=is_train,
        dataset_resolution_type=dataset_resolution_type,
        config=config,
        dataset_info=dataset_info,
    )
    return dataset.build_dataset()


def _build_sparse_vlm_image_vqa_dataset(
    dataset_name: str,
    is_train: bool = True,
    config: SparseDatasetConfig | None = None,
    max_seq_len: int = 8192,
    dataset_info: list[DatasetInfo] | None = None,
    pad_to_max_seq_len: bool = True,
    reject_thinking: bool = True,
    strip_thinking: bool = False,
    system_prompt: str = "You are a helpful assistant.",
    strip_original_system_prompt: bool = False,
    random_select_conversation: bool = False,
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
    ),
    timestamp_without_end_url_patterns: tuple[str, ...] = ("tl_nexar",),
    timestamp_subject_tracking_url_patterns: tuple[str, ...] = ("tl_plm_sav",),
    timestamp_caption_url_patterns: tuple[str, ...] = ("tl_2dvlm_recaption",),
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
    use_worker_local_python_rng: bool = False,
    stateless_sample_python_rng_seed: int | None = None,
) -> Any:
    """Build a sparse image-VQA dataset from explicit VLM DatasetInfo."""
    dataset = get_sparse_vlm_image_vqa_dataset(
        dataset_name=dataset_name,
        is_train=is_train,
        config=config,
        max_seq_len=max_seq_len,
        dataset_info=dataset_info,
        pad_to_max_seq_len=pad_to_max_seq_len,
        reject_thinking=reject_thinking,
        strip_thinking=strip_thinking,
        system_prompt=system_prompt,
        strip_original_system_prompt=strip_original_system_prompt,
        random_select_conversation=random_select_conversation,
        use_worker_local_python_rng=use_worker_local_python_rng,
        stateless_sample_python_rng_seed=stateless_sample_python_rng_seed,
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
        timestamp_without_end_url_patterns=timestamp_without_end_url_patterns,
        timestamp_subject_tracking_url_patterns=timestamp_subject_tracking_url_patterns,
        timestamp_caption_url_patterns=timestamp_caption_url_patterns,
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
    )
    return dataset.build_dataset()


def _resolve_text_packing_settings(
    *,
    batch_size: int,
    packed_batch_size: int | None,
    output_segment_ids: bool | None,
) -> tuple[int, bool, bool]:
    """Resolve shared caption/VQA packing settings for collate and preprocessing.

    Returns:
        Tuple of ``(effective_packed_batch_size, effective_output_segment_ids, use_varlen_packing)``.
    """
    effective_packed_batch_size = batch_size if packed_batch_size is None else packed_batch_size
    if effective_packed_batch_size <= 0:
        raise ValueError(f"packed_batch_size must be positive when provided, got {effective_packed_batch_size}")

    enable_packing = effective_packed_batch_size < batch_size
    effective_output_segment_ids = enable_packing if output_segment_ids is None else output_segment_ids
    return effective_packed_batch_size, effective_output_segment_ids, (enable_packing or effective_output_segment_ids)


def _resolve_text_padding_token_id(
    *,
    config: SparseDatasetConfig | None,
    pad_token_id: int | None,
    default_tokenizer_name: str = "qwen3",
) -> int:
    """Resolve the collate padding token ID for text-decoder training tasks.

    The ``qwen3`` default is for legacy image_vqa paths. VLM-VQA factories pass
    ``default_tokenizer_name=_VLM_VQA_DEFAULT_TOKENIZER_NAME``.
    """
    if pad_token_id is not None:
        return int(pad_token_id)

    tokenizer_name = config.tokenizer_name if config is not None else default_tokenizer_name
    if not isinstance(tokenizer_name, str):
        return 0
    tokenizer_name_lower = tokenizer_name.lower()
    if "nemotron" in tokenizer_name_lower:
        return 0
    if "qwen3" in tokenizer_name_lower:
        return 151643
    if tokenizer_name_lower not in _PAD_TOKEN_FALLBACK_WARNED_TOKENIZERS:
        log.warning(
            f"Unknown tokenizer family {tokenizer_name!r}; defaulting to pad_token_id=0. "
            "Add the family to _resolve_text_padding_token_id for explicit handling."
        )
        _PAD_TOKEN_FALLBACK_WARNED_TOKENIZERS.add(tokenizer_name_lower)
    return 0


def _resolve_text_vocab_size(
    *,
    config: SparseDatasetConfig | None,
    default_tokenizer_name: str = "qwen3",
) -> int:
    """Resolve the pretrained decoder embedding vocabulary size.

    Packed caption and VQA collation must fail closed for unsupported tokenizer
    families because there is no safe default bound for embedding indices. This
    is intentionally stricter than the legacy padding-token fallback; the same
    factories already require a supported family to resolve vision token IDs.
    """
    tokenizer_name = config.tokenizer_name if config is not None else default_tokenizer_name
    if not isinstance(tokenizer_name, str):
        raise TypeError(f"Text-decoder tokenizer_name must be a string, got {type(tokenizer_name).__name__}.")
    tokenizer_name_lower = tokenizer_name.lower()
    if "nemotron" in tokenizer_name_lower:
        return _NEMOTRON_2B_TEXT_VOCAB_SIZE
    if "qwen3" in tokenizer_name_lower:
        return _QWEN3_TEXT_VOCAB_SIZE
    raise ValueError(
        f"Unknown text-decoder tokenizer family {tokenizer_name!r}; "
        "provide a supported Qwen3 or Nemotron tokenizer configuration."
    )


def _resolve_text_vision_token_id(
    *,
    config: SparseDatasetConfig | None,
    default_tokenizer_name: str = "qwen3",
) -> int | tuple[int, int]:
    """Resolve the allowed vision placeholder token ID or distinct-media IDs."""
    tokenizer_name = config.tokenizer_name if config is not None else default_tokenizer_name
    if not isinstance(tokenizer_name, str):
        raise TypeError(f"Text-decoder tokenizer_name must be a string, got {type(tokenizer_name).__name__}.")
    tokenizer_name_lower = tokenizer_name.lower()
    if "nemotron" in tokenizer_name_lower:
        if config is not None and config.use_distinct_media_tokens:
            return (18, 19)
        return 22
    if "qwen3" in tokenizer_name_lower:
        if config is not None and config.use_distinct_media_tokens:
            return (151655, 151656)
        return 151655
    raise ValueError(
        f"Unknown text-decoder tokenizer family {tokenizer_name!r}; "
        "provide a supported Qwen3 or Nemotron tokenizer configuration."
    )


def _resolve_text_vision_token_id_by_media_type(
    *,
    config: SparseDatasetConfig | None,
    default_tokenizer_name: str = "qwen3",
) -> dict[str, int] | None:
    """Resolve the distinct image/video placeholder mapping when enabled."""
    if config is None or not config.use_distinct_media_tokens:
        return None
    tokenizer_name = config.tokenizer_name
    if not isinstance(tokenizer_name, str):
        tokenizer_name = default_tokenizer_name
    tokenizer_name_lower = tokenizer_name.lower()
    if "nemotron" in tokenizer_name_lower:
        return {"image": 19, "video": 18}
    if "qwen3" in tokenizer_name_lower:
        return {"image": 151655, "video": 151656}
    raise ValueError(
        f"Unknown text-decoder tokenizer family {tokenizer_name!r}; "
        "provide a supported Qwen3 or Nemotron tokenizer configuration."
    )


def _build_sparse_video_dataset(
    dataset_name: str = "video_rec_20260201",
    object_store: str = "s3",
    is_train: bool = True,
    dataset_resolution_type: str = "gt720p",
    config: SparseDatasetConfig | None = None,
    dataset_info: list[DatasetInfo] | None = None,
) -> Any:
    """Build and return the WebDataset for sparse video training.

    The config can specify video-specific sampling parameters:
    - num_frames: Maximum number of frames to sample (default 24)
    - random_frame: List of frame counts to sample from
    - random_stride: List of stride values to sample from
    - min_stride: Minimum stride between frames
    """
    dataset = get_sparse_video_dataset(
        dataset_name=dataset_name,
        object_store=object_store,
        is_train=is_train,
        dataset_resolution_type=dataset_resolution_type,
        config=config,
        dataset_info=dataset_info,
    )
    return dataset.build_dataset()


def _build_sparse_image_dataset_from_datacollection(
    datacollection_name: str,
    object_store: str = "s3",
    is_train: bool = True,
    dataset_resolution_type: str = "all",
    config: SparseDatasetConfig | None = None,
    split: str = "train",
    is_production_database: bool = False,
    resolved_datasource_entries: list[dict[str, Any]] | None = None,
) -> Any:
    """Build and return a sparse image dataset from a recipe datacollection."""
    if resolved_datasource_entries is None:
        dataset_info = get_tokenizer_dataset_infos_from_datacollection(
            datacollection_name=datacollection_name,
            object_store=object_store,
            data_type="image",
            dataset_resolution_type=dataset_resolution_type,
            split=split,
            is_production_database=is_production_database,
        )
    else:
        dataset_info = create_dataset_infos_from_recipe_entries(
            datasource_entries=resolved_datasource_entries,
            object_store=object_store,
            data_type="image",
            dataset_resolution_type=dataset_resolution_type,
        )
    dataset = get_sparse_image_dataset(
        dataset_name=datacollection_name,
        object_store=object_store,
        is_train=is_train,
        dataset_resolution_type=dataset_resolution_type,
        config=config,
        dataset_info=dataset_info,
    )
    return dataset.build_dataset()


def _build_sparse_video_dataset_from_datacollection(
    datacollection_name: str,
    object_store: str = "s3",
    is_train: bool = True,
    dataset_resolution_type: str = "gt720p",
    config: SparseDatasetConfig | None = None,
    split: str = "train",
    is_production_database: bool = False,
    resolved_datasource_entries: list[dict[str, Any]] | None = None,
) -> Any:
    """Build and return a sparse video dataset from a recipe datacollection."""
    if resolved_datasource_entries is None:
        dataset_info = get_tokenizer_dataset_infos_from_datacollection(
            datacollection_name=datacollection_name,
            object_store=object_store,
            data_type="video",
            dataset_resolution_type=dataset_resolution_type,
            split=split,
            is_production_database=is_production_database,
        )
    else:
        dataset_info = create_dataset_infos_from_recipe_entries(
            datasource_entries=resolved_datasource_entries,
            object_store=object_store,
            data_type="video",
            dataset_resolution_type=dataset_resolution_type,
        )
    dataset = get_sparse_video_dataset(
        dataset_name=datacollection_name,
        object_store=object_store,
        is_train=is_train,
        dataset_resolution_type=dataset_resolution_type,
        config=config,
        dataset_info=dataset_info,
    )
    return dataset.build_dataset()


# =============================================================================
# LazyCall-based config helpers for experiment configs
# =============================================================================


def get_sparse_image_dataloader(
    dataset_name: str = "image_text_20260115",
    object_store: str = "s3",
    batch_size: int = 64,
    num_workers: int = 8,
    prefetch_factor: int | None = 4,
    config: SparseDatasetConfig | None = None,
    max_seq_len: int = 32768,
    dataset_info: list[DatasetInfo] | None = None,
) -> LazyDict:
    """Get LazyCall config for sparse image dataloader.

    Args:
        dataset_name: Cosmos dataset name
        object_store: Object store ("s3", "pdx")
        batch_size: Batch size
        num_workers: Number of data loading workers
        prefetch_factor: Prefetch factor for dataloader (None when num_workers=0)
        config: Sparse dataset configuration
        max_seq_len: Maximum total tokens across concatenated samples in a batch.
            Samples are dropped when this budget is exceeded. -1 disables the cap.

    Returns:
        LazyCall configuration for dataloader
    """
    from torch.utils.data import DataLoader

    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_stack_collate_fn

    # persistent_workers and prefetch_factor require num_workers > 0
    persistent_workers = num_workers > 0
    if num_workers == 0:
        prefetch_factor = None

    return LazyCall(DataLoader)(
        dataset=LazyCall(_build_sparse_image_dataset)(
            dataset_name=dataset_name,
            object_store=object_store,
            is_train=True,
            config=config,
            dataset_info=dataset_info,
        ),
        batch_size=batch_size,
        num_workers=num_workers,
        multiprocessing_context=_resolve_dataloader_multiprocessing_context(num_workers),
        prefetch_factor=prefetch_factor,
        shuffle=False,  # IterableDataset doesn't support shuffle
        sampler=None,
        persistent_workers=persistent_workers,
        pin_memory=True,
        collate_fn=LazyCall(get_sparse_stack_collate_fn)(
            collate_keys=[],
            concat_keys=["feats", "coords"],
            max_seq_len=max_seq_len,
        ),
    )


def get_sparse_image_text_dataloader(
    dataset_name: str = "image_text_20260115",
    object_store: str = "s3",
    batch_size: int = 64,
    num_workers: int = 8,
    prefetch_factor: int | None = 4,
    config: SparseDatasetConfig | None = None,
) -> LazyDict:
    """Get LazyCall config for sparse image-text dataloader."""
    from torch.utils.data import DataLoader

    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_stack_collate_fn

    # persistent_workers and prefetch_factor require num_workers > 0
    persistent_workers = num_workers > 0
    if num_workers == 0:
        prefetch_factor = None

    return LazyCall(DataLoader)(
        dataset=LazyCall(_build_sparse_image_text_dataset)(
            dataset_name=dataset_name,
            object_store=object_store,
            is_train=True,
            config=config,
        ),
        batch_size=batch_size,
        num_workers=num_workers,
        multiprocessing_context=_resolve_dataloader_multiprocessing_context(num_workers),
        prefetch_factor=prefetch_factor,
        shuffle=False,  # IterableDataset doesn't support shuffle
        sampler=None,
        persistent_workers=persistent_workers,
        pin_memory=True,
        collate_fn=LazyCall(get_sparse_stack_collate_fn)(
            collate_keys=["text_inputs", "text_targets"],
            concat_keys=["feats", "coords"],
            max_seq_len=32768,
        ),
    )


def get_sparse_image_caption_dataloader(
    dataset_name: str = "image_caption_llava_ov_3m",
    object_store: str = "s3",
    batch_size: int = 32,
    num_workers: int = 4,
    prefetch_factor: int | None = 2,
    config: SparseDatasetConfig | None = None,
    max_seq_len: int = 8192,
    packed_batch_size: int | None = 1,
    pad_token_id: int | None = None,
    dataset_info: list[DatasetInfo] | None = None,
    worker_generator_base_seed: int | None = None,
    in_order: bool = True,
) -> LazyDict:
    """Get LazyCall config for sparse image-caption dataloader with sequence packing.

    Uses keep_aspect_ratio_image_caption_process_fn for preprocessing (Qwen3-VL format:
    <|vision_start|> <|image_pad|>×N <|vision_end|> caption EOS) and
    get_sparse_pack_collate_fn for packing multiple samples into bounded-length sequences.

    Args:
        dataset_name: Caption dataset name from tokenizer_data_sources.
        object_store: Object store ("s3", "gcp", "pdx").
        batch_size: Raw samples per batch (before packing).
        num_workers: Data loading workers.
        prefetch_factor: Prefetch factor.
        config: SparseDatasetConfig with caption-specific settings:
            - spatial_pool_size: 2 (must match model's SpatialPatchMerger)
            - tokenizer_name: "qwen3"
            - text_context_length: 2048
            - text_field: ["caption_text_field"]
        max_seq_len: Maximum packed sequence length cap.
        packed_batch_size: Number of packed sequences per batch.
        pad_token_id: Padding token ID. When omitted, defaults to the
            tokenizer family's training pad ID.
        worker_generator_base_seed: Optional deterministic DataLoader worker seed.
        in_order: Whether worker results must be returned in dispatch order.
    """
    from torch.utils.data import DataLoader

    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    if not isinstance(in_order, bool):
        raise TypeError(f"in_order must be a boolean, got {in_order!r}.")

    persistent_workers = num_workers > 0
    if num_workers == 0:
        prefetch_factor = None
    resolved_config = _resolve_image_caption_sparse_config(config)
    packed_batch_size, output_segment_ids, use_varlen_packing = _resolve_text_packing_settings(
        batch_size=batch_size,
        packed_batch_size=packed_batch_size,
        output_segment_ids=True,
    )
    resolved_pad_token_id = _resolve_text_padding_token_id(config=resolved_config, pad_token_id=pad_token_id)
    resolved_text_vocab_size = _resolve_text_vocab_size(config=resolved_config)
    resolved_vision_token_id = _resolve_text_vision_token_id(config=resolved_config)
    resolved_vision_token_id_by_media_type = _resolve_text_vision_token_id_by_media_type(config=resolved_config)

    return LazyCall(DataLoader)(
        dataset=LazyCall(_build_sparse_image_caption_dataset)(
            dataset_name=dataset_name,
            object_store=object_store,
            is_train=True,
            config=resolved_config,
            dataset_info=dataset_info,
        ),
        batch_size=batch_size,
        num_workers=num_workers,
        multiprocessing_context=_resolve_dataloader_multiprocessing_context(num_workers),
        prefetch_factor=prefetch_factor,
        shuffle=False,
        sampler=None,
        persistent_workers=persistent_workers,
        in_order=in_order,
        pin_memory=True,
        generator=LazyCall(create_rank_stable_dataloader_generator)(base_seed=worker_generator_base_seed),
        collate_fn=LazyCall(get_sparse_pack_collate_fn)(
            max_seq_len=max_seq_len,
            packed_batch_size=packed_batch_size,
            pad_token_id=resolved_pad_token_id,
            text_vocab_size=resolved_text_vocab_size,
            vision_token_id=resolved_vision_token_id,
            vision_token_id_by_media_type=resolved_vision_token_id_by_media_type,
            output_segment_ids=output_segment_ids,
            pad_to_max_seq_len=not use_varlen_packing,
        ),
    )


def get_sparse_video_dataloader(
    dataset_name: str = "video_rec_20260201",
    object_store: str = "s3",
    batch_size: int = 4,
    num_workers: int = 8,
    prefetch_factor: int | None = 4,
    config: SparseDatasetConfig | None = None,
    max_seq_len: int = -1,
    dataset_info: list[DatasetInfo] | None = None,
) -> LazyDict:
    """Get LazyCall config for sparse video dataloader.

    Args:
        dataset_name: Video dataset name
        object_store: Object store ("s3", "gcp", "pdx")
        batch_size: Batch size (default 4 for video due to memory)
        num_workers: Number of data loading workers
        prefetch_factor: Prefetch factor for dataloader
        config: Sparse dataset configuration with video-specific settings:
            - num_frames: Maximum number of frames to sample (default 24)
            - random_frame: List of frame counts (e.g., [4, 8, 12, 16, 20, 24, 32])
            - random_stride: List of stride values (e.g., [4, 5, 6, 7, 8, 9, 10, 11, 12])
            - min_stride: Minimum stride between frames
        max_seq_len: Maximum total tokens across concatenated samples in a batch.
            Samples are dropped when this budget is exceeded. -1 disables the cap.
    """
    from torch.utils.data import DataLoader

    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_stack_collate_fn

    # persistent_workers and prefetch_factor require num_workers > 0
    persistent_workers = num_workers > 0
    if num_workers == 0:
        prefetch_factor = None

    return LazyCall(DataLoader)(
        dataset=LazyCall(_build_sparse_video_dataset)(
            dataset_name=dataset_name,
            object_store=object_store,
            is_train=True,
            config=config,
            dataset_info=dataset_info,
        ),
        batch_size=batch_size,
        num_workers=num_workers,
        multiprocessing_context=_resolve_dataloader_multiprocessing_context(num_workers),
        prefetch_factor=prefetch_factor,
        shuffle=False,  # IterableDataset doesn't support shuffle
        sampler=None,
        persistent_workers=persistent_workers,
        pin_memory=True,
        collate_fn=LazyCall(get_sparse_stack_collate_fn)(
            collate_keys=[],
            concat_keys=["feats", "coords"],
            max_seq_len=max_seq_len,
        ),
    )


def get_sparse_image_datacollection_dataloader(
    datacollection_name: str,
    object_store: str = "s3",
    batch_size: int = 64,
    num_workers: int = 8,
    prefetch_factor: int | None = 4,
    config: SparseDatasetConfig | None = None,
    max_seq_len: int = 32768,
    dataset_resolution_type: str = "all",
    split: str = "train",
    is_train: bool = True,
    is_production_database: bool = False,
    resolved_datasource_entries: list[dict[str, Any]] | None = None,
) -> LazyDict:
    """Get a sparse image dataloader backed by a recipe-system datacollection."""
    from torch.utils.data import DataLoader

    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_stack_collate_fn

    persistent_workers = num_workers > 0
    if num_workers == 0:
        prefetch_factor = None

    return LazyCall(DataLoader)(
        dataset=LazyCall(_build_sparse_image_dataset_from_datacollection)(
            datacollection_name=datacollection_name,
            object_store=object_store,
            is_train=is_train,
            dataset_resolution_type=dataset_resolution_type,
            config=config,
            split=split,
            is_production_database=is_production_database,
            resolved_datasource_entries=resolved_datasource_entries,
        ),
        batch_size=batch_size,
        num_workers=num_workers,
        multiprocessing_context=_resolve_dataloader_multiprocessing_context(num_workers),
        prefetch_factor=prefetch_factor,
        shuffle=False,
        sampler=None,
        persistent_workers=persistent_workers,
        pin_memory=True,
        collate_fn=LazyCall(get_sparse_stack_collate_fn)(
            collate_keys=[],
            concat_keys=["feats", "coords"],
            max_seq_len=max_seq_len,
        ),
    )


def get_sparse_image_caption_datacollection_dataloader(
    datacollection_name: str,
    object_store: str = "s3",
    batch_size: int = 32,
    num_workers: int = 4,
    prefetch_factor: int | None = 2,
    config: SparseDatasetConfig | None = None,
    max_seq_len: int = 8192,
    packed_batch_size: int | None = 1,
    pad_token_id: int | None = None,
    dataset_resolution_type: str = "all",
    split: str = "train",
    is_train: bool = True,
    is_production_database: bool = False,
    worker_generator_base_seed: int | None = None,
) -> LazyDict:
    """Get a sparse image-caption dataloader backed by a recipe datacollection."""
    from torch.utils.data import DataLoader

    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    persistent_workers = num_workers > 0
    if num_workers == 0:
        prefetch_factor = None
    resolved_config = _resolve_image_caption_sparse_config(config)
    packed_batch_size, output_segment_ids, use_varlen_packing = _resolve_text_packing_settings(
        batch_size=batch_size,
        packed_batch_size=packed_batch_size,
        output_segment_ids=True,
    )
    resolved_pad_token_id = _resolve_text_padding_token_id(config=resolved_config, pad_token_id=pad_token_id)
    resolved_text_vocab_size = _resolve_text_vocab_size(config=resolved_config)
    resolved_vision_token_id = _resolve_text_vision_token_id(config=resolved_config)
    resolved_vision_token_id_by_media_type = _resolve_text_vision_token_id_by_media_type(config=resolved_config)

    return LazyCall(DataLoader)(
        dataset=LazyCall(_build_sparse_image_caption_dataset_from_datacollection)(
            datacollection_name=datacollection_name,
            object_store=object_store,
            is_train=is_train,
            dataset_resolution_type=dataset_resolution_type,
            config=resolved_config,
            split=split,
            is_production_database=is_production_database,
        ),
        batch_size=batch_size,
        num_workers=num_workers,
        multiprocessing_context=_resolve_dataloader_multiprocessing_context(num_workers),
        prefetch_factor=prefetch_factor,
        shuffle=False,
        sampler=None,
        persistent_workers=persistent_workers,
        pin_memory=True,
        generator=LazyCall(create_rank_stable_dataloader_generator)(base_seed=worker_generator_base_seed),
        collate_fn=LazyCall(get_sparse_pack_collate_fn)(
            max_seq_len=max_seq_len,
            packed_batch_size=packed_batch_size,
            pad_token_id=resolved_pad_token_id,
            text_vocab_size=resolved_text_vocab_size,
            vision_token_id=resolved_vision_token_id,
            vision_token_id_by_media_type=resolved_vision_token_id_by_media_type,
            output_segment_ids=output_segment_ids,
            pad_to_max_seq_len=not use_varlen_packing,
        ),
    )


def get_sparse_vlm_image_vqa_dataloader(
    dataset_name: str = "vlm_image_vqa",
    batch_size: int = 4,
    num_workers: int = 4,
    prefetch_factor: int | None = 2,
    config: SparseDatasetConfig | None = None,
    max_seq_len: int = 8192,
    packed_batch_size: int | None = None,
    pad_token_id: int | None = None,
    output_segment_ids: bool | None = None,
    dataset_info: list[DatasetInfo] | None = None,
    reject_thinking: bool = True,
    strip_thinking: bool = False,
    system_prompt: str = "You are a helpful assistant.",
    strip_original_system_prompt: bool = False,
    random_select_conversation: bool = False,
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
    ),
    timestamp_without_end_url_patterns: tuple[str, ...] = ("tl_nexar",),
    timestamp_subject_tracking_url_patterns: tuple[str, ...] = ("tl_plm_sav",),
    timestamp_caption_url_patterns: tuple[str, ...] = ("tl_2dvlm_recaption",),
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
    worker_generator_base_seed: int | None = None,
    use_worker_local_python_rng: bool = False,
    stateless_sample_python_rng_seed: int | None = None,
    in_order: bool = True,
) -> LazyDict:
    """Get a sparse image-VQA dataloader backed by explicit VLM DatasetInfo."""
    from torch.utils.data import DataLoader

    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    if dataset_info is None:
        raise ValueError("get_sparse_vlm_image_vqa_dataloader requires explicit VLM DatasetInfo.")
    if not isinstance(in_order, bool):
        raise TypeError(f"in_order must be a boolean, got {in_order!r}.")

    config = _resolve_vlm_vqa_sparse_config(config)
    persistent_workers = num_workers > 0
    if num_workers == 0:
        prefetch_factor = None
    packed_batch_size, output_segment_ids, enable_packing = _resolve_text_packing_settings(
        batch_size=batch_size,
        packed_batch_size=packed_batch_size,
        output_segment_ids=output_segment_ids,
    )
    resolved_pad_token_id = _resolve_text_padding_token_id(
        config=config,
        pad_token_id=pad_token_id,
        default_tokenizer_name=_VLM_VQA_DEFAULT_TOKENIZER_NAME,
    )
    resolved_text_vocab_size = _resolve_text_vocab_size(
        config=config,
        default_tokenizer_name=_VLM_VQA_DEFAULT_TOKENIZER_NAME,
    )
    resolved_vision_token_id = _resolve_text_vision_token_id(
        config=config,
        default_tokenizer_name=_VLM_VQA_DEFAULT_TOKENIZER_NAME,
    )
    resolved_vision_token_id_by_media_type = _resolve_text_vision_token_id_by_media_type(
        config=config,
        default_tokenizer_name=_VLM_VQA_DEFAULT_TOKENIZER_NAME,
    )

    return LazyCall(DataLoader)(
        dataset=LazyCall(_build_sparse_vlm_image_vqa_dataset)(
            dataset_name=dataset_name,
            is_train=True,
            config=config,
            max_seq_len=max_seq_len,
            dataset_info=dataset_info,
            pad_to_max_seq_len=not enable_packing,
            reject_thinking=reject_thinking,
            strip_thinking=strip_thinking,
            system_prompt=system_prompt,
            strip_original_system_prompt=strip_original_system_prompt,
            random_select_conversation=random_select_conversation,
            use_worker_local_python_rng=use_worker_local_python_rng,
            stateless_sample_python_rng_seed=stateless_sample_python_rng_seed,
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
            timestamp_without_end_url_patterns=timestamp_without_end_url_patterns,
            timestamp_subject_tracking_url_patterns=timestamp_subject_tracking_url_patterns,
            timestamp_caption_url_patterns=timestamp_caption_url_patterns,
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
        ),
        batch_size=batch_size,
        num_workers=num_workers,
        multiprocessing_context=_resolve_dataloader_multiprocessing_context(num_workers),
        prefetch_factor=prefetch_factor,
        shuffle=False,
        sampler=None,
        persistent_workers=persistent_workers,
        in_order=in_order,
        pin_memory=True,
        generator=LazyCall(create_rank_stable_dataloader_generator)(base_seed=worker_generator_base_seed),
        collate_fn=LazyCall(get_sparse_pack_collate_fn)(
            max_seq_len=max_seq_len,
            packed_batch_size=packed_batch_size,
            pad_token_id=resolved_pad_token_id,
            text_vocab_size=resolved_text_vocab_size,
            vision_token_id=resolved_vision_token_id,
            vision_token_id_by_media_type=resolved_vision_token_id_by_media_type,
            output_segment_ids=output_segment_ids,
            pad_to_max_seq_len=not enable_packing,
        ),
    )


def get_sparse_video_datacollection_dataloader(
    datacollection_name: str,
    object_store: str = "s3",
    batch_size: int = 4,
    num_workers: int = 8,
    prefetch_factor: int | None = 4,
    config: SparseDatasetConfig | None = None,
    max_seq_len: int = -1,
    dataset_resolution_type: str = "gt720p",
    split: str = "train",
    is_train: bool = True,
    is_production_database: bool = False,
    resolved_datasource_entries: list[dict[str, Any]] | None = None,
) -> LazyDict:
    """Get a sparse video dataloader backed by a recipe-system datacollection."""
    from torch.utils.data import DataLoader

    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_stack_collate_fn

    persistent_workers = num_workers > 0
    if num_workers == 0:
        prefetch_factor = None

    return LazyCall(DataLoader)(
        dataset=LazyCall(_build_sparse_video_dataset_from_datacollection)(
            datacollection_name=datacollection_name,
            object_store=object_store,
            is_train=is_train,
            dataset_resolution_type=dataset_resolution_type,
            config=config,
            split=split,
            is_production_database=is_production_database,
            resolved_datasource_entries=resolved_datasource_entries,
        ),
        batch_size=batch_size,
        num_workers=num_workers,
        multiprocessing_context=_resolve_dataloader_multiprocessing_context(num_workers),
        prefetch_factor=prefetch_factor,
        shuffle=False,
        sampler=None,
        persistent_workers=persistent_workers,
        pin_memory=True,
        collate_fn=LazyCall(get_sparse_stack_collate_fn)(
            collate_keys=[],
            concat_keys=["feats", "coords"],
            max_seq_len=max_seq_len,
        ),
    )


def get_joint_sparse_dataloader(
    image_dataset_name: str = "image_text_20260115",
    video_dataset_name: str = "video_rec_20260201",
    object_store: str = "s3",
    image_batch_size: int = 64,
    video_batch_size: int = 8,
    image_ratio: int = 4,
    video_ratio: int = 1,
    config: SparseDatasetConfig | None = None,
) -> LazyDict:
    """Get LazyCall config for joint image-video sparse dataloader.

    Uses IterativeJointDataLoader from cosmos/predict2.
    """
    IterativeJointDataLoader = _get_iterative_joint_dataloader_class()

    image_config = config or SparseDatasetConfig(patch_size=(1, 16, 16))
    video_config = SparseDatasetConfig(
        patch_size=(4, 16, 16),
        temporal_padding_to=4,
    )

    return LazyCall(IterativeJointDataLoader)(
        dataloaders={
            "image_data": {
                "dataloader": get_sparse_image_dataloader(
                    dataset_name=image_dataset_name,
                    object_store=object_store,
                    batch_size=image_batch_size,
                    config=image_config,
                ),
                "ratio": image_ratio,
            },
            "video_data": {
                "dataloader": get_sparse_video_dataloader(
                    dataset_name=video_dataset_name,
                    object_store=object_store,
                    batch_size=video_batch_size,
                    config=video_config,
                ),
                "ratio": video_ratio,
            },
        }
    )


# =============================================================================
# Evaluation Dataloaders
# =============================================================================


def get_imagenet_reconstruction_dataloader(
    data_path: Any,
    batch_size: int = 256,
    num_workers: int = 4,
    prefetch_factor: int | None = 4,
    config: SparseDatasetConfig | None = None,
    credentials: str | None = None,
    split_by_node: bool = True,
    include_keys: bool = False,
    shard_limit: int | None = None,
) -> LazyDict:
    """Get LazyCall config for ImageNet-style reconstruction dataloader.

    Args:
        data_path: WebDataset path, glob, manifest, or LazyCall resolving to one.
        batch_size: Batch size.
        num_workers: Number of workers.
        prefetch_factor: Number of batches to prefetch per worker.
        config: Sparse dataset configuration.
        credentials: Optional credential file for remote storage access.
        split_by_node: Whether to shard samples across distributed ranks.
        include_keys: Whether to preserve and collate ``__key__`` sample ids.
        shard_limit: Optional maximum number of shards to keep after expansion.

    Returns:
        LazyCall configuration for dataloader.
    """
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_stack_collate_fn
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        imagenet_reconstruction_process_fn,
    )
    from cosmos_framework.data.tokenizer.visual.webdataset import create_webdataset_dataloader

    config = config or SparseDatasetConfig()

    if num_workers == 0:
        prefetch_factor = None

    process_fn = LazyCall(imagenet_reconstruction_process_fn)(
        patch_size=list(config.patch_size),
        min_resolution=[256, 256],
        max_resolution=[256, 256],
        size_factor=config.size_factor,
        temporal_padding_to=config.temporal_padding_to,
        padding_type="zero",
        random_crop=False,
        random_resolution=False,
    )
    collate_keys = ["__key__"] if include_keys else []
    collate_fn = LazyCall(get_sparse_stack_collate_fn)(
        collate_keys=collate_keys,
        concat_keys=["feats", "coords"],
    )

    return LazyCall(create_webdataset_dataloader)(
        data_sources=[
            {
                "data_dir": data_path,
                "sampling_rate": 1.0,
                "process_fn": process_fn,
                "shard_limit": shard_limit,
            },
        ],
        collate_fn=collate_fn,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        resampled=False,
        shardshuffle=False,
        shuffle_size=0,
        credentials=credentials,
        split_by_node=split_by_node,
    )


def get_imagenet_dense_reconstruction_dataloader(
    data_path: Any,
    batch_size: int = 256,
    num_workers: int = 4,
    prefetch_factor: int | None = 4,
    config: SparseDatasetConfig | None = None,
    credentials: str | None = None,
    split_by_node: bool = True,
    include_keys: bool = False,
    shard_limit: int | None = None,
) -> LazyDict:
    """Get LazyCall config for dense ImageNet-style reconstruction dataloader."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_stack_collate_fn
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        imagenet_dense_reconstruction_process_fn,
    )
    from cosmos_framework.data.tokenizer.visual.webdataset import create_webdataset_dataloader

    config = config or SparseDatasetConfig()

    if num_workers == 0:
        prefetch_factor = None

    dense_patch_size = [1, int(config.patch_size[1]), int(config.patch_size[2])]
    process_fn = LazyCall(imagenet_dense_reconstruction_process_fn)(
        patch_size=dense_patch_size,
        min_resolution=[256, 256],
        max_resolution=[256, 256],
        size_factor=config.size_factor,
        temporal_padding_to=1,
        padding_type="zero",
        random_crop=False,
        random_resolution=False,
    )
    collate_keys = ["media"]
    if include_keys:
        collate_keys.append("__key__")
    collate_fn = LazyCall(get_sparse_stack_collate_fn)(
        collate_keys=collate_keys,
        concat_keys=[],
    )

    return LazyCall(create_webdataset_dataloader)(
        data_sources=[
            {
                "data_dir": data_path,
                "sampling_rate": 1.0,
                "process_fn": process_fn,
                "shard_limit": shard_limit,
            },
        ],
        collate_fn=collate_fn,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        resampled=False,
        shardshuffle=False,
        shuffle_size=0,
        credentials=credentials,
        split_by_node=split_by_node,
    )


def get_imagenet_train_reconstruction_dataloader(
    object_store: str = "gcp",
    batch_size: int = 256,
    num_workers: int = 4,
    prefetch_factor: int | None = 4,
    config: SparseDatasetConfig | None = None,
    local_cache: bool = True,
    local_cache_dir: str = "/tmp/imagenet_train_cache",
    split_by_node: bool = True,
    include_keys: bool = False,
) -> LazyDict:
    """Get LazyCall config for ImageNet-train reconstruction dataloader.

    This mirrors the ImageNet validation cache path but targets the ImageNet
    training split so iFID can build a local latent-bank reference set.

    Args:
        object_store: Object store ("gcp") - used for download source.
        batch_size: Batch size.
        num_workers: Number of workers.
        prefetch_factor: Number of batches to prefetch per worker.
        config: Sparse dataset configuration.
        local_cache: If True, auto-download and use a local cache.
        local_cache_dir: Local directory used for the ImageNet-train tar cache.
        split_by_node: Whether to shard samples across distributed ranks.
        include_keys: Whether to preserve and collate ``__key__`` sample ids.

    Returns:
        LazyCall configuration for dataloader.
    """
    config = config or SparseDatasetConfig()

    if num_workers == 0:
        prefetch_factor = None

    if local_cache:
        data_path = LazyCall(get_local_eval_dataset_glob)(
            dataset_name="imagenet1k_train",
            local_dir=local_cache_dir,
            glob_pattern="**/*.tar",
            object_store=object_store,
            num_workers=16,
        )
        credentials = None
    else:
        data_path = get_eval_dataset_path("imagenet1k_train", object_store)
        credentials = get_eval_credentials(object_store)

    return get_imagenet_reconstruction_dataloader(
        data_path=data_path,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        config=config,
        credentials=credentials,
        split_by_node=split_by_node,
        include_keys=include_keys,
    )


def get_imagenet_val_dataloader(
    object_store: str = "gcp",
    batch_size: int = 256,
    num_workers: int = 4,
    prefetch_factor: int | None = 4,
    config: SparseDatasetConfig | None = None,
    include_labels: bool = True,
    local_cache: bool = True,
    split_by_node: bool = True,
    shard_limit: int | None = None,
    credentials: str | None = None,
    include_keys: bool = False,
    strict_local_cache: bool = False,
) -> LazyDict:
    """Get LazyCall config for ImageNet validation dataloader.

    By default, automatically downloads and caches ImageNet validation data
    locally for fast validation. Data is cached in /tmp/imagenet_val_cache.

    Args:
        object_store: Object store ("gcp") - used for download source
        batch_size: Batch size
        num_workers: Number of workers
        prefetch_factor: Number of batches to prefetch per worker
        config: Sparse dataset configuration
        include_labels: Whether to include labels (for zeroshot) or not (for reconstruction)
        local_cache: If True, auto-download and use local cache (default).
            If False, stream directly from cloud (slow).
        split_by_node: Whether to shard samples across distributed ranks.
        shard_limit: Optional maximum number of shards to keep after expansion.
        credentials: Optional credential file for cache population or remote streaming.
        include_keys: Whether batches preserve and collate ``__key__`` sample ids.
        strict_local_cache: Whether cache population must fail instead of accepting
            unverified local TARs when remote listing is unavailable.

    Returns:
        LazyCall configuration for dataloader

    Example:
        # Default: auto-downloads to local cache on first run
        dataloader = get_imagenet_val_dataloader(object_store="gcp")

        # Disable local caching, streams from cloud
        dataloader = get_imagenet_val_dataloader(object_store="gcp", local_cache=False)
    """
    from cosmos_framework.data.tokenizer.visual.cache import resolve_tokenizer_cache_dir
    from cosmos_framework.data.tokenizer.visual.collate import (
        get_imagenet_zeroshot_collate_fn,
    )
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
        imagenet_zeroshot_process_fn,
    )
    from cosmos_framework.data.tokenizer.visual.webdataset import create_webdataset_dataloader

    config = config or SparseDatasetConfig()

    # Default local cache directory. Benchmark jobs point this at their shared
    # PVC so independently scheduled task shards reuse one complete download.
    default_cache_dir = resolve_tokenizer_cache_dir("imagenet", "/tmp/imagenet_val_cache")

    # PyTorch rejects prefetch_factor when multiprocessing is disabled.
    if num_workers == 0:
        prefetch_factor = None

    # Determine data path and credentials
    if local_cache:
        local_data_kwargs: dict[str, Any] = {
            "dataset_name": "imagenet1k_val",
            "local_dir": default_cache_dir,
            "glob_pattern": "**/*.tar",
            "object_store": object_store,
            "num_workers": 16,
        }
        if credentials is not None:
            local_data_kwargs["credentials_path"] = credentials
        if strict_local_cache:
            local_data_kwargs["strict_cache"] = True
        data_path = LazyCall(get_local_eval_dataset_glob)(**local_data_kwargs)
        dataloader_credentials = None
    else:
        # Use cloud storage directly
        data_path = get_eval_dataset_path("imagenet1k_val", object_store)
        dataloader_credentials = credentials or get_eval_credentials(object_store)

    if include_labels:
        # Use LazyCall to defer instantiation
        process_fn = LazyCall(imagenet_zeroshot_process_fn)(
            patch_size=list(config.patch_size),
            min_resolution=list(config.min_resolution),
            max_resolution=list(config.max_resolution),
            size_factor=config.size_factor,
            temporal_padding_to=config.temporal_padding_to,
            padding_type="zero",
            # The numeric zero-based class ID is canonical. Human-readable
            # clip_label strings collapse distinct ImageNet synsets.
            label_json_key="id",
        )
        # Use zeroshot collate that handles string labels
        collate_fn = LazyCall(get_imagenet_zeroshot_collate_fn)(
            concat_keys=["feats", "coords"],
            include_keys=include_keys,
        )
    else:
        return get_imagenet_reconstruction_dataloader(
            data_path=data_path,
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            config=config,
            credentials=dataloader_credentials,
            split_by_node=split_by_node,
            include_keys=include_keys,
            shard_limit=shard_limit,
        )

    return LazyCall(create_webdataset_dataloader)(
        data_sources=[
            {
                "data_dir": data_path,
                "sampling_rate": 1.0,
                "process_fn": process_fn,
                "shard_limit": shard_limit,
            },
        ],
        collate_fn=collate_fn,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        resampled=False,
        shardshuffle=False,  # Disable shard shuffling for reproducible validation
        shuffle_size=0,  # Disable sample shuffling for reproducible validation
        credentials=dataloader_credentials,
        split_by_node=split_by_node,
    )


def get_coco_retrieval_val_dataloader(
    object_store: str = "gcp",
    batch_size: int = 64,
    num_workers: int = 4,
    prefetch_factor: int | None = 4,
    config: SparseDatasetConfig | None = None,
    local_cache: bool = True,
    split: str = "val",
) -> LazyDict:
    """Get LazyCall config for COCO retrieval validation dataloader.

    Uses WebDataset format (TAR files with paired image+JSON).
    By default, automatically downloads and caches COCO data locally for fast validation.

    Args:
        object_store: Object store ("gcp") - used for download source
        batch_size: Batch size
        num_workers: Number of workers
        prefetch_factor: Number of batches to prefetch per worker
        config: Sparse dataset configuration
        local_cache: If True, auto-download and use local cache (default).
            If False, stream directly from cloud (slow).
        split: Which split to use - "val" (Karpathy val, 5000 images) or
            "test" (Karpathy test, 5000 images). Default is "val".

    Returns:
        LazyCall configuration for dataloader

    Example:
        # Default: uses Karpathy val split for training validation
        dataloader = get_coco_retrieval_val_dataloader(object_store="gcp")

        # Use Karpathy test split for final evaluation
        dataloader = get_coco_retrieval_val_dataloader(object_store="gcp", split="test")
    """
    from cosmos_framework.data.tokenizer.visual.cache import resolve_tokenizer_cache_dir
    from cosmos_framework.data.tokenizer.visual.coco_retrieval import (
        get_coco_retrieval_dataloader,
    )

    config = config or SparseDatasetConfig(
        patch_size=(4, 16, 16),
        temporal_padding_to=4,
    )

    # Default local cache directory. Benchmark jobs point this at their shared
    # PVC so independently scheduled task shards reuse one complete download.
    default_cache_dir = resolve_tokenizer_cache_dir("coco", "/tmp/coco_retrieval_cache")

    # Determine dataset name based on split
    dataset_name = "coco_retrieval" if split == "test" else "coco_retrieval_val"

    # Determine data path and credentials
    if local_cache:
        data_path = LazyCall(get_local_eval_dataset_glob)(
            dataset_name=dataset_name,
            local_dir=f"{default_cache_dir}/{split}",
            glob_pattern="*.tar",
            object_store=object_store,
            num_workers=16,
            strict_cache=True,
        )
        credentials = None
    else:
        # Use cloud storage directly
        data_path = get_eval_dataset_path(dataset_name, object_store)
        credentials = get_eval_credentials(object_store)

    return LazyCall(get_coco_retrieval_dataloader)(
        data_dir=data_path,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        patch_size=list(config.patch_size),
        min_resolution=list(config.min_resolution),
        max_resolution=list(config.max_resolution),
        size_factor=config.size_factor,
        temporal_padding_to=config.temporal_padding_to,
        text_context_length=config.text_context_length,
        tokenizer_name=config.tokenizer_name,
        tokenizer_revision=config.tokenizer_revision,
        tokenizer_snapshot_path=config.tokenizer_snapshot_path,
        json_text_key="captions",
        credentials=credentials,
        local_cache=local_cache,
    )

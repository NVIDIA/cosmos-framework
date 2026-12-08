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

"""WebDataset factory functions for sparse tensor dataloaders.

Provides LazyCall-compatible factory functions for creating WebDataset pipelines.
No registry pattern - just simple functions that return dataloaders.

Example usage with LazyCall:
    ```python
    from imaginaire.lazy_config import LazyCall as L
    from projects.cosmos3.tokenizer.uniae.datasets.webdataset import (
        create_webdataset_dataloader,
    )
    from projects.cosmos3.tokenizer.uniae.datasets.sparse_preprocessors import (
        keep_aspect_ratio_image_process_fn,
    )
    from projects.cosmos3.tokenizer.uniae.datasets.collate import (
        get_sparse_stack_collate_fn,
    )

    train_dataloader = L(create_webdataset_dataloader)(
        data_sources=[
            dict(
                data_dir="s3://bucket/shards/{00000..00100}.tar",
                sampling_rate=1.0,
                process_fn=L(keep_aspect_ratio_image_process_fn)(
                    patch_size=(1, 16, 16),
                    min_resolution=(128, 128),
                    max_resolution=(384, 384),
                ),
            ),
        ],
        collate_fn=L(get_sparse_stack_collate_fn)(
            collate_keys=["text_inputs", "text_targets"],
            concat_keys=["feats", "coords"],
        ),
        batch_size=64,
        num_workers=4,
    )
    ```
"""

import fnmatch
import json
import logging
import os
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import parse_qsl, urlparse

import braceexpand
import torch
import webdataset as wds

from cosmos_framework.data.tokenizer.visual.data_utils import RandomMix
from cosmos_framework.data.tokenizer.visual.dataloader_context import (
    resolve_dataloader_multiprocessing_context,
)
from cosmos_framework.data.tokenizer.visual.tokenizer_data_sources import (
    get_local_eval_dataset_identity,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from omegaconf import DictConfig

    HAS_OMEGACONF = True
except ImportError:
    HAS_OMEGACONF = False
    DictConfig = None


def _resolve_multiprocessing_context(num_workers: int) -> str | None:
    """Return the multiprocessing context for WebDataset workers."""
    return resolve_dataloader_multiprocessing_context(num_workers)


def _get_s3_client(credentials: str | None = None) -> Any:
    """Create a boto3 S3 client with optional credentials.

    Args:
        credentials: Path to credentials JSON file with keys:
            - endpoint_url (optional)
            - aws_access_key_id
            - aws_secret_access_key

    Returns:
        boto3 S3 client
    """
    import boto3

    if credentials is not None:
        credentials_dict = json.load(open(credentials, "r"))
        return boto3.client(
            "s3",
            endpoint_url=credentials_dict.get("endpoint_url"),
            aws_access_key_id=credentials_dict.get("aws_access_key_id"),
            aws_secret_access_key=credentials_dict.get("aws_secret_access_key"),
        )
    return boto3.client("s3")


def glob_s3_uri(uri_pattern: str, credentials: str | None = None) -> list[str]:
    """Glob S3 objects matching a URI pattern.

    Args:
        uri_pattern: S3 URI pattern, e.g., 's3://bucket-name/prefix/**/*.tar'.
        credentials: Path to credentials JSON file.

    Returns:
        List of matching S3 URIs sorted alphabetically.
    """
    parsed = urlparse(uri_pattern)
    if parsed.scheme != "s3":
        raise ValueError(f"URI not s3-compliant: {uri_pattern}")

    bucket = parsed.netloc
    key_pattern = parsed.path.lstrip("/")

    # Extract prefix before the first wildcard
    prefix = key_pattern.split("*", 1)[0]

    client = _get_s3_client(credentials)
    matching_keys = []

    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if fnmatch.fnmatch(key, key_pattern):
                matching_keys.append(f"s3://{bucket}/{key}")

    return sorted(matching_keys)


def generate_presigned_url(uri: str, credentials: str | None = None, expiry_s: int = 86400) -> str:
    """Generate a presigned URL for an S3 object.

    Args:
        uri: S3 URI, e.g., 's3://bucket-name/path/to/file.tar'.
        credentials: Path to credentials JSON file.
        expiry_s: URL expiration time in seconds (default: 24 hours).

    Returns:
        Presigned HTTPS URL.
    """
    parsed = urlparse(uri)
    bucket = parsed.netloc
    key = parsed.path.lstrip("/")

    client = _get_s3_client(credentials)
    return client.generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket, "Key": key},
        ExpiresIn=expiry_s,
    )


@dataclass
class WebDatasetConfig:
    """Configuration for WebDataset pipeline."""

    shardshuffle: bool = True
    shuffle_size: int = 100
    cache_dir: str = field(default_factory=lambda: os.environ.get("TMPDIR", "/tmp"))
    cache_size: float = 3e11
    empty_check: bool = False
    resampled: bool = True
    fail_on_error: bool | None = None


def _resolve_pipeline_reliability(config: WebDatasetConfig) -> tuple[Callable[[Exception], bool], bool]:
    """Return the error handler and empty-check policy for one pipeline.

    Finite pipelines are evaluation-like and must not turn data failures into
    partial metrics. Individual node/worker partitions may still be empty when
    there are fewer shards than consumers, so the partition-local WebDataset
    empty check stays disabled unless explicitly requested.
    """
    fail_on_error = not config.resampled if config.fail_on_error is None else config.fail_on_error
    handler = wds.reraise_exception if fail_on_error else wds.warn_and_continue
    return handler, config.empty_check


def _is_fixed_expiry_presigned_url(url: str) -> bool:
    """Return whether a URL carries a fixed-expiry object-store signature."""
    query_keys = {key.casefold() for key, _ in parse_qsl(urlparse(url).query, keep_blank_values=True)}
    signature_keys = {"signature", "x-amz-signature", "x-goog-signature"}
    expiry_keys = {"expires", "x-amz-expires", "x-goog-expires"}
    return bool(query_keys & signature_keys) and bool(query_keys & expiry_keys)


def parse_data_dir(
    data_dir: str | list[str],
    shuffle: bool = False,
    credentials: str | None = None,
    expiry_s: int = 86400,
    shard_limit: int | None = None,
) -> list[str]:
    """Parse data directory into list of shard URLs.

    Args:
        data_dir: Data directory path, brace expression, glob pattern, or JSON file path.
            - If ends with .json, reads shard list from the JSON file.
            - If contains '*', uses S3 glob to find matching files.
            - Otherwise, uses braceexpand to expand the path.
        shuffle: Whether to shuffle the shards.
        credentials: Path to S3 credentials JSON file for presigned URLs.
        expiry_s: Presigned URL expiration time in seconds (default: 24 hours).
        shard_limit: Optional maximum number of shards to keep after expansion.

    Returns:
        List of shard URLs (presigned URLs for S3, local paths otherwise).
    """
    if isinstance(data_dir, str) and data_dir.endswith(".json"):
        # Handle wdinfo.json format
        if data_dir.startswith("s3://"):
            # Download JSON from S3
            client = _get_s3_client(credentials)
            parsed = urlparse(data_dir)
            bucket = parsed.netloc
            key = parsed.path.lstrip("/")
            response = client.get_object(Bucket=bucket, Key=key)
            metadata = json.loads(response["Body"].read())
        else:
            with open(data_dir, "r", encoding="utf-8") as file:
                metadata = json.load(file)

        tar_files = metadata["tar_file_list"]
        if tar_files and tar_files[0].startswith("s3://") and credentials:
            shards = [generate_presigned_url(f, credentials, expiry_s) for f in tar_files]
        else:
            shards = tar_files
        if shuffle:
            import random

            random.shuffle(shards)
        return shards[:shard_limit] if shard_limit is not None else shards

    if not isinstance(data_dir, list):
        data_dir = [data_dir]

    shards = []
    for r in data_dir:
        if "*" in r and r.startswith("s3://"):
            # S3 glob pattern - find matching files and generate presigned URLs
            matching_files = glob_s3_uri(r, credentials)
            logger.info(f"Found {len(matching_files)} files matching {r}")
            if credentials:
                shards.extend([generate_presigned_url(f, credentials, expiry_s) for f in matching_files])
            else:
                shards.extend(matching_files)
        elif r.startswith("s3://"):
            # S3 path with brace expansion
            expanded = list(braceexpand.braceexpand(r))
            if credentials:
                shards.extend([generate_presigned_url(f, credentials, expiry_s) for f in expanded])
            else:
                shards.extend(expanded)
        elif "*" in r:
            # Local glob pattern - use glob to find matching files
            import glob as glob_module

            matching_files = sorted(glob_module.glob(r, recursive=True))
            logger.info(f"Found {len(matching_files)} local files matching {r}")
            shards.extend(matching_files)
        else:
            # Local path with brace expansion
            shards.extend(braceexpand.braceexpand(r))

    if shuffle:
        import random

        random.shuffle(shards)
    if shard_limit is not None:
        shards = shards[:shard_limit]
    return shards


def _require_nonempty_shards(shards: list[str], *, data_dir: str | list[str]) -> list[str]:
    """Reject a globally empty shard manifest before rank and worker splitting."""
    if len(shards) == 0:
        raise ValueError(f"No WebDataset shards resolved from data_dir={data_dir!r}.")
    return shards


def safe_process_wrapper(process_fn: Callable[[Any], Any], source_name: str = "unknown") -> Callable[[Any], Any]:
    """Wrapper to safely execute process function with logging.

    Args:
        process_fn: The processing function to wrap.
        source_name: Name of the data source for logging.

    Returns:
        Wrapped processing function.
    """

    def wrapped_process_fn(sample: Any) -> Any:
        try:
            sample_info = {}
            if hasattr(sample, "keys"):
                sample_info["keys"] = list(sample.keys())
            if "__key__" in sample:
                sample_info["key"] = sample["__key__"]
            if "__url__" in sample:
                sample_info["url"] = sample["__url__"]

            result = process_fn(sample)
            return result

        except Exception as e:
            error_info = {
                "source": source_name,
                "sample_info": sample_info,
                "error": str(e),
                "traceback": traceback.format_exc(),
            }
            logger.error(f"Error processing sample: {error_info}")
            raise e

    return wrapped_process_fn


def _instantiate_lazy_value(value: Any) -> Any:
    """Instantiate one lazy-config value if needed."""
    from cosmos_framework.configs.core import LazyDict, instantiate

    if isinstance(value, LazyDict):
        return instantiate(value)
    if HAS_OMEGACONF and isinstance(value, DictConfig):
        return instantiate(value)
    if isinstance(value, dict) and "_target_" in value:
        return instantiate(value)
    return value


def create_webdataset_pipeline(
    data_dir: str,
    process_fn: Callable,
    config: WebDatasetConfig | None = None,
    credentials: str | None = None,
    split_by_node: bool = True,
    shard_limit: int | None = None,
) -> wds.WebDataset:
    """Create a WebDataset pipeline for a single data source.

    Args:
        data_dir: Path to the data directory, brace expression, or glob pattern.
        process_fn: Processing function to apply to each sample.
        config: WebDataset configuration. Uses defaults if not provided.
        credentials: Path to S3 credentials JSON file for presigned URLs.
        split_by_node: Whether to shard samples across distributed ranks.
        shard_limit: Optional maximum number of shards to keep after expansion.

    Returns:
        WebDataset pipeline.
    """
    if config is None:
        config = WebDatasetConfig()

    shards = _require_nonempty_shards(
        parse_data_dir(data_dir, credentials=credentials, shard_limit=shard_limit),
        data_dir=data_dir,
    )
    if config.resampled and any(_is_fixed_expiry_presigned_url(shard) for shard in shards):
        raise ValueError(
            "resampled=True cannot use fixed-expiry presigned shard URLs because they can expire during an "
            "unbounded run. Use renewable or non-expiring object-store access, or set resampled=False."
        )
    os.makedirs(config.cache_dir, exist_ok=True)

    safe_process_fn = safe_process_wrapper(process_fn, data_dir)
    nodesplitter = wds.split_by_node if split_by_node else wds.shardlists.single_node_only
    handler, empty_check = _resolve_pipeline_reliability(config)

    pipeline = wds.WebDataset(
        shards,
        handler=handler,
        nodesplitter=nodesplitter,
        cache_dir=config.cache_dir,
        cache_size=config.cache_size,
        shardshuffle=config.shardshuffle,
        empty_check=empty_check,
        resampled=config.resampled,
    )

    # Only apply shuffle if shuffle_size > 0
    if config.shuffle_size > 0:
        pipeline = pipeline.shuffle(config.shuffle_size)

    return pipeline.decode(handler=handler).map(safe_process_fn, handler=handler)


def create_webdataset_dataloader(
    data_sources: list[dict],
    collate_fn: Callable,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int | None = None,
    persistent_workers: bool = False,
    pin_memory: bool = False,
    shardshuffle: bool = True,
    shuffle_size: int = 100,
    cache_dir: str | None = None,
    cache_size: float = 3e11,
    empty_check: bool = False,
    resampled: bool = True,
    credentials: str | None = None,
    split_by_node: bool = True,
    fail_on_error: bool | None = None,
) -> torch.utils.data.DataLoader:
    """Create a DataLoader with WebDataset pipelines for multiple data sources.

    This is the main factory function for creating dataloaders. It supports
    multiple data sources with different processing functions and sampling rates.

    Args:
        data_sources: List of data source configurations. Each dict should contain:
            - data_dir: Path to the data directory (supports brace expansion, glob patterns)
            - sampling_rate: Probability of sampling from this source
            - process_fn: Processing function (callable) for this source
            - credentials: (optional) Override credentials for this source
            - shard_limit: (optional) Maximum number of shards to keep after expansion
        collate_fn: Collate function for batching.
        batch_size: Batch size.
        num_workers: Number of data loading workers.
        prefetch_factor: Number of batches to prefetch per worker.
        persistent_workers: Whether to keep workers alive between epochs.
        pin_memory: Whether to pin memory for faster GPU transfer.
        shardshuffle: Whether to shuffle shards.
        shuffle_size: Buffer size for sample shuffling.
        cache_dir: Directory for caching shards.
        cache_size: Maximum cache size in bytes.
        empty_check: Whether WebDataset should reject an empty local partition.
            Defaults to False because valid rank/worker partitions may receive no
            shard; the global shard manifest is validated separately.
        resampled: Whether to resample shards infinitely.
        credentials: Path to S3 credentials JSON file (default for all sources).
        split_by_node: Whether to shard samples across distributed ranks.
        fail_on_error: Whether shard, decode, and processing errors should abort.
            Defaults to True for finite evaluation and False for resampled training.

    Returns:
        PyTorch DataLoader.

    Example:
        ```python
        dataloader = create_webdataset_dataloader(
            data_sources=[
                dict(
                    data_dir="s3://bucket/images/{00000..00100}.tar",
                    sampling_rate=0.7,
                    process_fn=keep_aspect_ratio_image_process_fn(
                        patch_size=(1, 16, 16),
                    ),
                ),
                dict(
                    data_dir="s3://bucket/videos/{00000..00050}.tar",
                    sampling_rate=0.3,
                    process_fn=keep_aspect_ratio_video_process_fn(
                        patch_size=(4, 16, 16),
                    ),
                ),
            ],
            collate_fn=get_sparse_stack_collate_fn(),
            batch_size=64,
            num_workers=4,
        )
        ```
    """
    if cache_dir is None:
        cache_dir = os.environ.get("TMPDIR", "/tmp")

    config = WebDatasetConfig(
        shardshuffle=shardshuffle,
        shuffle_size=shuffle_size,
        cache_dir=cache_dir,
        cache_size=cache_size,
        empty_check=empty_check,
        resampled=resampled,
        fail_on_error=fail_on_error,
    )

    datasets = []
    probabilities = []
    evaluation_dataset_identities: list[dict[str, object]] = []

    for source_config in data_sources:
        # Instantiate process_fn if it's a LazyCall config, DictConfig, or dict with _target_
        process_fn = _instantiate_lazy_value(source_config["process_fn"])
        # Check if process_fn is callable after instantiation
        if not callable(process_fn):
            raise TypeError(
                f"process_fn must be callable, got {type(process_fn)}. "
                f"If using LazyCall, make sure _target_ is set correctly."
            )

        resolved_data_dir = _instantiate_lazy_value(source_config["data_dir"])
        pipeline_kwargs = {
            "data_dir": resolved_data_dir,
            "process_fn": process_fn,
            "config": config,
            "credentials": source_config.get("credentials", credentials),
            "split_by_node": source_config.get("split_by_node", split_by_node),
        }
        if "shard_limit" in source_config:
            pipeline_kwargs["shard_limit"] = source_config.get("shard_limit")

        if isinstance(resolved_data_dir, str) and not resampled and not shardshuffle and shuffle_size == 0:
            dataset_identity = get_local_eval_dataset_identity(
                resolved_data_dir,
                shard_limit=source_config.get("shard_limit"),
            )
            if dataset_identity is not None:
                evaluation_dataset_identities.append(dataset_identity)

        dataset = create_webdataset_pipeline(**pipeline_kwargs)
        datasets.append(dataset)
        probabilities.append(source_config.get("sampling_rate", 1.0))

    if len(datasets) == 1:
        mixed_dataset = datasets[0]
    else:
        mixed_dataset = RandomMix(datasets, probabilities, batch_size=batch_size)

    # Instantiate collate_fn if it's a LazyCall config or DictConfig
    collate_fn = _instantiate_lazy_value(collate_fn)

    dataloader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers,
    }
    multiprocessing_context = _resolve_multiprocessing_context(num_workers)
    if multiprocessing_context is not None:
        dataloader_kwargs["multiprocessing_context"] = multiprocessing_context
    if prefetch_factor is not None:
        dataloader_kwargs["prefetch_factor"] = prefetch_factor

    dataloader = torch.utils.data.DataLoader(
        mixed_dataset,
        collate_fn=collate_fn,
        **dataloader_kwargs,
    )
    if evaluation_dataset_identities:
        dataloader.evaluation_dataset_identities = evaluation_dataset_identities
        if len(evaluation_dataset_identities) == 1:
            dataloader.evaluation_dataset_identity = evaluation_dataset_identities[0]
    return dataloader


def create_single_source_dataloader(
    data_dir: str,
    process_fn: Callable,
    collate_fn: Callable,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int | None = None,
    persistent_workers: bool = False,
    pin_memory: bool = False,
    shardshuffle: bool = True,
    shuffle_size: int = 100,
    cache_dir: str | None = None,
    cache_size: float = 3e11,
    empty_check: bool = False,
    resampled: bool = True,
    credentials: str | None = None,
    split_by_node: bool = True,
    fail_on_error: bool | None = None,
) -> torch.utils.data.DataLoader:
    """Create a DataLoader for a single data source.

    Simplified version of create_webdataset_dataloader for single source.

    Args:
        data_dir: Path to the data directory.
        process_fn: Processing function for samples.
        collate_fn: Collate function for batching.
        batch_size: Batch size.
        num_workers: Number of data loading workers.
        prefetch_factor: Number of batches to prefetch per worker.
        persistent_workers: Whether to keep workers alive between epochs.
        pin_memory: Whether to pin memory for faster GPU transfer.
        shardshuffle: Whether to shuffle shards.
        shuffle_size: Buffer size for sample shuffling.
        cache_dir: Directory for caching shards.
        cache_size: Maximum cache size in bytes.
        empty_check: Whether WebDataset should reject an empty local partition.
            Defaults to False because valid rank/worker partitions may receive no
            shard; the global shard manifest is validated separately.
        resampled: Whether to resample shards infinitely.
        credentials: Path to S3 credentials JSON file.
        split_by_node: Whether to shard samples across distributed ranks.
        fail_on_error: Whether shard, decode, and processing errors should abort.
            Defaults to True for finite evaluation and False for resampled training.

    Returns:
        PyTorch DataLoader.
    """
    return create_webdataset_dataloader(
        data_sources=[
            dict(
                data_dir=data_dir,
                sampling_rate=1.0,
                process_fn=process_fn,
            )
        ],
        collate_fn=collate_fn,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
        shardshuffle=shardshuffle,
        shuffle_size=shuffle_size,
        cache_dir=cache_dir,
        cache_size=cache_size,
        empty_check=empty_check,
        resampled=resampled,
        fail_on_error=fail_on_error,
        credentials=credentials,
        split_by_node=split_by_node,
    )

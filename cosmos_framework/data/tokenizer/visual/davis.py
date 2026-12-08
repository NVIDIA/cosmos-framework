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

"""DAVIS image reconstruction dataset for offline tokenizer evaluation."""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as tvf

from cosmos_framework.data.tokenizer.visual.cache import resolve_tokenizer_cache_dir
from cosmos_framework.data.tokenizer.visual.collate import get_sparse_stack_collate_fn
from cosmos_framework.data.tokenizer.visual.dataloader_context import (
    resolve_dataloader_multiprocessing_context,
)
from cosmos_framework.data.tokenizer.visual.dataset_identity import build_dataset_identity
from cosmos_framework.data.tokenizer.visual.dataset_provider import SparseDatasetConfig
from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import process_image
from cosmos_framework.data.tokenizer.visual.tokenizer_data_sources import get_eval_credentials

DEFAULT_DAVIS_BUCKET = os.environ.get("COSMOS_TOKENIZER_BENCHMARK_BUCKET", "")
DEFAULT_DAVIS_PREFIX = "datasets/DAVIS_images/"
DEFAULT_DAVIS_CACHE_DIR = "/tmp/davis_recon_cache"
DAVIS_480P_IMAGE_SIZE = (480, 864)
DAVIS_720P_IMAGE_SIZE = (720, 1280)
DEFAULT_DAVIS_IMAGE_SIZE = DAVIS_720P_IMAGE_SIZE


def _get_davis_s3_client(credentials_path: str) -> Any:
    """Build an S3 client for DAVIS image access."""
    import boto3

    with open(credentials_path, "r") as handle:
        credentials = json.load(handle)

    return boto3.client(
        "s3",
        endpoint_url=credentials.get("endpoint_url"),
        aws_access_key_id=credentials.get("aws_access_key_id"),
        aws_secret_access_key=credentials.get("aws_secret_access_key"),
    )


def _list_davis_keys(client: Any, bucket: str, prefix: str) -> list[str]:
    """List all DAVIS image keys under one prefix."""
    keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = str(obj["Key"])
            if key.lower().endswith((".jpg", ".jpeg", ".png")):
                keys.append(key)
    return sorted(keys)


def _davis_cache_manifest_path(cache_dir: str) -> str:
    """Return the DAVIS cache manifest path."""
    return os.path.join(cache_dir, ".davis_cache_manifest.json")


@contextmanager
def _davis_cache_lock(cache_dir: str) -> Any:
    """Serialize local DAVIS cache population across local processes."""
    import fcntl

    os.makedirs(cache_dir, exist_ok=True)
    lock_path = os.path.join(cache_dir, ".davis_cache.lock")
    with open(lock_path, "w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _read_davis_cache_manifest(cache_dir: str) -> dict[str, Any] | None:
    """Read the DAVIS cache manifest if it exists and is valid."""
    manifest_path = _davis_cache_manifest_path(cache_dir)
    if not os.path.exists(manifest_path):
        return None

    try:
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None

    return manifest if isinstance(manifest, dict) else None


def _write_davis_cache_manifest(
    cache_dir: str,
    *,
    bucket: str,
    prefix: str,
    keys: list[str],
    max_keys: int | None,
) -> None:
    """Write the DAVIS cache completion manifest."""
    manifest_path = _davis_cache_manifest_path(cache_dir)
    tmp_manifest_path = f"{manifest_path}.tmp"
    files: dict[str, dict[str, int | str]] = {}
    for key in keys:
        relative_path = _relative_davis_key_path(key, prefix)
        local_path = os.path.join(cache_dir, relative_path)
        size_bytes = os.path.getsize(local_path)
        if size_bytes <= 0:
            raise ValueError(f"DAVIS cache contains an empty image: {local_path!r}.")
        files[key] = {
            "relative_path": relative_path,
            "size_bytes": size_bytes,
            "sha256": _sha256_davis_file(local_path),
        }
    manifest = {
        "schema_version": 2,
        "bucket": bucket,
        "prefix": prefix,
        "key_count": len(keys),
        "selected_keys": list(keys),
        "files": files,
        "max_keys": max_keys,
        "key_selection": "uniform_v1" if max_keys is not None else None,
        "written_at_unix": time.time(),
    }
    with open(tmp_manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_manifest_path, manifest_path)


def _relative_davis_key_path(key: str, prefix: str) -> str:
    """Return the cache-relative path for one DAVIS key."""
    normalized_prefix = prefix if prefix.endswith("/") else f"{prefix}/"
    if key.startswith(normalized_prefix):
        return key[len(normalized_prefix) :]
    return os.path.basename(key)


def _sha256_davis_file(path: str) -> str:
    """Hash one cached DAVIS image without loading it into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _build_davis_dataset_identity(cache_dir: str, local_paths: list[str]) -> dict[str, object]:
    """Return a content identity for the exact selected DAVIS image bytes."""
    manifest = _read_davis_cache_manifest(cache_dir)
    if manifest is None or manifest.get("schema_version") != 2:
        raise RuntimeError(f"DAVIS cache is missing its content manifest: {cache_dir!r}.")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise RuntimeError(f"DAVIS cache has an invalid content manifest: {cache_dir!r}.")
    entries_by_relative_path = {
        entry.get("relative_path"): {
            "key": key,
            "relative_path": entry.get("relative_path"),
            "size_bytes": entry.get("size_bytes"),
            "sha256": entry.get("sha256"),
        }
        for key, entry in files.items()
        if isinstance(key, str) and isinstance(entry, dict) and isinstance(entry.get("relative_path"), str)
    }
    selected_entries: list[dict[str, object]] = []
    for local_path in local_paths:
        relative_path = os.path.relpath(local_path, cache_dir).replace(os.sep, "/")
        entry = entries_by_relative_path.get(relative_path)
        if entry is None:
            raise RuntimeError(f"Selected DAVIS image {relative_path!r} is absent from the cache manifest.")
        if _sha256_davis_file(local_path) != entry["sha256"]:
            raise RuntimeError(f"Selected DAVIS image changed while resolving its identity: {relative_path!r}.")
        selected_entries.append(entry)
    selected_entries.sort(key=lambda entry: str(entry["key"]))
    selected_files_sha256 = hashlib.sha256(
        json.dumps(selected_entries, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return build_dataset_identity(
        "davis_selected_images_v1",
        bucket=manifest.get("bucket"),
        prefix=manifest.get("prefix"),
        selection=manifest.get("key_selection") or "full_sorted_v1",
        selected_file_count=len(selected_entries),
        selected_files_sha256=selected_files_sha256,
    )


def _select_uniformly_spaced_keys(keys: list[str], limit: int) -> list[str]:
    """Select a deterministic view spanning the complete sorted DAVIS key list."""
    if limit <= 0:
        raise ValueError(f"DAVIS key limit must be positive, got {limit}.")
    if len(keys) <= limit:
        return list(keys)
    if limit == 1:
        return [keys[len(keys) // 2]]
    last_index = len(keys) - 1
    return [keys[(sample_index * last_index) // (limit - 1)] for sample_index in range(limit)]


def _download_davis_to_cache(
    client: Any,
    *,
    bucket: str,
    prefix: str,
    keys: list[str],
    cache_dir: str,
    num_workers: int = 8,
) -> list[str]:
    """Download DAVIS images to a local cache, preserving relative paths."""

    def _download_one(key: str) -> str:
        relative_path = _relative_davis_key_path(key, prefix)
        local_path = os.path.join(cache_dir, relative_path)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        response = client.get_object(Bucket=bucket, Key=key)
        payload = response["Body"].read()
        if not payload:
            raise ValueError(f"Downloaded empty DAVIS image for {key!r}.")
        tmp_local_path = f"{local_path}.tmp"
        try:
            with open(tmp_local_path, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_local_path, local_path)
        finally:
            if os.path.exists(tmp_local_path):
                os.remove(tmp_local_path)
        return local_path

    local_paths: list[str] = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        future_map = {executor.submit(_download_one, key): key for key in keys}
        for future in as_completed(future_map):
            local_paths.append(future.result())
    return sorted(local_paths)


def _ensure_davis_local_cache(
    *,
    bucket: str,
    prefix: str,
    credentials_path: str,
    cache_dir: str,
    num_workers: int = 8,
    max_keys: int | None = None,
) -> list[str]:
    """Ensure the DAVIS local cache exists and return sorted local image paths."""
    if max_keys is not None and max_keys <= 0:
        raise ValueError(f"DAVIS cache max_keys must be positive, got {max_keys}.")
    with _davis_cache_lock(cache_dir):
        manifest = _read_davis_cache_manifest(cache_dir)
        if (
            manifest is not None
            and manifest.get("schema_version") == 2
            and manifest.get("bucket") == bucket
            and manifest.get("prefix") == prefix
            and manifest.get("max_keys") == max_keys
            and manifest.get("key_selection") == ("uniform_v1" if max_keys is not None else None)
        ):
            expected_key_count = int(manifest.get("key_count", 0))
            selected_keys = manifest.get("selected_keys")
            files = manifest.get("files")
            if (
                expected_key_count > 0
                and isinstance(selected_keys, list)
                and len(selected_keys) == expected_key_count
                and len(set(selected_keys)) == expected_key_count
                and isinstance(files, dict)
                and set(files) == set(selected_keys)
            ):
                local_paths: list[str] = []
                cache_complete = True
                for key in selected_keys:
                    entry = files.get(key)
                    if not isinstance(entry, dict):
                        cache_complete = False
                        break
                    relative_path = entry.get("relative_path")
                    size_bytes = entry.get("size_bytes")
                    sha256 = entry.get("sha256")
                    expected_relative_path = _relative_davis_key_path(key, prefix)
                    if (
                        relative_path != expected_relative_path
                        or not isinstance(size_bytes, int)
                        or size_bytes <= 0
                        or not isinstance(sha256, str)
                        or len(sha256) != 64
                    ):
                        cache_complete = False
                        break
                    local_path = os.path.join(cache_dir, expected_relative_path)
                    if (
                        not os.path.isfile(local_path)
                        or os.path.getsize(local_path) != size_bytes
                        or _sha256_davis_file(local_path) != sha256
                    ):
                        cache_complete = False
                        break
                    local_paths.append(local_path)
                if cache_complete:
                    return sorted(local_paths)

        client = _get_davis_s3_client(credentials_path)
        keys = _list_davis_keys(client, bucket, prefix)
        if not keys:
            raise ValueError(f"No DAVIS images found under s3://{bucket}/{prefix}")
        if max_keys is not None:
            keys = _select_uniformly_spaced_keys(keys, max_keys)
        local_paths = _download_davis_to_cache(
            client,
            bucket=bucket,
            prefix=prefix,
            keys=keys,
            cache_dir=cache_dir,
            num_workers=num_workers,
        )
        _write_davis_cache_manifest(
            cache_dir,
            bucket=bucket,
            prefix=prefix,
            keys=keys,
            max_keys=max_keys,
        )
        return local_paths


def _load_davis_image_tensor(
    image_bytes: bytes,
    image_size: tuple[int, int],
) -> torch.Tensor:
    """Decode one DAVIS image into an ``uint8`` HWC tensor."""
    target_height, target_width = image_size
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = tvf.resize(image, target_height, interpolation=InterpolationMode.BILINEAR)
    image = tvf.center_crop(image, [target_height, target_width])
    image_array = np.array(image, copy=True)  # [H,W,C]
    return torch.from_numpy(image_array)  # [H,W,C]


def _davis_image_tensor_to_dense_media(image_tensor: torch.Tensor) -> torch.Tensor:
    """Convert one DAVIS ``uint8`` image tensor into dense ``[C,T,H,W]`` media."""
    dense_media = image_tensor.to(torch.float32).div(127.5).sub(1.0)  # [H,W,C]
    dense_media = dense_media.permute(2, 0, 1).unsqueeze(1).contiguous()  # [C,T,H,W]
    return dense_media


class DAVISDistributedSampler(Sampler[int]):
    """Shard DAVIS samples across ranks without padding or duplication."""

    def __init__(self, dataset_size: int, rank: int, world_size: int) -> None:
        self._indices = list(range(rank, dataset_size, world_size))

    def __iter__(self) -> Iterator[int]:
        return iter(self._indices)

    def __len__(self) -> int:
        return len(self._indices)

    def set_epoch(self, epoch: int) -> None:
        """Match DistributedSampler's interface for validation harnesses."""
        del epoch


class DAVISImageDataset(Dataset[dict[str, Any]]):
    """Map-style DAVIS image dataset backed by a local cache."""

    def __init__(
        self,
        *,
        local_paths: list[str],
        cache_root: str,
        patch_size: tuple[int, int, int],
        image_size: tuple[int, int],
        size_factor: int,
        temporal_padding_to: int,
    ) -> None:
        self._local_paths = list(local_paths)
        self._cache_root = cache_root
        self._patch_size = patch_size
        self._image_size = image_size
        self._size_factor = size_factor
        self._temporal_padding_to = temporal_padding_to

    def __len__(self) -> int:
        return len(self._local_paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        local_path = self._local_paths[index]
        with open(local_path, "rb") as handle:
            image_bytes = handle.read()

        image_tensor = _load_davis_image_tensor(image_bytes, self._image_size)  # [H,W,C]
        feats, coords = process_image(
            image_tensor,
            self._patch_size,
            self._image_size,
            self._image_size,
            square_image_length=None,
            size_factor=self._size_factor,
            random_crop=False,
            patch_sample_ratio=1.0,
            padding_type="zero",
            temporal_padding_to=self._temporal_padding_to,
            random_resolution=False,
        )  # [N,C], [N,4]
        sample_key = os.path.splitext(os.path.relpath(local_path, self._cache_root))[0]
        return {
            "feats": feats,  # [N,C]
            "coords": coords,  # [N,4]
            "__key__": sample_key,
        }


class DAVISDenseImageDataset(Dataset[dict[str, Any]]):
    """Map-style DAVIS image dataset that emits dense ``[C,T,H,W]`` media."""

    def __init__(
        self,
        *,
        local_paths: list[str],
        cache_root: str,
        image_size: tuple[int, int],
    ) -> None:
        self._local_paths = list(local_paths)
        self._cache_root = cache_root
        self._image_size = image_size

    def __len__(self) -> int:
        return len(self._local_paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        local_path = self._local_paths[index]
        with open(local_path, "rb") as handle:
            image_bytes = handle.read()

        image_tensor = _load_davis_image_tensor(image_bytes, self._image_size)  # [H,W,C]
        media = _davis_image_tensor_to_dense_media(image_tensor)  # [C,T,H,W]
        sample_key = os.path.splitext(os.path.relpath(local_path, self._cache_root))[0]
        return {
            "media": media,  # [C,T,H,W]
            "__key__": sample_key,
        }


def get_davis_reconstruction_dataloader(
    *,
    batch_size: int = 64,
    num_workers: int = 4,
    prefetch_factor: int | None = 2,
    config: SparseDatasetConfig | None = None,
    bucket: str = DEFAULT_DAVIS_BUCKET,
    prefix: str = DEFAULT_DAVIS_PREFIX,
    credentials_path: str | None = None,
    cache_dir: str | None = None,
    image_size: tuple[int, int] = DEFAULT_DAVIS_IMAGE_SIZE,
    limit: int | None = None,
    cache_population_limit: int | None = None,
    split_by_node: bool = True,
) -> DataLoader:
    """Return a DAVIS reconstruction dataloader with sparse tokenizer samples."""
    if cache_population_limit is not None:
        if cache_dir is None:
            raise ValueError("DAVIS cache_population_limit requires a dedicated explicit cache_dir.")
        if limit is None or limit > cache_population_limit:
            raise ValueError(
                "DAVIS cache_population_limit must cover the requested evaluation limit; "
                f"got limit={limit}, cache_population_limit={cache_population_limit}."
            )
    config = config or SparseDatasetConfig()
    resolved_cache_dir = cache_dir or resolve_tokenizer_cache_dir("davis", DEFAULT_DAVIS_CACHE_DIR)
    resolved_credentials_path = credentials_path or get_eval_credentials("gcp")
    local_paths = _ensure_davis_local_cache(
        bucket=bucket,
        prefix=prefix,
        credentials_path=resolved_credentials_path,
        cache_dir=resolved_cache_dir,
        num_workers=8,
        max_keys=cache_population_limit,
    )
    if limit is not None:
        local_paths = local_paths[:limit]

    dataset = DAVISImageDataset(
        local_paths=local_paths,
        cache_root=resolved_cache_dir,
        patch_size=tuple(config.patch_size),
        image_size=image_size,
        size_factor=int(config.size_factor),
        temporal_padding_to=int(config.temporal_padding_to),
    )

    sampler = None
    if split_by_node and torch.distributed.is_available() and torch.distributed.is_initialized():
        sampler = DAVISDistributedSampler(
            dataset_size=len(dataset),
            rank=torch.distributed.get_rank(),
            world_size=torch.distributed.get_world_size(),
        )

    if num_workers == 0:
        prefetch_factor = None

    collate_fn = get_sparse_stack_collate_fn(
        collate_keys=["__key__"],
        concat_keys=["feats", "coords"],
    )
    multiprocessing_context = resolve_dataloader_multiprocessing_context(num_workers)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        multiprocessing_context=multiprocessing_context,
        collate_fn=collate_fn,
    )
    dataloader.evaluation_dataset_identity = _build_davis_dataset_identity(resolved_cache_dir, local_paths)
    return dataloader


def get_davis_dense_reconstruction_dataloader(
    *,
    batch_size: int = 64,
    num_workers: int = 4,
    prefetch_factor: int | None = 2,
    config: SparseDatasetConfig | None = None,
    bucket: str = DEFAULT_DAVIS_BUCKET,
    prefix: str = DEFAULT_DAVIS_PREFIX,
    credentials_path: str | None = None,
    cache_dir: str | None = None,
    image_size: tuple[int, int] = DEFAULT_DAVIS_IMAGE_SIZE,
    limit: int | None = None,
    cache_population_limit: int | None = None,
    split_by_node: bool = True,
) -> DataLoader:
    """Return a DAVIS reconstruction dataloader with dense ``[C,T,H,W]`` media."""
    if cache_population_limit is not None:
        if cache_dir is None:
            raise ValueError("DAVIS cache_population_limit requires a dedicated explicit cache_dir.")
        if limit is None or limit > cache_population_limit:
            raise ValueError(
                "DAVIS cache_population_limit must cover the requested evaluation limit; "
                f"got limit={limit}, cache_population_limit={cache_population_limit}."
            )
    del config
    resolved_cache_dir = cache_dir or resolve_tokenizer_cache_dir("davis", DEFAULT_DAVIS_CACHE_DIR)
    resolved_credentials_path = credentials_path or get_eval_credentials("gcp")
    local_paths = _ensure_davis_local_cache(
        bucket=bucket,
        prefix=prefix,
        credentials_path=resolved_credentials_path,
        cache_dir=resolved_cache_dir,
        num_workers=8,
        max_keys=cache_population_limit,
    )
    if limit is not None:
        local_paths = local_paths[:limit]

    dataset = DAVISDenseImageDataset(
        local_paths=local_paths,
        cache_root=resolved_cache_dir,
        image_size=image_size,
    )

    sampler = None
    if split_by_node and torch.distributed.is_available() and torch.distributed.is_initialized():
        sampler = DAVISDistributedSampler(
            dataset_size=len(dataset),
            rank=torch.distributed.get_rank(),
            world_size=torch.distributed.get_world_size(),
        )

    if num_workers == 0:
        prefetch_factor = None

    collate_fn = get_sparse_stack_collate_fn(
        collate_keys=["media", "__key__"],
        concat_keys=[],
    )
    multiprocessing_context = resolve_dataloader_multiprocessing_context(num_workers)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        multiprocessing_context=multiprocessing_context,
        collate_fn=collate_fn,
    )
    dataloader.evaluation_dataset_identity = _build_davis_dataset_identity(resolved_cache_dir, local_paths)
    return dataloader


__all__ = [
    "DAVIS_480P_IMAGE_SIZE",
    "DAVIS_720P_IMAGE_SIZE",
    "DAVISDistributedSampler",
    "DAVISDenseImageDataset",
    "DAVISImageDataset",
    "get_davis_dense_reconstruction_dataloader",
    "get_davis_reconstruction_dataloader",
]

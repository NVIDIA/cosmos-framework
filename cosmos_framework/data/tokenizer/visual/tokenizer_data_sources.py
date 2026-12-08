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

"""Tokenizer-specific dataset definitions for cosmos3 tokenizer.

Add new dataset mixtures here without modifying cosmos/tokenizer/datasets/cosmos.py.
These datasets will be checked first before falling back to the cosmos registry.

Usage:
    Add your dataset to TOKENIZER_IMAGE_DATASETS or TOKENIZER_VIDEO_DATASETS below.
    Then use the dataset name in your experiment config:

    dataloader_train = get_sparse_image_dataloader(
        dataset_name="my_custom_mix",  # Your tokenizer dataset name
        object_store="s3",
        ...
    )
"""

import glob as glob_module
import hashlib
import json
import logging
import os
import time
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from cosmos_framework.configs.core import config
from cosmos_framework.data.tokenizer.visual.dataset_identity import build_dataset_identity
from cosmos_framework.data.tokenizer.visual.wdinfo_integrity import (
    WDINFO_CONTENT_SHA256_BY_PATH_OPT,
    WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT,
)
from cosmos_framework.data.webdataset.schema import DatasetInfo
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log

_MOVED_IMAGE_SOURCE_PREFIXES = {}
_MOVED_IMAGE_SOURCE_SKIPPED_DATA_KEYS = {}
TOKENIZER_IMAGE_DATASETS = {}
TOKENIZER_VIDEO_DATASETS = {}
_TOKENIZER_STORAGE_INFO = {}
EVAL_DATASETS = {}


def get_eval_credentials(object_store: str = "gcp") -> str:
    """Get credentials path for evaluation datasets."""
    return _TOKENIZER_STORAGE_INFO["cosmos"][object_store]["eval_credential_path"]


def get_eval_dataset_path(dataset_name: str, object_store: str = "gcp") -> str:
    """Get the S3 path pattern for an evaluation dataset."""
    if dataset_name not in EVAL_DATASETS:
        raise ValueError(f"Unknown eval dataset: {dataset_name}. Available: {list(EVAL_DATASETS.keys())}")
    if object_store not in EVAL_DATASETS[dataset_name]:
        raise ValueError(f"Object store '{object_store}' not configured for {dataset_name}")
    return EVAL_DATASETS[dataset_name][object_store]


def _get_eval_cache_lock_path(local_dir: str) -> str:
    """Return the lock path for a local evaluation cache directory."""
    return os.path.join(local_dir, ".tokenizer_eval_cache.lock")


def _get_eval_cache_manifest_path(local_dir: str) -> str:
    """Return the completion-manifest path for a local evaluation cache directory."""
    return os.path.join(local_dir, ".tokenizer_eval_cache_complete.json")


def _get_local_eval_tar_paths(local_dir: str) -> list[str]:
    """Return all TAR files currently present in a local evaluation cache."""
    return sorted(glob_module.glob(os.path.join(local_dir, "**", "*.tar"), recursive=True))


def _read_eval_cache_manifest(local_dir: str) -> dict[str, Any] | None:
    """Read the local cache completion manifest if present and valid."""
    manifest_path = _get_eval_cache_manifest_path(local_dir)
    if not os.path.exists(manifest_path):
        return None

    try:
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(f"Failed to read eval cache manifest at {manifest_path}: {exc}")
        return None

    if not isinstance(manifest, dict):
        logger.warning(f"Invalid eval cache manifest at {manifest_path}: expected dict, got {type(manifest)}")
        return None
    return manifest


def _sha256_local_eval_file(path: str) -> str:
    """Hash one local evaluation shard without loading it into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _build_local_eval_tar_manifest(local_dir: str, tar_paths: list[str]) -> list[dict[str, int | str]]:
    """Return deterministic content identities for every local evaluation TAR."""
    entries: list[dict[str, int | str]] = []
    for tar_path in sorted(tar_paths):
        relative_path = os.path.relpath(tar_path, local_dir)
        if relative_path == os.pardir or relative_path.startswith(f"{os.pardir}{os.sep}"):
            raise ValueError(f"Evaluation cache TAR is outside its cache root: {tar_path!r}.")
        size_bytes = os.path.getsize(tar_path)
        if size_bytes <= 0:
            raise ValueError(f"Evaluation cache TAR is empty: {tar_path!r}.")
        entries.append(
            {
                "path": relative_path.replace(os.sep, "/"),
                "size_bytes": size_bytes,
                "sha256": _sha256_local_eval_file(tar_path),
            }
        )
    return entries


def _write_eval_cache_manifest(
    local_dir: str,
    dataset_name: str,
    object_store: str,
    tar_paths: list[str],
) -> None:
    """Write the completion manifest for a fully populated local cache."""
    manifest_path = _get_eval_cache_manifest_path(local_dir)
    tmp_manifest_path = f"{manifest_path}.tmp"
    tar_manifest = _build_local_eval_tar_manifest(local_dir, tar_paths)
    manifest = {
        "schema_version": 2,
        "dataset_name": dataset_name,
        "object_store": object_store,
        "tar_count": len(tar_manifest),
        "files": tar_manifest,
        "written_at_unix": time.time(),
    }
    with open(tmp_manifest_path, "w") as f:
        json.dump(manifest, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_manifest_path, manifest_path)


def _is_local_eval_cache_complete(
    local_dir: str,
    dataset_name: str,
    object_store: str,
    *,
    strict_cache: bool = False,
) -> bool:
    """Return whether the local cache matches its exact completion manifest."""
    manifest = _read_eval_cache_manifest(local_dir)
    if manifest is None:
        return False

    if manifest.get("dataset_name") != dataset_name or manifest.get("object_store") != object_store:
        return False

    tar_count = manifest.get("tar_count")
    if not isinstance(tar_count, int) or tar_count <= 0:
        return False

    tar_paths = _get_local_eval_tar_paths(local_dir)
    if len(tar_paths) != tar_count:
        return False

    files = manifest.get("files")
    if manifest.get("schema_version") != 2 or not isinstance(files, list):
        return not strict_cache
    if len(files) != tar_count:
        return False
    expected_files: dict[str, dict[str, int | str]] = {}
    for entry in files:
        if not isinstance(entry, dict):
            return False
        relative_path = entry.get("path")
        size_bytes = entry.get("size_bytes")
        sha256 = entry.get("sha256")
        if (
            not isinstance(relative_path, str)
            or not relative_path
            or relative_path in expected_files
            or not isinstance(size_bytes, int)
            or size_bytes <= 0
            or not isinstance(sha256, str)
            or len(sha256) != 64
        ):
            return False
        expected_files[relative_path] = entry

    actual_files = {os.path.relpath(path, local_dir).replace(os.sep, "/"): path for path in tar_paths}
    if set(actual_files) != set(expected_files):
        return False
    for relative_path, path in actual_files.items():
        expected_entry = expected_files[relative_path]
        if os.path.getsize(path) != expected_entry["size_bytes"]:
            return False
        if _sha256_local_eval_file(path) != expected_entry["sha256"]:
            return False
    return True


@contextmanager
def _eval_cache_lock(local_dir: str, timeout_seconds: float = 1800.0) -> Iterator[None]:
    """Hold an exclusive file lock for a local evaluation cache directory."""
    import fcntl

    os.makedirs(local_dir, exist_ok=True)
    lock_path = _get_eval_cache_lock_path(local_dir)
    start_time = time.monotonic()

    with open(lock_path, "w") as lock_file:
        while True:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() - start_time > timeout_seconds:
                    raise TimeoutError(f"Timed out waiting for eval cache lock: {lock_path}")
                time.sleep(0.5)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _build_eval_s3_client(object_store: str = "gcp", credentials_path: str | None = None) -> Any:
    """Build an S3 client for evaluation dataset access."""
    import boto3

    resolved_credentials_path = credentials_path or get_eval_credentials(object_store)
    with open(resolved_credentials_path, "r") as f:
        credentials = json.load(f)

    return boto3.client(
        "s3",
        endpoint_url=credentials.get("endpoint_url"),
        aws_access_key_id=credentials.get("aws_access_key_id"),
        aws_secret_access_key=credentials.get("aws_secret_access_key"),
    )


def _list_eval_dataset_tar_keys(
    dataset_name: str,
    object_store: str = "gcp",
    credentials_path: str | None = None,
) -> tuple[Any, str, list[str]]:
    """List all TAR object keys for an evaluation dataset."""
    remote_pattern = get_eval_dataset_path(dataset_name, object_store)
    client = _build_eval_s3_client(object_store, credentials_path)

    parsed = urlparse(remote_pattern)
    bucket = parsed.netloc
    key_pattern = parsed.path.lstrip("/")
    prefix = key_pattern.split("*")[0]

    logger.info(f"Listing objects in s3://{bucket}/{prefix}")

    matching_keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".tar"):
                matching_keys.append(key)

    logger.info(f"Found {len(matching_keys)} tar files to download")
    if not matching_keys:
        raise ValueError(f"No tar files found matching pattern: {remote_pattern}")

    return client, bucket, matching_keys


def get_eval_dataset_tar_count(
    dataset_name: str,
    object_store: str = "gcp",
    credentials_path: str | None = None,
) -> int:
    """Return the expected TAR count for an evaluation dataset."""
    _, _, matching_keys = _list_eval_dataset_tar_keys(dataset_name, object_store, credentials_path)
    return len(matching_keys)


def ensure_local_eval_dataset(
    dataset_name: str,
    local_dir: str,
    object_store: str = "gcp",
    num_workers: int = 8,
    lock_timeout_seconds: float = 1800.0,
    credentials_path: str | None = None,
    strict_cache: bool = False,
) -> str:
    """Ensure a local evaluation cache is complete before returning it.

    A cache is considered ready only when a completion manifest exists and the
    current TAR set matches it. Version-2 manifests bind every relative path,
    size, and SHA256; strict mode requires this content identity and rejects the
    best-effort fallback to unverified local TARs when remote listing is
    unavailable.
    """
    os.makedirs(local_dir, exist_ok=True)
    if _is_local_eval_cache_complete(local_dir, dataset_name, object_store, strict_cache=strict_cache):
        return local_dir

    with _eval_cache_lock(local_dir, timeout_seconds=lock_timeout_seconds):
        if _is_local_eval_cache_complete(local_dir, dataset_name, object_store, strict_cache=strict_cache):
            return local_dir

        logger.info(f"[{dataset_name}] Local cache incomplete, populating {local_dir}")
        try:
            expected_tar_count = get_eval_dataset_tar_count(
                dataset_name,
                object_store,
                credentials_path=credentials_path,
            )
        except Exception as exc:
            existing_tar_count = len(_get_local_eval_tar_paths(local_dir))
            if existing_tar_count > 0 and not strict_cache:
                logger.warning(
                    f"[{dataset_name}] Remote listing failed ({exc}); "
                    f"using existing local cache with {existing_tar_count} tar files in {local_dir}"
                )
                return local_dir
            if existing_tar_count > 0:
                raise RuntimeError(
                    f"Strict eval cache validation for {dataset_name} could not verify the existing "
                    f"{existing_tar_count}-TAR cache in {local_dir} because remote listing failed."
                ) from exc
            raise
        download_eval_dataset(
            dataset_name=dataset_name,
            local_dir=local_dir,
            object_store=object_store,
            num_workers=num_workers,
            overwrite=strict_cache,
            credentials_path=credentials_path,
        )
        local_tar_paths = _get_local_eval_tar_paths(local_dir)
        local_tar_count = len(local_tar_paths)
        if local_tar_count != expected_tar_count:
            raise RuntimeError(
                f"Incomplete local cache for {dataset_name}: expected {expected_tar_count} tar files, "
                f"found {local_tar_count} in {local_dir}"
            )
        _write_eval_cache_manifest(local_dir, dataset_name, object_store, local_tar_paths)

    return local_dir


def get_local_eval_dataset_glob(
    dataset_name: str,
    local_dir: str,
    glob_pattern: str,
    object_store: str = "gcp",
    num_workers: int = 8,
    lock_timeout_seconds: float = 1800.0,
    credentials_path: str | None = None,
    strict_cache: bool = False,
) -> str:
    """Return a local glob pattern for a fully-prepared evaluation cache."""
    cache_dir = ensure_local_eval_dataset(
        dataset_name=dataset_name,
        local_dir=local_dir,
        object_store=object_store,
        num_workers=num_workers,
        lock_timeout_seconds=lock_timeout_seconds,
        credentials_path=credentials_path,
        strict_cache=strict_cache,
    )
    return os.path.join(cache_dir, glob_pattern)


def get_local_eval_dataset_identity(data_glob: str, shard_limit: int | None = None) -> dict[str, object] | None:
    """Return a content identity for the selected TARs of one strict local eval cache."""
    selected_tar_paths = sorted(glob_module.glob(data_glob, recursive=True))
    if shard_limit is not None:
        selected_tar_paths = selected_tar_paths[:shard_limit]
    if not selected_tar_paths:
        return None

    cache_dir: str | None = None
    first_tar_parent = os.path.dirname(os.path.abspath(selected_tar_paths[0]))
    for candidate in (first_tar_parent, *[str(path) for path in Path(first_tar_parent).parents]):
        if os.path.isfile(_get_eval_cache_manifest_path(candidate)):
            cache_dir = candidate
            break
    if cache_dir is None:
        return None

    manifest = _read_eval_cache_manifest(cache_dir)
    if manifest is None or manifest.get("schema_version") != 2:
        return None
    dataset_name = manifest.get("dataset_name")
    object_store = manifest.get("object_store")
    files = manifest.get("files")
    if not isinstance(dataset_name, str) or not isinstance(object_store, str) or not isinstance(files, list):
        return None
    if not _is_local_eval_cache_complete(cache_dir, dataset_name, object_store, strict_cache=True):
        raise RuntimeError(f"Evaluation cache content changed while resolving its identity: {cache_dir!r}.")

    entries_by_path = {
        entry.get("path"): entry for entry in files if isinstance(entry, dict) and isinstance(entry.get("path"), str)
    }
    selected_entries: list[dict[str, int | str]] = []
    for tar_path in selected_tar_paths:
        relative_path = os.path.relpath(tar_path, cache_dir).replace(os.sep, "/")
        entry = entries_by_path.get(relative_path)
        if not isinstance(entry, dict):
            raise RuntimeError(f"Selected evaluation TAR {relative_path!r} is absent from the cache manifest.")
        selected_entries.append(
            {
                "path": relative_path,
                "size_bytes": int(entry["size_bytes"]),
                "sha256": str(entry["sha256"]),
            }
        )

    source_manifest_fields = {
        "schema_version": 2,
        "dataset_name": dataset_name,
        "object_store": object_store,
        "files": files,
    }
    source_manifest_sha256 = hashlib.sha256(
        json.dumps(source_manifest_fields, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    selected_files_sha256 = hashlib.sha256(
        json.dumps(selected_entries, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return build_dataset_identity(
        "local_eval_tar_selection_v1",
        dataset_name=dataset_name,
        object_store=object_store,
        source_file_count=len(files),
        selected_file_count=len(selected_entries),
        shard_limit=shard_limit,
        source_manifest_sha256=source_manifest_sha256,
        selected_files_sha256=selected_files_sha256,
    )


def get_credential_path_and_bucket(
    data_source_name: str, object_store: str, data_type: str, sensitive_type: str = "nonsensitive"
) -> tuple[str, str]:
    """Get credential path and bucket, with local tokenizer storage config taking priority.

    Checks local _TOKENIZER_STORAGE_INFO first for GCP and other tokenizer-specific
    object stores, then falls back to cosmos utils for S3/PDX.

    Sensitive types:
    - "nonsensitive" / "sensitive": Standard image datasets with structured
      caption variants.
    - "nonsensitive_sft_images" / "sensitive_sft_images": SFT-format image
      datasets.
    - "nonsensitive_full_images" / "sensitive_full_images": Full-caption image
      datasets with provider-specific caption variants.
    """
    # Check local tokenizer storage config first
    if data_source_name in _TOKENIZER_STORAGE_INFO and object_store in _TOKENIZER_STORAGE_INFO[data_source_name]:
        storage_config = _TOKENIZER_STORAGE_INFO[data_source_name][object_store]
        # Handle special image types: sft_images, full_images
        # sensitive_type is like "nonsensitive_sft_images" or "nonsensitive_full_images"
        if "sft_images" in sensitive_type:
            credential_path = storage_config["sft_images_credential_path"]
            bucket = storage_config[f"{sensitive_type}_bucket"]
        elif "full_images" in sensitive_type:
            credential_path = storage_config["full_images_credential_path"]
            bucket = storage_config[f"{sensitive_type}_bucket"]
        else:
            credential_path = storage_config[f"{data_type}_credential_path"]
            bucket = storage_config[f"{sensitive_type}_{data_type}_bucket"]
        return credential_path, bucket

    raise ValueError(
        "Tokenizer-local storage settings do not define "
        f"object_store={object_store!r} for data_source={data_source_name!r}."
    )


# =============================================================================
# DATASET INFO FUNCTIONS
# =============================================================================


def _sanitize_per_dataset_keys(data_type: str, data_keys: list[str] | None) -> list[str] | None:
    """Sanitize per-dataset keys before assigning to DatasetInfo.

    For video tokenizer training we force data loading to only the video stream to
    avoid pulling side modalities (e.g. caption embeddings) that are not used by
    the current training tasks and heavily increase object-store I/O.
    """
    if data_keys is None:
        return None

    if data_type == "video":
        return ["video"] if "video" in data_keys else None

    return data_keys


def create_dataset_infos(
    wdinfos_by_sensitive_type: Mapping[str, list[tuple[Any, ...]]],
    object_store: str,
    data_type: str,
) -> list[DatasetInfo]:
    """Create dataset infos for tokenizer data using local GCP-aware credentials.

    This is a local version that uses our get_credential_path_and_bucket with GCP support.

    Args:
        wdinfos_by_sensitive_type: Dictionary mapping sensitive types to lists of
            (wdinfo, aspect_ratio, data_keys) tuples. data_keys can be None.
        object_store: Object store type ("gcp", "s3", "pdx")
        data_type: Data type ("video" or "image")

    Returns:
        List of DatasetInfo objects
    """
    data_source = "cosmos"
    dataset_infos = []

    for sensitive_type, wdinfos_w_info in wdinfos_by_sensitive_type.items():
        try:
            credential_path, bucket = get_credential_path_and_bucket(
                data_source_name=data_source,
                object_store=object_store,
                data_type=data_type,
                sensitive_type=sensitive_type,
            )
        except ValueError:
            # Skip this sensitive type if storage configuration not found
            continue

        for wdinfo_entry in wdinfos_w_info:
            if len(wdinfo_entry) == 3:
                wdinfo, aspect_ratio, data_keys = wdinfo_entry
                source = ""
                sampling_rate = 1.0
            elif len(wdinfo_entry) == 5:
                wdinfo, aspect_ratio, data_keys, source, sampling_rate = wdinfo_entry
            else:
                raise ValueError(
                    f"Unexpected wdinfo entry format: {wdinfo_entry}. "
                    "Expected (wdinfo, aspect_ratio, data_keys) or "
                    "(wdinfo, aspect_ratio, data_keys, source, sampling_rate)."
                )

            dataset_info = DatasetInfo(
                object_store_config=config.ObjectStoreConfig(
                    enabled=True,
                    credentials=credential_path,
                    bucket=bucket,
                ),
                wdinfo=[wdinfo],
                opts={
                    "aspect_ratio": aspect_ratio,
                    "sampling_rate": float(sampling_rate),
                },
                source=source,
            )
            per_dataset_keys = _sanitize_per_dataset_keys(data_type=data_type, data_keys=data_keys)
            if per_dataset_keys is not None:
                dataset_info.per_dataset_keys = per_dataset_keys
            dataset_infos.append(dataset_info)

    return dataset_infos


_SUPPORTED_DATASET_RESOLUTION_TYPES: frozenset[str] = frozenset({"all", "gt480p", "gt720p", "gt1080p"})


def _validate_dataset_resolution_type(dataset_resolution_type: str) -> None:
    """Reject unsupported resolution selectors before storage discovery."""
    if dataset_resolution_type not in _SUPPORTED_DATASET_RESOLUTION_TYPES:
        raise ValueError(
            f"Unsupported dataset_resolution_type {dataset_resolution_type!r}; "
            f"expected one of {sorted(_SUPPORTED_DATASET_RESOLUTION_TYPES)}."
        )


def _filter_wdinfo_files_by_resolution(
    wdinfo_files: list[str],
    data_type: str,
    dataset_resolution_type: str,
) -> list[str]:
    """Filter wdinfo file paths by tokenizer resolution bucket.

    Unified image/video layouts use explicit resolution tiers. Legacy image
    layouts retain Cosmos3's exclusion rules for ``resolution_lt_*`` buckets.
    """
    if data_type not in {"image", "video"}:
        raise ValueError(f"Unsupported data_type for resolution filtering: {data_type}")

    _validate_dataset_resolution_type(dataset_resolution_type)
    if dataset_resolution_type == "all":
        return list(wdinfo_files)

    resolution_tags = {
        "gt480p": (
            "resolution_480",
            "resolution_720",
            "resolution_1024",
            "resolution_1080",
            "resolution_2048",
            "resolution_gt_2048",
        ),
        "gt720p": (
            "resolution_720",
            "resolution_1024",
            "resolution_1080",
            "resolution_2048",
            "resolution_gt_2048",
        ),
        "gt1080p": (
            "resolution_1080",
            "resolution_2048",
            "resolution_gt_2048",
        ),
    }
    legacy_image_tags = (
        "resolution_lt_480",
        "resolution_lt_720",
        "resolution_lt_1080",
        "resolution_gt_1080",
    )
    filtered_wdinfo_files: list[str] = []
    for wdinfo_file in wdinfo_files:
        uses_legacy_image_layout = data_type == "image" and any(tag in wdinfo_file for tag in legacy_image_tags)
        if uses_legacy_image_layout:
            if dataset_resolution_type == "gt480p" and "resolution_lt_480" not in wdinfo_file:
                filtered_wdinfo_files.append(wdinfo_file)
            elif dataset_resolution_type == "gt720p" and "resolution_lt_720" not in wdinfo_file:
                filtered_wdinfo_files.append(wdinfo_file)
            elif dataset_resolution_type == "gt1080p" and (
                "resolution_1080" in wdinfo_file or "resolution_gt_1080" in wdinfo_file
            ):
                filtered_wdinfo_files.append(wdinfo_file)
        elif any(tag in wdinfo_file for tag in resolution_tags[dataset_resolution_type]):
            filtered_wdinfo_files.append(wdinfo_file)

    return filtered_wdinfo_files


def create_dataset_infos_from_recipe_entries(
    datasource_entries: list[dict[str, Any]],
    object_store: str,
    data_type: str,
    dataset_resolution_type: str = "all",
) -> list[DatasetInfo]:
    """Create tokenizer DatasetInfo objects from recipe-system datasource entries.

    Args:
        datasource_entries: Recipe datasource rows with keys:
            - datasource_name: Source identifier in dirdb
            - sensitivity: Storage sensitivity bucket
            - ratio: Source sampling ratio inside the datacollection
            - wdinfo_paths: Raw wdinfo paths from datasource_to_wdinfo
            - wdinfo_content_sha256_by_path: Optional frozen content hashes
            - wdinfo_legacy_average_tar_counts_sha256_by_path: Optional
              hash-bound compatibility metadata for aggregate-only wdinfos
        object_store: Object store type ("s3", "gcp", "pdx")
        data_type: Tokenizer data type ("image" or "video")
        dataset_resolution_type: Resolution filtering ("all", "gt480p", "gt720p", "gt1080p")

    Returns:
        Tokenizer DatasetInfo objects compatible with sparse dataloaders.
    """
    wdinfos_by_sensitive_type: dict[str, list[tuple[str, str, list[str] | None, str, float]]] = {}
    expected_hashes_by_path: dict[str, str] = {}
    legacy_average_count_hashes_by_path: dict[str, str] = {}

    for datasource_entry in datasource_entries:
        source = str(datasource_entry["datasource_name"])
        if data_type == "image":
            source = _resolve_moved_image_source(source)
        sensitive_type = str(datasource_entry["sensitivity"])
        sampling_rate = float(datasource_entry["ratio"])
        wdinfo_paths = [str(wdinfo_path) for wdinfo_path in datasource_entry["wdinfo_paths"]]
        expected_hashes_raw = datasource_entry.get(WDINFO_CONTENT_SHA256_BY_PATH_OPT)
        expected_hashes: dict[str, str] | None = None
        if expected_hashes_raw is not None:
            if not isinstance(expected_hashes_raw, Mapping):
                raise TypeError(f"{WDINFO_CONTENT_SHA256_BY_PATH_OPT} must be a path-to-SHA256 mapping.")
            expected_hashes = {str(path): str(digest) for path, digest in expected_hashes_raw.items()}
            if set(expected_hashes) != set(wdinfo_paths):
                raise RuntimeError(
                    f"Frozen wdinfo hash coverage mismatch for datasource {source!r}: "
                    f"paths={sorted(wdinfo_paths)}, hashes={sorted(expected_hashes)}."
                )
        legacy_average_count_hashes_raw = datasource_entry.get(WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT)
        legacy_average_count_hashes: dict[str, str] = {}
        if legacy_average_count_hashes_raw is not None:
            if not isinstance(legacy_average_count_hashes_raw, Mapping):
                raise TypeError(
                    f"{WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT} must be a path-to-SHA256 mapping."
                )
            legacy_average_count_hashes = {
                str(path): str(digest) for path, digest in legacy_average_count_hashes_raw.items()
            }
            if not set(legacy_average_count_hashes).issubset(wdinfo_paths):
                raise RuntimeError(
                    f"Legacy-average wdinfo paths must be a subset of datasource {source!r}: "
                    f"paths={sorted(wdinfo_paths)}, legacy={sorted(legacy_average_count_hashes)}."
                )
            if expected_hashes is None or any(
                expected_hashes.get(path) != digest for path, digest in legacy_average_count_hashes.items()
            ):
                raise RuntimeError(
                    "Legacy-average TAR counts require the same frozen content digest in "
                    f"{WDINFO_CONTENT_SHA256_BY_PATH_OPT} for datasource {source!r}."
                )
        if data_type == "image":
            if expected_hashes is not None:
                resolved_expected_hashes: dict[str, str] = {}
                for path, digest in expected_hashes.items():
                    resolved_path = _resolve_moved_image_wdinfo_path(path)
                    previous_digest = resolved_expected_hashes.setdefault(resolved_path, digest)
                    if previous_digest != digest:
                        raise RuntimeError(f"Conflicting frozen wdinfo hashes after moving {resolved_path!r}.")
                expected_hashes = resolved_expected_hashes
            resolved_legacy_average_count_hashes: dict[str, str] = {}
            for path, digest in legacy_average_count_hashes.items():
                resolved_path = _resolve_moved_image_wdinfo_path(path)
                previous_digest = resolved_legacy_average_count_hashes.setdefault(resolved_path, digest)
                if previous_digest != digest:
                    raise RuntimeError(f"Conflicting legacy-average wdinfo hashes after moving {resolved_path!r}.")
            legacy_average_count_hashes = resolved_legacy_average_count_hashes
            wdinfo_paths = [_resolve_moved_image_wdinfo_path(wdinfo_path) for wdinfo_path in wdinfo_paths]

        filtered_wdinfo_paths = _filter_wdinfo_files_by_resolution(
            wdinfo_files=wdinfo_paths,
            data_type=data_type,
            dataset_resolution_type=dataset_resolution_type,
        )
        if not filtered_wdinfo_paths:
            continue
        if expected_hashes is not None:
            for wdinfo_path in filtered_wdinfo_paths:
                expected_hash = expected_hashes[wdinfo_path]
                previous_hash = expected_hashes_by_path.setdefault(wdinfo_path, expected_hash)
                if previous_hash != expected_hash:
                    raise RuntimeError(f"Conflicting frozen wdinfo hashes for {wdinfo_path!r}.")
        for wdinfo_path in filtered_wdinfo_paths:
            legacy_average_count_hash = legacy_average_count_hashes.get(wdinfo_path)
            if legacy_average_count_hash is None:
                continue
            previous_hash = legacy_average_count_hashes_by_path.setdefault(
                wdinfo_path,
                legacy_average_count_hash,
            )
            if previous_hash != legacy_average_count_hash:
                raise RuntimeError(f"Conflicting legacy-average wdinfo hashes for {wdinfo_path!r}.")

        credential_path, bucket_name = get_credential_path_and_bucket(
            data_source_name="cosmos",
            object_store=object_store,
            data_type=data_type,
            sensitive_type=sensitive_type,
        )

        if data_type == "video":
            wdinfos_with_metadata = _get_wdinfos_w_aspect_ratio_safe(filtered_wdinfo_paths)
        else:
            wdinfos_with_metadata = _get_wdinfos_with_data_keys(
                wdinfo_files=filtered_wdinfo_paths,
                credential_path=credential_path,
                bucket_name=bucket_name,
                source=source,
            )

        wdinfos_by_sensitive_type.setdefault(sensitive_type, [])
        for wdinfo, aspect_ratio, data_keys in wdinfos_with_metadata:
            wdinfos_by_sensitive_type[sensitive_type].append((wdinfo, aspect_ratio, data_keys, source, sampling_rate))

    dataset_infos = create_dataset_infos(
        wdinfos_by_sensitive_type=wdinfos_by_sensitive_type,
        object_store=object_store,
        data_type=data_type,
    )
    for dataset_info in dataset_infos:
        wdinfo_path = dataset_info.wdinfo[0]
        expected_hash = expected_hashes_by_path.get(wdinfo_path)
        if expected_hash is not None:
            dataset_info.opts[WDINFO_CONTENT_SHA256_BY_PATH_OPT] = {wdinfo_path: expected_hash}
        legacy_average_count_hash = legacy_average_count_hashes_by_path.get(wdinfo_path)
        if legacy_average_count_hash is not None:
            dataset_info.opts[WDINFO_LEGACY_AVERAGE_TAR_COUNTS_SHA256_BY_PATH_OPT] = {
                wdinfo_path: legacy_average_count_hash
            }
    return dataset_infos


def get_tokenizer_image_wdinfos(
    dataset_name: str,
    object_store: str = "s3",
    dataset_resolution_type: str = "all",
) -> list | None:
    """Get dataset info for a tokenizer image dataset.

    Args:
        dataset_name: Name of the tokenizer dataset
        object_store: Object store ("s3", "pdx")
        dataset_resolution_type: Resolution filtering ("all", "gt480p", "gt720p", "gt1080p")

    Returns:
        List of DatasetInfo objects, or None if dataset not found in tokenizer registry

    Sensitive types and their caption formats:
        - nonsensitive: standard webdataset image datasets with structured
          caption variants
        - sensitive: sensitive standard image datasets
        - nonsensitive_sft_images: SFT-format datasets
        - sensitive_sft_images: sensitive SFT-format datasets
        - nonsensitive_full_images: full-caption image datasets with
          provider-specific caption variants
        - sensitive_full_images: sensitive full-caption image datasets
    """
    _validate_dataset_resolution_type(dataset_resolution_type)
    if dataset_name not in TOKENIZER_IMAGE_DATASETS:
        return None

    log.info(f"Using tokenizer dataset definition for '{dataset_name}'")

    dataset_config = TOKENIZER_IMAGE_DATASETS[dataset_name]
    wdinfos_by_sensitive_type = {
        "nonsensitive": [],
        "sensitive": [],
        "nonsensitive_sft_images": [],
        "sensitive_sft_images": [],
        "nonsensitive_full_images": [],
        "sensitive_full_images": [],
    }

    all_sensitive_types = [
        "sensitive",
        "nonsensitive",
        "nonsensitive_sft_images",
        "sensitive_sft_images",
        "nonsensitive_full_images",
        "sensitive_full_images",
    ]

    for sensitive_type in all_sensitive_types:
        sources = dataset_config.get(sensitive_type, [])
        if not sources:
            continue

        for source_entry in sources:
            source, sampling_rate = parse_source_entry(source_entry)
            if sampling_rate <= 0:
                log.warning(f"Skipping source '{source}' with non-positive sampling_rate={sampling_rate}")
                continue
            source_wdinfos = _get_wdinfos_for_source(
                source=source,
                data_type="image",
                object_store=object_store,
                sensitive_type=sensitive_type,
                dataset_resolution_type=dataset_resolution_type,
            )
            for wdinfo, aspect_ratio, data_keys in source_wdinfos:
                wdinfos_by_sensitive_type[sensitive_type].append(
                    (wdinfo, aspect_ratio, data_keys, source, sampling_rate)
                )

    dataset_infos = create_dataset_infos(
        wdinfos_by_sensitive_type=wdinfos_by_sensitive_type,
        object_store=object_store,
        data_type="image",
    )
    return dataset_infos


def get_tokenizer_video_wdinfos(
    dataset_name: str,
    object_store: str = "s3",
    dataset_resolution_type: str = "gt720p",
) -> list | None:
    """Get dataset info for a tokenizer video dataset.

    Args:
        dataset_name: Name of the tokenizer dataset
        object_store: Object store ("s3", "pdx")
        dataset_resolution_type: Resolution filtering ("all", "gt480p", "gt720p", "gt1080p")

    Returns:
        List of DatasetInfo objects, or None if dataset not found in tokenizer registry
    """
    _validate_dataset_resolution_type(dataset_resolution_type)
    if dataset_name not in TOKENIZER_VIDEO_DATASETS:
        return None

    log.info(f"Using tokenizer dataset definition for '{dataset_name}'")

    dataset_config = TOKENIZER_VIDEO_DATASETS[dataset_name]
    wdinfos_by_sensitive_type = {"nonsensitive": [], "sensitive": []}

    for sensitive_type in ["sensitive", "nonsensitive"]:
        sources = dataset_config.get(sensitive_type, [])
        if not sources:
            continue

        for source_entry in sources:
            source, sampling_rate = parse_source_entry(source_entry)
            if sampling_rate <= 0:
                log.warning(f"Skipping source '{source}' with non-positive sampling_rate={sampling_rate}")
                continue
            source_wdinfos = _get_wdinfos_for_source(
                source=source,
                data_type="video",
                object_store=object_store,
                sensitive_type=sensitive_type,
                dataset_resolution_type=dataset_resolution_type,
            )
            for wdinfo, aspect_ratio, data_keys in source_wdinfos:
                wdinfos_by_sensitive_type[sensitive_type].append(
                    (wdinfo, aspect_ratio, data_keys, source, sampling_rate)
                )

    dataset_infos = create_dataset_infos(
        wdinfos_by_sensitive_type=wdinfos_by_sensitive_type,
        object_store=object_store,
        data_type="video",
    )
    return dataset_infos


# =============================================================================
# INTERNAL HELPER FUNCTIONS
# =============================================================================


def parse_source_entry(source_entry: str | dict[str, Any]) -> tuple[str, float]:
    """Parse a source entry with optional per-source sampling rate.

    Supported formats:
      - "webdataset_image_v5/coyo_700m"
      - {"source": "webdataset_image_v5/coyo_700m", "sampling_rate": 0.6}
    """
    if isinstance(source_entry, str):
        return source_entry, 1.0

    if not isinstance(source_entry, dict):
        raise TypeError(
            f"Invalid source entry type: {type(source_entry)}. Expected str or dict with source/sampling_rate."
        )

    source = source_entry.get("source")
    if not isinstance(source, str) or not source:
        raise ValueError(f"Invalid source entry: {source_entry}. 'source' must be a non-empty string.")

    sampling_rate_raw = source_entry.get("sampling_rate", 1.0)
    try:
        sampling_rate = float(sampling_rate_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid sampling_rate in source entry: {source_entry}. Expected numeric value, got {sampling_rate_raw!r}."
        ) from exc

    if sampling_rate < 0:
        raise ValueError(
            f"Invalid sampling_rate in source entry: {source_entry}. Expected non-negative value, got {sampling_rate}."
        )

    return source, sampling_rate


def _resolve_moved_image_source(source: str) -> str:
    """Return the current image source path for known moved DataCollection rows."""
    for old_prefix, new_prefix in _MOVED_IMAGE_SOURCE_PREFIXES.items():
        if source == old_prefix or source.startswith(f"{old_prefix}/"):
            return source.replace(old_prefix, new_prefix, 1)
    return source


def _resolve_moved_image_wdinfo_path(wdinfo_path: str) -> str:
    """Return the current wdinfo path for known moved DataCollection rows."""
    for old_prefix, new_prefix in _MOVED_IMAGE_SOURCE_PREFIXES.items():
        old_wdinfo_prefix = f"{old_prefix}/wdinfo/"
        if wdinfo_path.startswith(old_wdinfo_prefix):
            return wdinfo_path.replace(old_prefix, new_prefix, 1)
    return wdinfo_path


def _skip_unavailable_moved_image_data_keys(source: str, data_keys: list[str] | None) -> list[str] | None:
    """Drop stale data streams that are advertised by moved-image wdinfo files."""
    if data_keys is None:
        return None

    resolved_source = _resolve_moved_image_source(source)
    skipped_data_keys: set[str] = set()
    for moved_source, source_skipped_data_keys in _MOVED_IMAGE_SOURCE_SKIPPED_DATA_KEYS.items():
        if resolved_source == moved_source or resolved_source.startswith(f"{moved_source}/"):
            skipped_data_keys.update(source_skipped_data_keys)

    if not skipped_data_keys:
        return data_keys

    return [data_key for data_key in data_keys if data_key not in skipped_data_keys]


def _get_wdinfos_w_aspect_ratio_safe(wdinfos: list[str], default_aspect_ratio: str = "1,1") -> list[tuple]:
    """Like get_wdinfos_w_aspect_ratio but handles paths without aspect_ratio pattern.

    Returns list of (wdinfo_path, aspect_ratio, None) tuples.
    """
    import re

    result = []
    for wdinfo in wdinfos:
        match = re.search(r"aspect_ratio_(\d+_\d+)", wdinfo)
        if match:
            aspect_ratio = match.group(1).replace("_", ",")
        else:
            aspect_ratio = default_aspect_ratio
        result.append((wdinfo, aspect_ratio, None))
    return result


def _infer_data_keys_from_source(source: str) -> list[str] | None:
    """Infer data_keys based on the source path when wdinfo.json doesn't have data_keys.

    Different dataset types have different caption fields:
    - webdataset_image_v5: uses captions_qwen2p5_7b_v4
    - webdataset_edify_image_v3: uses captions_ai_v3p1
    """
    if "webdataset_image_v5" in source:
        return ["images", "metas", "captions_qwen2p5_7b_v4"]
    elif "webdataset_edify_image_v3" in source:
        return ["images", "metas", "captions_ai_v3p1"]
    else:
        # Unknown source type, return None to use global keys_list
        return None


def _get_wdinfos_with_data_keys(
    wdinfo_files: list[str],
    credential_path: str,
    bucket_name: str,
    default_aspect_ratio: str = "1,1",
    source: str | None = None,
) -> list[tuple]:
    """Get wdinfos while reading data_keys from each wdinfo.json.

    Used to ensure each dataset loads only the keys it actually has,
    which is critical when mixing datasets with different caption fields
    (e.g., coyo_700m has captions_qwen2p5_7b_v4, nvcommercial_700m has captions_ai_v3p1).

    If wdinfo.json doesn't have data_keys, infers them from the source path.

    Returns list of (wdinfo_path, aspect_ratio, data_keys) tuples.
    """
    import re

    result = []
    backend_args = {
        "backend": "s3",
        "s3_credential_path": credential_path,
    }

    # Infer fallback data_keys from source path
    fallback_data_keys = _infer_data_keys_from_source(source) if source else None

    for wdinfo_path in wdinfo_files:
        match = re.search(r"aspect_ratio_(\d+_\d+)", wdinfo_path)
        if match:
            aspect_ratio = match.group(1).replace("_", ",")
        else:
            aspect_ratio = default_aspect_ratio

        try:
            full_path = f"s3://{bucket_name}/{wdinfo_path}"
            wdinfo_content = easy_io.load(full_path, backend_args=backend_args)
            data_keys = wdinfo_content.get("data_keys", None)
        except Exception as e:
            log.warning(f"Could not read data_keys from {wdinfo_path}: {e}")
            data_keys = None

        # Use fallback if wdinfo.json doesn't have data_keys
        if data_keys is None and fallback_data_keys is not None:
            data_keys = fallback_data_keys
        data_keys = _skip_unavailable_moved_image_data_keys(source=source, data_keys=data_keys)

        result.append((wdinfo_path, aspect_ratio, data_keys))

    return result


def _get_wdinfos_for_source(
    source: str,
    data_type: str,
    object_store: str,
    sensitive_type: str,
    dataset_resolution_type: str,
) -> list:
    """Get wdinfos for a single source (mirrors cosmos.py logic).

    Args:
        source: Dataset source path (e.g., "webdataset_image_v5/coyo_700m")
        data_type: "image" or "video"
        object_store: "gcp", "s3", or "pdx"
        sensitive_type: One of:
            - "nonsensitive" / "sensitive": standard image datasets
            - "nonsensitive_sft_images" / "sensitive_sft_images": sft format
            - "nonsensitive_full_images" / "sensitive_full_images": edify format
        dataset_resolution_type: "all", "gt480p", "gt720p", or "gt1080p"
    """
    _validate_dataset_resolution_type(dataset_resolution_type)
    is_sft = "sft_images" in sensitive_type
    is_full = "full_images" in sensitive_type

    # Determine data type for bucket lookup
    if is_sft:
        data_type_for_bucket = "sft_images"
    elif is_full:
        data_type_for_bucket = "full_images"
    else:
        data_type_for_bucket = data_type

    credential_path, bucket_name = get_credential_path_and_bucket(
        data_source_name="cosmos",
        object_store=object_store,
        data_type=data_type_for_bucket,
        sensitive_type=sensitive_type,
    )

    # Determine wdinfo folder path
    if data_type == "video":
        wdinfo_s3_folder = f"wdinfo/{source}"
    elif data_type == "image" or is_sft or is_full:
        if "wdinfo" in source:
            wdinfo_s3_folder = source
        else:
            wdinfo_s3_folder = f"{source}/wdinfo"
    else:
        raise ValueError(f"Invalid data_type: {data_type}")

    try:
        base_path = f"s3://{bucket_name}/{wdinfo_s3_folder}"
        backend_args = {
            "backend": "s3",
            "s3_credential_path": credential_path,
        }

        log.info(f"Discovering wdinfos from {base_path} using credentials: {credential_path}")

        wdinfo_files_generator = easy_io.list_dir_or_file(
            base_path,
            list_dir=False,
            list_file=True,
            recursive=False,
            backend_args=backend_args,
        )

        wdinfo_files = [
            f"{wdinfo_s3_folder}/{wdinfo_file}"
            for wdinfo_file in wdinfo_files_generator
            if wdinfo_file.endswith(".json")
        ]

        filtered_wdinfo_files = _filter_wdinfo_files_by_resolution(
            wdinfo_files=wdinfo_files,
            data_type=data_type,
            dataset_resolution_type=dataset_resolution_type,
        )

        # Image datasets can mix different caption fields, so we read per-dataset
        # keys from wdinfo.json. Video datasets should decode video-only and avoid
        # side modalities that are not required for tokenizer video reconstruction.
        if data_type == "video":
            wdinfos_w_aspect_ratio = _get_wdinfos_w_aspect_ratio_safe(filtered_wdinfo_files)
        else:
            wdinfos_w_aspect_ratio = _get_wdinfos_with_data_keys(
                filtered_wdinfo_files, credential_path, bucket_name, source=source
            )
        log.info(f"Found {len(wdinfos_w_aspect_ratio)} wdinfo files for {source}")
        return wdinfos_w_aspect_ratio

    except Exception as e:
        import traceback

        log.warning(f"Could not discover wdinfos for {source}: {e}")
        log.warning(f"Traceback: {traceback.format_exc()}")
        return []


# =============================================================================
# EVALUATION DATASET UTILITIES
# =============================================================================


def download_eval_dataset(
    dataset_name: str,
    local_dir: str,
    object_store: str = "gcp",
    num_workers: int = 8,
    overwrite: bool = False,
    credentials_path: str | None = None,
) -> str:
    """Download an evaluation dataset from cloud storage to local directory.

    Downloads all tar files matching the dataset's glob pattern to local storage
    for faster validation. Uses parallel downloads for speed.

    Args:
        dataset_name: Name of the eval dataset (e.g., "imagenet1k_val")
        local_dir: Local directory to save the dataset
        object_store: Cloud storage provider ("gcp")
        num_workers: Number of parallel download threads
        overwrite: Whether to overwrite existing files
        credentials_path: Optional credential override for dataset listing and download.

    Returns:
        Local directory path containing the downloaded files

    Example:
        >>> local_path = download_eval_dataset(
        ...     dataset_name="imagenet1k_val",
        ...     local_dir="/local/nvme/imagenet_val",
        ...     object_store="gcp",
        ... )
        >>> # Then use: get_imagenet_val_dataloader(local_path=local_path)
    """
    client, bucket, matching_keys = _list_eval_dataset_tar_keys(dataset_name, object_store, credentials_path)
    remote_pattern = get_eval_dataset_path(dataset_name, object_store)

    # Extract prefix before wildcards for relative paths
    parsed = urlparse(remote_pattern)
    prefix = parsed.path.lstrip("/").split("*")[0]

    # Create local directory
    os.makedirs(local_dir, exist_ok=True)

    # Download function for a single file
    def download_file(key: str) -> str:
        # Compute relative path from prefix
        relative_path = key[len(prefix) :].lstrip("/")
        local_path = os.path.join(local_dir, relative_path)

        # Create subdirectories if needed
        local_subdir = os.path.dirname(local_path)
        if local_subdir:
            os.makedirs(local_subdir, exist_ok=True)

        # Skip if exists and not overwriting
        if os.path.exists(local_path) and not overwrite:
            return f"Skipped (exists): {relative_path}"

        # Download
        client.download_file(bucket, key, local_path)
        return f"Downloaded: {relative_path}"

    # Parallel download
    downloaded = 0
    skipped = 0
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(download_file, key): key for key in matching_keys}
        for future in as_completed(futures):
            result = future.result()
            if "Downloaded" in result:
                downloaded += 1
            else:
                skipped += 1
            if (downloaded + skipped) % 10 == 0:
                logger.info(
                    f"Progress: {downloaded + skipped}/{len(matching_keys)} "
                    f"(downloaded: {downloaded}, skipped: {skipped})"
                )

    logger.info(f"Download complete: {downloaded} downloaded, {skipped} skipped")
    logger.info(f"Dataset saved to: {local_dir}")

    return local_dir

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

"""Shared Lance dataset-spec fields."""

from collections.abc import Mapping
from dataclasses import dataclass, field


def normalize_lance_uri(uri: str) -> str:
    """Normalize native and S3-compatible GCS aliases for identity checks."""
    normalized_uri = uri.rstrip("/")
    if normalized_uri.startswith("gs://"):
        return f"s3://{normalized_uri.removeprefix('gs://')}"
    return normalized_uri


def validate_filtered_row_index_cache_identity(
    metadata: Mapping[str, str],
    *,
    cache_uri: str,
    source_lance_uri: str,
    combined_filter: str,
    opened_source_version: int,
) -> None:
    """Fail closed when an HR source filter relies on an incompatible row-index cache."""
    errors: list[str] = []
    cached_source_uri = metadata.get("source_lance_uri")
    if cached_source_uri is None or normalize_lance_uri(cached_source_uri) != normalize_lance_uri(source_lance_uri):
        errors.append(f"source_lance_uri={cached_source_uri!r}, expected {source_lance_uri!r}")
    cached_filter = metadata.get("combined_filter")
    if cached_filter != combined_filter:
        errors.append(f"combined_filter={cached_filter!r}, expected {combined_filter!r}")
    cached_version = metadata.get("source_version")
    if cached_version is None:
        errors.append("source_version is missing")
    elif cached_version != str(opened_source_version):
        errors.append(f"source_version={cached_version!r}, opened source version={opened_source_version!r}")
    if errors:
        raise ValueError(f"Filtered row-index cache {cache_uri!r} identity mismatch: " + "; ".join(errors))


def has_same_orientation(
    source_size_wh: tuple[int, int],
    target_size_wh: tuple[int, int],
) -> bool:
    """Return whether source and target are both landscape, portrait, or square."""
    source_width, source_height = source_size_wh
    target_width, target_height = target_size_wh
    source_delta = source_width - source_height
    target_delta = target_width - target_height
    return (source_delta == 0 and target_delta == 0) or source_delta * target_delta > 0


def combine_lance_filters(lance_filters: tuple[str, ...]) -> str:
    """Return predicates as one stable parenthesized SQL expression."""
    if not lance_filters:
        return ""
    combined_filter = " OR ".join(f"({lance_filter})" for lance_filter in lance_filters)
    if len(lance_filters) == 1:
        return combined_filter
    return f"({combined_filter})"


@dataclass
class LanceBaseDatasetSpec:
    """Storage identity shared by video, image, and Action Lance sources.

    ``lance_uri`` is always the training-facing S3-compatible URI. The offline
    cache builder continues to read that URI through the training source, but
    writes the cache through its native ``gs://`` alias by default. Set
    ``use_native_gcs_for_cache_write=False`` only for non-GCS storage.
    """

    name: str
    lance_uri: str
    use_native_gcs_for_cache_write: bool = field(default=True, kw_only=True)

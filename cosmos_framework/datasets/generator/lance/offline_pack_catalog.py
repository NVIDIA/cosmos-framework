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

"""Contracts for the simplified offline packing artifact layout.

The sample catalog is shared by every context length that uses the same source
snapshot and preprocessing profile. A context-specific pack index contains only
the deterministic grouping of catalog rows into logical training samples.

This module intentionally coexists with the v3 ``plan.lance`` artifact schema.
It does not change or invalidate already sealed production plans.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from cosmos_framework.datasets.generator.lance.offline_pack_rollout import (
    canonical_json_sha256,
    canonicalize_rollout_value,
)

SAMPLE_CATALOG_DESCRIPTOR_FORMAT_VERSION = "1"
PACK_INDEX_DESCRIPTOR_FORMAT_VERSION = "1"

SAMPLE_CATALOG_DESCRIPTOR_KIND = "lance_offline_pack_sample_catalog_descriptor"
PACK_INDEX_DESCRIPTOR_KIND = "lance_offline_pack_index_descriptor"

SAMPLE_CATALOG_REQUIRED_COLUMNS = (
    "plan_pass",
    "group_index",
    "source_row_id",
    "seq_len",
    "occurrence",
    "compatibility_key",
)
PACK_INDEX_REQUIRED_COLUMNS = (
    "pack_id",
    "plan_pass",
    "members",
    "total_tokens",
    "packed_tokens",
    "num_samples",
    "compatibility_key",
)

_CATALOG_DATASET_REQUIRED_KEYS = (
    "name",
    "cache_name",
    "num_groups",
    "num_conversation_rows",
    "source_lance_uri",
    "source_version",
    "source_transaction_uuid",
    "grouping_mode",
    "packing_sample_unit",
)
_CATALOG_DATASET_OPTIONAL_KEYS = (
    "filter_sql",
    "augmentor_url_root",
)
_SHA256_KEYS = (
    "catalog_id",
    "preprocessing_fingerprint",
)


def _validate_path_segment(label: str, value: str) -> str:
    if not value or any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for character in value
    ):
        raise ValueError(f"{label} must be one non-empty path-safe segment.")
    return value


def _validate_sha256(label: str, value: object) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be one lowercase 64-character SHA-256 digest.")
    return value


def _join_uri(root_uri: str, *segments: str) -> str:
    if not root_uri:
        raise ValueError("Artifact root URI must be non-empty.")
    return "/".join((root_uri.rstrip("/"), *segments))


def sample_catalog_dataset_identity(dataset: Mapping[str, Any]) -> dict[str, Any]:
    """Return row-index-free source identity for one dataset population."""
    missing = [key for key in _CATALOG_DATASET_REQUIRED_KEYS if key not in dataset]
    if missing:
        raise ValueError(f"Sample catalog dataset is missing identity fields {missing}.")
    identity = {key: dataset.get(key) for key in (*_CATALOG_DATASET_REQUIRED_KEYS, *_CATALOG_DATASET_OPTIONAL_KEYS)}
    identity["name"] = str(identity["name"])
    identity["cache_name"] = _validate_path_segment("cache_name", str(identity["cache_name"]))
    identity["source_lance_uri"] = str(identity["source_lance_uri"])
    identity["source_version"] = str(identity["source_version"])
    transaction_uuid = identity["source_transaction_uuid"]
    if not isinstance(transaction_uuid, str) or not transaction_uuid.strip():
        raise ValueError("Sample catalog must pin a non-empty source_transaction_uuid; rebuild unpinned catalogs.")
    identity["num_groups"] = int(identity["num_groups"])
    identity["num_conversation_rows"] = int(identity["num_conversation_rows"])
    if not identity["name"] or not identity["source_lance_uri"] or not identity["source_version"]:
        raise ValueError("Sample catalog dataset name, source URI, and source version must be non-empty.")
    if identity["num_groups"] < 1 or identity["num_conversation_rows"] < identity["num_groups"]:
        raise ValueError("Sample catalog dataset population counts are invalid.")
    if identity["grouping_mode"] not in ("media_key", "conversation"):
        raise ValueError(f"Unsupported grouping mode {identity['grouping_mode']!r}.")
    if identity["packing_sample_unit"] != "conversation_row":
        raise ValueError("The simplified catalog currently requires packing_sample_unit='conversation_row'.")
    return canonicalize_rollout_value(identity)


def sample_catalog_uri(
    catalog_root_uri: str,
    *,
    cache_name: str,
    preprocessing_fingerprint: str,
    catalog_id: str,
) -> str:
    """Return the immutable source/preprocessing-specific catalog path."""
    return _join_uri(
        catalog_root_uri,
        _validate_path_segment("cache_name", cache_name),
        _validate_sha256("preprocessing_fingerprint", preprocessing_fingerprint),
        _validate_sha256("catalog_id", catalog_id),
        "catalog.lance",
    )


def build_sample_catalog_descriptor(
    dataset: Mapping[str, Any],
    *,
    preprocessing_contract: Mapping[str, Any],
    catalog_root_uri: str,
) -> dict[str, Any]:
    """Describe one reusable sample-length catalog without a row-index cache.

    ``preprocessing_contract`` must contain every setting that can change a
    sample's runtime length. Context variants may share this catalog only when
    that contract is identical.
    """
    dataset_identity = sample_catalog_dataset_identity(dataset)
    if not isinstance(preprocessing_contract, Mapping) or not preprocessing_contract:
        raise ValueError("preprocessing_contract must be a non-empty mapping.")
    normalized_preprocessing = canonicalize_rollout_value(preprocessing_contract)
    preprocessing_fingerprint = canonical_json_sha256(
        {
            "format_version": SAMPLE_CATALOG_DESCRIPTOR_FORMAT_VERSION,
            "kind": "lance_offline_pack_preprocessing_profile",
            "preprocessing": normalized_preprocessing,
        }
    )
    catalog_contract = {
        "format_version": SAMPLE_CATALOG_DESCRIPTOR_FORMAT_VERSION,
        "kind": "lance_offline_pack_sample_catalog",
        "dataset": dataset_identity,
        "preprocessing_fingerprint": preprocessing_fingerprint,
    }
    catalog_id = canonical_json_sha256(catalog_contract)
    descriptor = canonicalize_rollout_value(
        {
            "format_version": SAMPLE_CATALOG_DESCRIPTOR_FORMAT_VERSION,
            "kind": SAMPLE_CATALOG_DESCRIPTOR_KIND,
            "catalog_id": catalog_id,
            "preprocessing_fingerprint": preprocessing_fingerprint,
            "preprocessing": normalized_preprocessing,
            "dataset": dataset_identity,
            "required_columns": list(SAMPLE_CATALOG_REQUIRED_COLUMNS),
            "catalog_uri": sample_catalog_uri(
                catalog_root_uri,
                cache_name=str(dataset_identity["cache_name"]),
                preprocessing_fingerprint=preprocessing_fingerprint,
                catalog_id=catalog_id,
            ),
        }
    )
    validate_sample_catalog_descriptor(descriptor)
    return descriptor


def validate_sample_catalog_descriptor(descriptor: Mapping[str, Any]) -> None:
    if "lance_version" in descriptor and (
        type(descriptor["lance_version"]) is not int or descriptor["lance_version"] < 1
    ):
        raise ValueError("Published sample catalogs require a positive pinned Lance version.")
    if descriptor.get("format_version") != SAMPLE_CATALOG_DESCRIPTOR_FORMAT_VERSION:
        raise ValueError(f"Unsupported sample catalog descriptor version {descriptor.get('format_version')!r}.")
    if descriptor.get("kind") != SAMPLE_CATALOG_DESCRIPTOR_KIND:
        raise ValueError(f"Unexpected sample catalog descriptor kind {descriptor.get('kind')!r}.")
    for key in (*_SHA256_KEYS, "preprocessing", "dataset", "required_columns", "catalog_uri"):
        if key not in descriptor:
            raise ValueError(f"Sample catalog descriptor is missing {key!r}.")
    catalog_id = _validate_sha256("catalog_id", descriptor["catalog_id"])
    preprocessing_fingerprint = _validate_sha256("preprocessing_fingerprint", descriptor["preprocessing_fingerprint"])
    preprocessing = descriptor["preprocessing"]
    if not isinstance(preprocessing, Mapping) or not preprocessing:
        raise ValueError("Sample catalog descriptor has no preprocessing contract.")
    expected_preprocessing_fingerprint = canonical_json_sha256(
        {
            "format_version": SAMPLE_CATALOG_DESCRIPTOR_FORMAT_VERSION,
            "kind": "lance_offline_pack_preprocessing_profile",
            "preprocessing": canonicalize_rollout_value(preprocessing),
        }
    )
    if preprocessing_fingerprint != expected_preprocessing_fingerprint:
        raise ValueError("Sample catalog preprocessing fingerprint does not match its contract.")
    dataset = sample_catalog_dataset_identity(descriptor["dataset"])
    expected_catalog_id = canonical_json_sha256(
        {
            "format_version": SAMPLE_CATALOG_DESCRIPTOR_FORMAT_VERSION,
            "kind": "lance_offline_pack_sample_catalog",
            "dataset": dataset,
            "preprocessing_fingerprint": preprocessing_fingerprint,
        }
    )
    if catalog_id != expected_catalog_id:
        raise ValueError("Sample catalog ID does not match its source and preprocessing contract.")
    required_columns = tuple(descriptor["required_columns"])
    if required_columns != SAMPLE_CATALOG_REQUIRED_COLUMNS:
        raise ValueError("Sample catalog descriptor has an unsupported column contract.")
    expected_suffix = "/".join(
        (
            str(dataset["cache_name"]),
            preprocessing_fingerprint,
            catalog_id,
            "catalog.lance",
        )
    )
    if not isinstance(descriptor["catalog_uri"], str) or not descriptor["catalog_uri"].endswith(expected_suffix):
        raise ValueError("Sample catalog URI does not match its immutable descriptor identity.")


def pack_index_uri(
    pack_index_root_uri: str,
    *,
    cache_name: str,
    preprocessing_fingerprint: str,
    context_budget: int,
    packing_fingerprint: str,
) -> str:
    """Return the explicit dataset/profile/context/packing artifact path."""
    if int(context_budget) < 1:
        raise ValueError("context_budget must be positive.")
    return _join_uri(
        pack_index_root_uri,
        _validate_path_segment("cache_name", cache_name),
        _validate_sha256("preprocessing_fingerprint", preprocessing_fingerprint),
        f"ctx{int(context_budget)}",
        _validate_sha256("packing_fingerprint", packing_fingerprint),
        "pack_index.lance",
    )


def build_pack_index_descriptor(
    catalog_descriptor: Mapping[str, Any],
    *,
    context_budget: int,
    packing_contract: Mapping[str, Any],
    pack_index_root_uri: str,
) -> dict[str, Any]:
    """Describe one context-specific deterministic grouping of catalog rows."""
    validate_sample_catalog_descriptor(catalog_descriptor)
    if int(context_budget) < 1:
        raise ValueError("context_budget must be positive.")
    if not isinstance(packing_contract, Mapping) or not packing_contract:
        raise ValueError("packing_contract must be a non-empty mapping.")
    normalized_packing = canonicalize_rollout_value(packing_contract)
    packing_identity = {
        "format_version": PACK_INDEX_DESCRIPTOR_FORMAT_VERSION,
        "kind": "lance_offline_pack_index",
        "catalog_id": catalog_descriptor["catalog_id"],
        "context_budget": int(context_budget),
        "packing": normalized_packing,
    }
    packing_fingerprint = canonical_json_sha256(packing_identity)
    dataset = canonicalize_rollout_value(catalog_descriptor["dataset"])
    descriptor = canonicalize_rollout_value(
        {
            "format_version": PACK_INDEX_DESCRIPTOR_FORMAT_VERSION,
            "kind": PACK_INDEX_DESCRIPTOR_KIND,
            "pack_index_id": packing_fingerprint,
            "packing_fingerprint": packing_fingerprint,
            "preprocessing_fingerprint": catalog_descriptor["preprocessing_fingerprint"],
            "preprocessing": catalog_descriptor["preprocessing"],
            "context_budget": int(context_budget),
            "packing": normalized_packing,
            "required_columns": list(PACK_INDEX_REQUIRED_COLUMNS),
            "dataset": dataset,
            "sample_catalog": {
                "catalog_id": catalog_descriptor["catalog_id"],
                "catalog_uri": catalog_descriptor["catalog_uri"],
                "preprocessing_fingerprint": catalog_descriptor["preprocessing_fingerprint"],
                **(
                    {"lance_version": catalog_descriptor["lance_version"]}
                    if "lance_version" in catalog_descriptor
                    else {}
                ),
            },
            "pack_index_uri": pack_index_uri(
                pack_index_root_uri,
                cache_name=str(dataset["cache_name"]),
                preprocessing_fingerprint=str(catalog_descriptor["preprocessing_fingerprint"]),
                context_budget=int(context_budget),
                packing_fingerprint=packing_fingerprint,
            ),
        }
    )
    validate_pack_index_descriptor(descriptor)
    return descriptor


def validate_pack_index_descriptor(descriptor: Mapping[str, Any]) -> None:
    if descriptor.get("format_version") != PACK_INDEX_DESCRIPTOR_FORMAT_VERSION:
        raise ValueError(f"Unsupported pack index descriptor version {descriptor.get('format_version')!r}.")
    if descriptor.get("kind") != PACK_INDEX_DESCRIPTOR_KIND:
        raise ValueError(f"Unexpected pack index descriptor kind {descriptor.get('kind')!r}.")
    for key in (
        "pack_index_id",
        "packing_fingerprint",
        "preprocessing_fingerprint",
        "preprocessing",
        "context_budget",
        "packing",
        "required_columns",
        "dataset",
        "sample_catalog",
        "pack_index_uri",
    ):
        if key not in descriptor:
            raise ValueError(f"Pack index descriptor is missing {key!r}.")
    pack_index_id = _validate_sha256("pack_index_id", descriptor["pack_index_id"])
    packing_fingerprint = _validate_sha256("packing_fingerprint", descriptor["packing_fingerprint"])
    descriptor_preprocessing_fingerprint = _validate_sha256(
        "preprocessing_fingerprint", descriptor["preprocessing_fingerprint"]
    )
    preprocessing = descriptor["preprocessing"]
    if not isinstance(preprocessing, Mapping) or not preprocessing:
        raise ValueError("Pack index descriptor has no preprocessing contract.")
    expected_preprocessing_fingerprint = canonical_json_sha256(
        {
            "format_version": SAMPLE_CATALOG_DESCRIPTOR_FORMAT_VERSION,
            "kind": "lance_offline_pack_preprocessing_profile",
            "preprocessing": canonicalize_rollout_value(preprocessing),
        }
    )
    if descriptor_preprocessing_fingerprint != expected_preprocessing_fingerprint:
        raise ValueError("Pack index preprocessing fingerprint does not match its contract.")
    if pack_index_id != packing_fingerprint:
        raise ValueError("Pack index ID must equal its packing fingerprint.")
    required_columns = tuple(descriptor["required_columns"])
    if required_columns != PACK_INDEX_REQUIRED_COLUMNS:
        raise ValueError("Pack index descriptor has an unsupported column contract.")
    dataset = sample_catalog_dataset_identity(descriptor["dataset"])
    sample_catalog = descriptor["sample_catalog"]
    if not isinstance(sample_catalog, Mapping):
        raise ValueError("Pack index descriptor has no sample_catalog mapping.")
    catalog_id = _validate_sha256("catalog_id", sample_catalog.get("catalog_id"))
    preprocessing_fingerprint = _validate_sha256(
        "preprocessing_fingerprint", sample_catalog.get("preprocessing_fingerprint")
    )
    if descriptor_preprocessing_fingerprint != preprocessing_fingerprint:
        raise ValueError("Pack index preprocessing fingerprint does not match its sample catalog.")
    expected_catalog_id = canonical_json_sha256(
        {
            "format_version": SAMPLE_CATALOG_DESCRIPTOR_FORMAT_VERSION,
            "kind": "lance_offline_pack_sample_catalog",
            "dataset": dataset,
            "preprocessing_fingerprint": preprocessing_fingerprint,
        }
    )
    if catalog_id != expected_catalog_id:
        raise ValueError("Pack index catalog ID does not match its source and preprocessing contract.")
    expected_catalog_suffix = "/".join(
        (
            str(dataset["cache_name"]),
            preprocessing_fingerprint,
            catalog_id,
            "catalog.lance",
        )
    )
    if not isinstance(sample_catalog.get("catalog_uri"), str) or not sample_catalog["catalog_uri"].endswith(
        expected_catalog_suffix
    ):
        raise ValueError("Pack index sample catalog URI does not match its catalog ID.")
    context_budget = int(descriptor["context_budget"])
    if context_budget < 1:
        raise ValueError("Pack index context_budget must be positive.")
    expected_fingerprint = canonical_json_sha256(
        {
            "format_version": PACK_INDEX_DESCRIPTOR_FORMAT_VERSION,
            "kind": "lance_offline_pack_index",
            "catalog_id": catalog_id,
            "context_budget": context_budget,
            "packing": canonicalize_rollout_value(descriptor["packing"]),
        }
    )
    if packing_fingerprint != expected_fingerprint:
        raise ValueError("Pack index packing fingerprint does not match its contract.")
    expected_suffix = "/".join(
        (
            str(dataset["cache_name"]),
            preprocessing_fingerprint,
            f"ctx{context_budget}",
            packing_fingerprint,
            "pack_index.lance",
        )
    )
    if not isinstance(descriptor["pack_index_uri"], str) or not descriptor["pack_index_uri"].endswith(expected_suffix):
        raise ValueError("Pack index URI does not match its immutable descriptor identity.")


def descriptor_pack_index_uri(descriptor: Mapping[str, Any]) -> str:
    """Resolve a simplified pack index or a legacy v3 plan path."""
    value = descriptor.get("pack_index_uri", descriptor.get("plan_uri"))
    if not isinstance(value, str) or not value:
        raise ValueError("Offline pack descriptor has neither pack_index_uri nor plan_uri.")
    return value


def descriptor_pack_index_id(descriptor: Mapping[str, Any]) -> str:
    """Resolve a simplified pack-index ID or a legacy v3 artifact ID."""
    value = descriptor.get("pack_index_id", descriptor.get("artifact_id"))
    return _validate_sha256("pack index ID", value)


def sample_catalog_descriptor_from_pack_index_descriptor(
    descriptor: Mapping[str, Any],
) -> dict[str, Any]:
    """Recover the complete reusable-catalog descriptor embedded in a pack descriptor."""
    validate_pack_index_descriptor(descriptor)
    sample_catalog = descriptor["sample_catalog"]
    recovered = canonicalize_rollout_value(
        {
            "format_version": SAMPLE_CATALOG_DESCRIPTOR_FORMAT_VERSION,
            "kind": SAMPLE_CATALOG_DESCRIPTOR_KIND,
            "catalog_id": sample_catalog["catalog_id"],
            "preprocessing_fingerprint": descriptor["preprocessing_fingerprint"],
            "preprocessing": descriptor["preprocessing"],
            "dataset": descriptor["dataset"],
            "required_columns": list(SAMPLE_CATALOG_REQUIRED_COLUMNS),
            "catalog_uri": sample_catalog["catalog_uri"],
            **({"lance_version": sample_catalog["lance_version"]} if "lance_version" in sample_catalog else {}),
        }
    )
    validate_sample_catalog_descriptor(recovered)
    return recovered

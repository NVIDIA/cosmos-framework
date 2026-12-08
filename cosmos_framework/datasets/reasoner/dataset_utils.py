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

"""
Helper utilities for dataset management with namespacing and validation.

This module provides simple helper functions to:
- Add namespace prefixes to DATAINFO and data_weight_dict
- Combine multiple url_to_category functions
- Validate data weights against DATAINFO
- Check for category collisions
"""

from typing import Callable, Dict, List, Optional, Tuple

from cosmos_framework.datasets.reasoner.utils import DataSource
from cosmos_framework.runtime.logging import log

# Namespace separator - use __ instead of : for Hydra compatibility
NAMESPACE_SEP = "__"


def add_namespace_to_datainfo(datainfo: Dict[str, DataSource], namespace: str) -> Dict[str, DataSource]:
    """
    Add namespace prefix to all categories in DATAINFO.

    This prevents category name collisions when merging multiple datasets.

    Args:
        datainfo: Original DATAINFO dict
            Example: {"video_critic": DataSource(...), "dataset2": DataSource(...)}
        namespace: Namespace identifier (e.g., "reason1p1", "eagle")

    Returns:
        DATAINFO with namespaced categories
            Example: {"reason1p1__video_critic": DataSource(...), "reason1p1__dataset2": DataSource(...)}

    Example:
        >>> datainfo_namespaced = add_namespace_to_datainfo(DATAINFO_1P1, "reason1p1")
        >>> # Now all categories have "reason1p1__" prefix
    """
    if not isinstance(datainfo, dict):
        raise TypeError(f"datainfo must be a dict, got {type(datainfo)}")
    if not isinstance(namespace, str) or not namespace:
        raise ValueError(f"namespace must be a non-empty string, got {namespace!r}")

    return {f"{namespace}{NAMESPACE_SEP}{k}": v for k, v in datainfo.items()}


def add_namespace_to_weights(weights: Dict[str, float], namespace: str) -> Dict[str, float]:
    """
    Add namespace prefix to all categories in data_weight_dict.

    Args:
        weights: Original weight dict
            Example: {"video_critic": 0.25, "dataset2": 0.5}
        namespace: Namespace identifier (e.g., "reason1p1", "eagle")

    Returns:
        Weight dict with namespaced categories
            Example: {"reason1p1__video_critic": 0.25, "reason1p1__dataset2": 0.5}

    Example:
        >>> weights_namespaced = add_namespace_to_weights(data_weight_1p1, "reason1p1")
    """
    if not isinstance(weights, dict):
        raise TypeError(f"weights must be a dict, got {type(weights)}")
    if not isinstance(namespace, str) or not namespace:
        raise ValueError(f"namespace must be a non-empty string, got {namespace!r}")

    return {f"{namespace}{NAMESPACE_SEP}{k}": v for k, v in weights.items()}


def combine_url_to_category(
    *url_to_category_fns: Tuple[Callable[[str], Optional[str]], str, List[str]],
) -> Callable[[str], Optional[str]]:
    """
    Combine multiple url_to_category functions with namespace prefixes.

    This allows seamless merging of datasets without manual function chaining.
    Each function is tried in order, and the first match is returned with its namespace.

    Args:
        url_to_category_fns: Variable number of (function, namespace) tuples
            Each tuple contains:
            - function: url_to_category function that returns category name or None
            - namespace: Namespace prefix to add to the returned category
            - candidate_categories: List of candidate categories to match against. If None, any category is allowed.
    Returns:
        Combined function that returns namespaced category or None

    Example:
        >>> combined = combine_url_to_category(
        ...     (url_to_category_reason1p1, "reason1p1", ["dataset1", "dataset2"]),
        ...     (url_to_category_eagle, "eagle", ["dataset3", "dataset4"])
        ... )
        >>> result = combined("cosmos_reason1/understanding/dataset2/v0/001.tar")
        >>> # Returns "reason1p1__dataset2" if matched by reason1p1 function
    """
    if not url_to_category_fns:
        raise ValueError("Must provide at least one url_to_category function")

    for fn, namespace, candidate_categories in url_to_category_fns:
        if not callable(fn):
            raise TypeError(f"Expected callable, got {type(fn)} for namespace {namespace}")
        if not isinstance(namespace, str) or not namespace:
            raise ValueError(f"namespace must be a non-empty string, got {namespace!r}")

    def combined(url: str) -> Optional[str]:
        """Try each url_to_category function in order."""
        for fn, namespace, candidate_categories in url_to_category_fns:
            category = fn(url)
            if category is not None:
                if candidate_categories is not None and category not in candidate_categories:
                    continue
                return f"{namespace}{NAMESPACE_SEP}{category}"
        return None

    # Store metadata for debugging
    combined._source_functions = url_to_category_fns  # type: ignore
    return combined


def validate_weights(datainfo: Dict[str, DataSource], data_weight_dict: Dict[str, float], strict: bool = True) -> None:
    """
    Validate that data_weight_dict is consistent with DATAINFO.

    This catches configuration errors at import/config time instead of runtime.

    Args:
        datainfo: Full DATAINFO dict (should have namespaced categories)
        data_weight_dict: Weight dict (should have namespaced categories)
        strict: If True, raise error for unknown categories. If False, only warn.

    Raises:
        ValueError: If validation fails (unknown categories in data_weight_dict)

    Example:
        >>> validate_weights(DATAINFO, data_weight_dict)
        >>> # Raises clear error if typo like "video_critik" instead of "video_critic"
    """
    if not isinstance(datainfo, dict):
        raise TypeError(f"datainfo must be a dict, got {type(datainfo)}")
    if not isinstance(data_weight_dict, dict):
        raise TypeError(f"data_weight_dict must be a dict, got {type(data_weight_dict)}")

    datainfo_cats = set(datainfo.keys())
    weight_cats = set(data_weight_dict.keys())

    # Check for categories in weights but not in DATAINFO (typos, misconfigurations)
    unknown = weight_cats - datainfo_cats
    error_msg = ""
    if unknown:
        error_msg = (
            f"Categories in data_weight_dict not found in DATAINFO:\n  {sorted(unknown)}\n\nAvailable categories:\n"
        )
        # Show first 20 categories
        available = sorted(datainfo_cats)
        if len(available) <= 20:
            error_msg += f"  {available}\n"
        else:
            error_msg += f"  {available[:20]}\n  ... and {len(available) - 20} more\n"
        error_msg += f"  (total: {len(datainfo_cats)} categories)\n"

        if strict:
            raise ValueError(error_msg)
        else:
            error_msg = "Warning: " + error_msg

    # Warn about categories in DATAINFO but not in weights (will be skipped during training)
    unused = datainfo_cats - weight_cats
    if unused:
        log.info(
            f"Info: {len(unused)} categories in DATAINFO without weights (will be skipped): {sorted(unused)[:3]}..."
        )

    return unused, error_msg


def check_for_collisions(datainfo: Dict[str, DataSource]) -> None:
    """
    Check that all category names in DATAINFO are unique.

    This should not happen if namespacing is used correctly, but provides
    an explicit safety check.

    Args:
        datainfo: DATAINFO dict to check

    Raises:
        ValueError: If duplicate categories found

    Example:
        >>> check_for_collisions(DATAINFO)
        >>> # Raises error if duplicate category names exist
    """
    if not isinstance(datainfo, dict):
        raise TypeError(f"datainfo must be a dict, got {type(datainfo)}")

    categories = list(datainfo.keys())
    unique_categories = set(categories)

    if len(categories) != len(unique_categories):
        from collections import Counter

        counts = Counter(categories)
        duplicates = {cat: count for cat, count in counts.items() if count > 1}
        raise ValueError(
            f"Duplicate categories found in DATAINFO:\n"
            f"  {duplicates}\n"
            f"This indicates a bug - categories should be unique.\n"
            f"If merging datasets, ensure namespaces are used correctly."
        )


def remove_namespace(namespaced_category: str) -> Tuple[str, str]:
    """
    Split namespaced category into (namespace, category).

    Args:
        namespaced_category: Category with namespace prefix (e.g., "reason1p1__video_critic")

    Returns:
        Tuple of (namespace, category) (e.g., ("reason1p1", "video_critic"))

    Raises:
        ValueError: If category is not namespaced

    Example:
        >>> namespace, category = remove_namespace("reason1p1__video_critic")
        >>> # namespace = "reason1p1", category = "video_critic"
    """
    if not isinstance(namespaced_category, str):
        raise TypeError(f"namespaced_category must be a string, got {type(namespaced_category)}")

    if NAMESPACE_SEP not in namespaced_category:
        raise ValueError(
            f"Category is not namespaced: {namespaced_category!r}\nExpected format: 'namespace{NAMESPACE_SEP}category'"
        )

    parts = namespaced_category.split(NAMESPACE_SEP, 1)
    return parts[0], parts[1]


def merge_data_sources(
    data_sources: Dict[str, Dict], normalize_weights: bool = True, validate: bool = True
) -> Tuple[Dict[str, DataSource], Callable[[str], Optional[str]], Dict[str, float]]:
    """
    Merge multiple data sources into a single unified dataset.

    This is the recommended way to combine datasets - it handles all the
    namespacing, merging, and validation automatically.

    Args:
        data_sources: Dict of namespace -> source config
            Each source config must have:
            - "datainfo": DATAINFO dict
            - "url_to_category_fn": url_to_category function
            - "data_weight": Dict[str, float]: weights for each category

            Optional fields:
            - "weight_ratio": Overall weight ratio (default: 1.0)

        normalize_weights: If True, normalize weights to sum to 1.0
        validate: If True, validate weights against DATAINFO

    Returns:
        Tuple of (DATAINFO, url_to_category, data_weight_dict):
        - DATAINFO: Merged and namespaced DATAINFO dict
        - url_to_category: Combined url_to_category function
        - data_weight_dict: Merged and namespaced weights dict

    Example:
        >>> data_sources = {
        ...     "reason1p0": {
        ...         "datainfo": DATAINFO_1P0,
        ...         "url_to_category_fn": url_to_category_1p0,
        ...         "data_weight": {...},  # category -> weight dict
        ...     },
        ...     "reason1p1": {
        ...         "datainfo": DATAINFO_1P1,
        ...         "url_to_category_fn": url_to_category_1p1,
        ...         "data_weight": {...},
        ...         "weight_ratio": 0.5,  # Overall weight for this source
        ...     }
        ... }
        >>> DATAINFO, url_to_category, data_weight_dict = merge_data_sources(data_sources)
    """
    log.info(f"Merging data sources: {data_sources.keys()}")
    if not isinstance(data_sources, dict) or not data_sources:
        raise ValueError("data_sources must be a non-empty dict")

    # Validate source configs
    for namespace, source in data_sources.items():
        if not isinstance(source, dict):
            raise TypeError(f"Source config for '{namespace}' must be a dict, got {type(source)}")

        required_fields = ["datainfo", "url_to_category_fn", "data_weight"]
        for field in required_fields:
            if field not in source:
                raise ValueError(f"Source '{namespace}' missing required field: {field}")

        if not isinstance(source["datainfo"], dict):
            raise TypeError(f"Source '{namespace}': datainfo must be a dict")
        if not callable(source["url_to_category_fn"]):
            raise TypeError(f"Source '{namespace}': url_to_category_fn must be callable")

    # Merge DATAINFO with namespaces
    merged_datainfo = {}
    for namespace, source in data_sources.items():
        namespaced = add_namespace_to_datainfo(source["datainfo"], namespace)
        merged_datainfo.update(namespaced)

    # Check for collisions
    check_for_collisions(merged_datainfo)

    # Combine url_to_category functions
    url_fns = [
        (source["url_to_category_fn"], namespace, list(source["data_weight"].keys()))
        for namespace, source in data_sources.items()
    ]
    combined_url_fn = combine_url_to_category(*url_fns)

    # Merge data weights
    merged_weights = {}
    for namespace, source in data_sources.items():
        data_weight = source["data_weight"]
        weight_ratio = source.get("weight_ratio", 1.0)

        if not isinstance(data_weight, dict):
            raise TypeError(f"Source '{namespace}': data_weight must be a dict, got {type(data_weight)}")

        weights = data_weight.copy()

        # Apply weight_ratio: normalize within source first if normalize_weights,
        # otherwise just scale by weight_ratio
        if normalize_weights:
            total = sum(weights.values())
            if total > 0:
                weights = {k: v / total * weight_ratio for k, v in weights.items()}
        else:
            weights = {k: v * weight_ratio for k, v in weights.items()}

        # Add namespaces to weights
        namespaced_weights = add_namespace_to_weights(weights, namespace)
        merged_weights.update(namespaced_weights)

    # Normalize weights if requested
    if normalize_weights:
        total_weight = sum(merged_weights.values())
        if total_weight > 0:
            merged_weights = {k: v / total_weight for k, v in merged_weights.items()}

    # Validate
    if validate:
        validate_weights(merged_datainfo, merged_weights)
    log.debug(f"Merged data sources: {merged_datainfo.keys()}")
    return merged_datainfo, combined_url_fn, merged_weights


__all__ = [
    "NAMESPACE_SEP",
    "add_namespace_to_datainfo",
    "add_namespace_to_weights",
    "combine_url_to_category",
    "validate_weights",
    "check_for_collisions",
    "remove_namespace",
    "merge_data_sources",
]

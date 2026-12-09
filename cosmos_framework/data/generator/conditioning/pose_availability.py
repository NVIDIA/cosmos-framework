# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# -----------------------------------------------------------------------------

"""Domain-independent pose availability carried before any identity fallback is built."""

import warnings
from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

CAMERA_POSE_AVAILABLE_KEY = "camera_pose_available"


def warn_missing_camera_pose() -> None:
    """Warn once per caller under Python's default warning filter, without logging every sample."""
    warnings.warn(
        "CaPE: pose information is missing; using original mRoPE for every token in this sample "
        "(video, action, other sensors, controls and captions).",
        RuntimeWarning,
        stacklevel=2,
    )


CAMERA_POSE_METADATA_KEY = "camera_pose_metadata"
CAPE_POSE_OBSERVATIONS_KEY = "cape_pose_observations"


class CapePoseObservation(TypedDict):
    """One consumed sample, before identity fallback obscures pose availability."""

    domain: str
    dataset: str
    sample: str
    expected: bool | None
    available: bool
    dropout: bool
    reason: str


def cape_pose_observations(batch: Mapping[str, Any], available: Sequence[bool]) -> list[CapePoseObservation]:
    """Attach source provenance to actual CaPE decisions; unknown expectation stays unknown.

    Metadata must be per sample, as produced by the joint loader. This record rides
    the CP payload; callbacks must never count the rank-local raw batch instead.
    """
    size = len(available)
    metadata = batch.get(CAMERA_POSE_METADATA_KEY) or [None] * size
    datasets = batch.get("source_dataset_name") or batch.get("dataset_name") or ["unknown"] * size
    samples = batch.get("__key__") or ["unknown"] * size
    # Direct inference callers may carry scalar labels; packed loaders carry lists.
    if isinstance(metadata, Mapping):
        metadata = [metadata] * size
    if isinstance(datasets, str):
        datasets = [datasets] * size
    if isinstance(samples, str):
        samples = [samples] * size
    result: list[CapePoseObservation] = []
    for present, source, dataset, sample in zip(available, metadata, datasets, samples, strict=True):
        source = source or {}
        result.append(
            CapePoseObservation(
                domain=str(source.get("domain") or "unknown"),
                dataset=str(source.get("dataset") or dataset or "unknown"),
                sample=str(source.get("sample") or sample or "unknown"),
                expected=source.get("expected"),
                available=present,
                dropout=bool(source.get("dropout", False)),
                reason="" if present else str(source.get("reason") or "incomplete_pose_set"),
            )
        )
    return result

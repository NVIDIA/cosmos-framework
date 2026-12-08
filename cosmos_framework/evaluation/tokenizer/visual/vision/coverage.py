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

"""Fail-closed sample coverage validation for tokenizer vision evaluation."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from cosmos_framework.evaluation.tokenizer.visual.sample_coverage import build_executed_sample_manifest
from cosmos_framework.evaluation.tokenizer.visual.vision.data import BundleItem


def _sample_identity(item: BundleItem) -> str:
    """Return the canonical identity of one vision benchmark item."""
    return f"{item.task}/{item.benchmark}/{item.key}"


def _require_finite_number(record: dict[str, Any], key: str, context: str) -> float:
    """Return one finite numeric record field or fail with sample context."""
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value)):
        raise ValueError(f"Vision evaluation {context} has invalid {key!r}: {value!r}.")
    return float(value)


def _require_positive_count(record: dict[str, Any], key: str, context: str) -> int:
    """Return one strictly positive integer record count."""
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Vision evaluation {context} has invalid {key!r}: {value!r}.")
    return value


def _validate_per_item_records(
    task: str,
    items: list[BundleItem],
    records: list[dict[str, Any]],
) -> None:
    """Validate exact keyed coverage and finite depth/normal record fields."""
    expected_keys = Counter((item.benchmark, item.key) for item in items)
    if any(count != 1 for count in expected_keys.values()):
        raise ValueError(f"Vision evaluation {task!r} selection contains duplicate benchmark/key pairs.")

    actual_keys: Counter[tuple[str, str]] = Counter()
    for record in records:
        benchmark = record.get("benchmark")
        sample_key = record.get("key")
        if not isinstance(benchmark, str) or not benchmark or not isinstance(sample_key, str) or not sample_key:
            raise ValueError(
                f"Vision evaluation {task!r} produced a record without benchmark/key identity: {record!r}."
            )
        context = f"{task}/{benchmark}/{sample_key}"
        actual_keys[(benchmark, sample_key)] += 1
        if task == "depth":
            valid_pixel_counts: dict[str, int] = {}
            for tag in ("codec", "tok"):
                valid_pixel_counts[tag] = _require_positive_count(record, f"{tag}_n", context)
                d1 = _require_finite_number(record, f"{tag}_d1", context)
                absrel = _require_finite_number(record, f"{tag}_absrel", context)
                if not 0.0 <= d1 <= 1.0 or absrel < 0.0:
                    raise ValueError(
                        f"Vision evaluation {context} has invalid {tag} depth metrics: "
                        f"n={valid_pixel_counts[tag]}, d1={d1}, absrel={absrel}."
                    )
            if valid_pixel_counts["tok"] != valid_pixel_counts["codec"]:
                raise ValueError(
                    f"Vision evaluation {context} discarded tokenizer depth pixels: "
                    f"codec_n={valid_pixel_counts['codec']}, tok_n={valid_pixel_counts['tok']}."
                )
        elif task == "normal":
            valid_pixel_counts: dict[str, int] = {}
            for tag in ("codec", "tok"):
                valid_pixel_counts[tag] = _require_positive_count(record, f"{tag}_n", context)
                mean_deg = _require_finite_number(record, f"{tag}_mean_deg", context)
                median_deg = _require_finite_number(record, f"{tag}_median_deg", context)
                if not 0.0 <= mean_deg <= 180.0 or not 0.0 <= median_deg <= 180.0:
                    raise ValueError(
                        f"Vision evaluation {context} has invalid {tag} normal angles: "
                        f"mean={mean_deg}, median={median_deg}."
                    )
                for threshold in (11.25, 22.5, 30.0):
                    fraction = _require_finite_number(record, f"{tag}_within_{threshold}", context)
                    if not 0.0 <= fraction <= 1.0:
                        raise ValueError(
                            f"Vision evaluation {context} has invalid {tag} normal threshold fraction "
                            f"within {threshold} degrees: {fraction}."
                        )
            if valid_pixel_counts["tok"] != valid_pixel_counts["codec"]:
                raise ValueError(
                    f"Vision evaluation {context} discarded tokenizer normal pixels: "
                    f"codec_n={valid_pixel_counts['codec']}, tok_n={valid_pixel_counts['tok']}."
                )
        else:
            raise ValueError(f"Per-item vision coverage is unsupported for task {task!r}.")

    if actual_keys != expected_keys:
        missing = sorted((benchmark, key) for benchmark, key in (expected_keys - actual_keys))
        duplicates = sorted(
            (benchmark, key, count)
            for (benchmark, key), count in actual_keys.items()
            if count > expected_keys.get((benchmark, key), 0)
        )
        unexpected = sorted((benchmark, key) for benchmark, key in actual_keys if (benchmark, key) not in expected_keys)
        raise ValueError(
            f"Vision evaluation {task!r} sample coverage mismatch: "
            f"missing={missing[:10]}, duplicates={duplicates[:10]}, unexpected={unexpected[:10]}."
        )


def _validate_segmentation_records(items: list[BundleItem], records: list[dict[str, Any]]) -> None:
    """Validate exact image counts for rank-aggregated segmentation records."""
    expected_counts = Counter(item.benchmark for item in items)
    expected_keys = Counter((item.benchmark, item.key) for item in items)
    if any(count != 1 for count in expected_keys.values()):
        raise ValueError("Vision segmentation selection contains duplicate benchmark/key pairs.")
    actual_counts: Counter[str] = Counter()
    actual_keys: Counter[tuple[str, str]] = Counter()
    benchmark_class_counts: dict[str, int] = {}
    for record in records:
        benchmark = record.get("benchmark")
        if not isinstance(benchmark, str) or benchmark not in expected_counts:
            raise ValueError(f"Vision segmentation produced an unexpected benchmark record: {benchmark!r}.")
        context = f"seg/{benchmark}"
        n_images = _require_positive_count(record, "n_images", context)
        actual_counts[benchmark] += n_images
        sample_keys = record.get("sample_keys")
        if (
            not isinstance(sample_keys, list)
            or len(sample_keys) != n_images
            or any(not isinstance(sample_key, str) or not sample_key for sample_key in sample_keys)
        ):
            raise ValueError(f"Vision evaluation {context} has invalid exact sample-key coverage.")
        actual_keys.update((benchmark, sample_key) for sample_key in sample_keys)
        num_classes = _require_positive_count(record, "num_classes", context)
        previous_num_classes = benchmark_class_counts.setdefault(benchmark, num_classes)
        if previous_num_classes != num_classes:
            raise ValueError(
                f"Vision evaluation {context} has inconsistent num_classes: {previous_num_classes} and {num_classes}."
            )
        tag_totals: dict[str, int] = {}
        for key in ("codec_cm", "tok_cm"):
            matrix = record.get(key)
            if (
                not isinstance(matrix, list)
                or len(matrix) != num_classes
                or any(not isinstance(row, list) or len(row) != num_classes for row in matrix)
            ):
                raise ValueError(f"Vision evaluation {context} has an invalid {key} shape.")
            matrix_values = [value for row in matrix for value in row]
            if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in matrix_values):
                raise ValueError(f"Vision evaluation {context} has invalid non-count values in {key}.")
            tag_totals[key.removesuffix("_cm")] = sum(matrix_values)
        for key in ("codec_fn", "tok_fn"):
            values = record.get(key)
            if not isinstance(values, list) or len(values) != num_classes:
                raise ValueError(f"Vision evaluation {context} has an invalid {key} shape.")
            if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
                raise ValueError(f"Vision evaluation {context} has invalid non-count values in {key}.")
            tag_totals[key.removesuffix("_fn")] += sum(values)
        if tag_totals["codec"] <= 0 or tag_totals["codec"] != tag_totals["tok"]:
            raise ValueError(f"Vision evaluation {context} has invalid segmentation pixel coverage: {tag_totals}.")

    if actual_counts != expected_counts:
        raise ValueError(
            "Vision segmentation sample coverage mismatch: "
            f"expected={dict(sorted(expected_counts.items()))}, actual={dict(sorted(actual_counts.items()))}."
        )
    if actual_keys != expected_keys:
        raise ValueError(
            "Vision segmentation exact sample-key coverage mismatch: "
            f"expected={dict(sorted(expected_keys.items()))}, actual={dict(sorted(actual_keys.items()))}."
        )


def validate_vision_task_coverage(
    task: str,
    items: list[BundleItem],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate one task and return its immutable expected/executed sample manifest."""
    if not items:
        raise ValueError(f"Vision evaluation task {task!r} selected zero samples.")
    if any(item.task != task for item in items):
        raise ValueError(f"Vision evaluation task {task!r} received items from another task.")
    if task in {"depth", "normal"}:
        _validate_per_item_records(task, items, records)
    elif task == "seg":
        _validate_segmentation_records(items, records)
    else:
        raise ValueError(f"Unsupported vision evaluation task {task!r}.")

    selected_keys = [_sample_identity(item) for item in items]
    return build_executed_sample_manifest(
        f"vision_online_canary/{task}",
        selected_keys,
        len(selected_keys),
        protocol_expected_sample_count=len(selected_keys),
    )


__all__ = ["validate_vision_task_coverage"]

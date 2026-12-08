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

"""Executed-sample identity tracking shared by tokenizer evaluation entry points."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterator, Mapping
from typing import Any

import torch
import torch.distributed as dist

from cosmos_framework.data.tokenizer.visual.dataset_identity import (
    _canonical_json_sha256,
    build_dataset_identity,
)


def batch_sample_keys(batch: Any) -> list[str]:
    """Return validated sample keys from one collated evaluation batch."""
    if not isinstance(batch, Mapping):
        raise TypeError(f"Expected a mapping batch, got {type(batch).__name__}.")
    raw_keys = batch.get("__key__")
    if isinstance(raw_keys, str | bytes):
        raw_keys = [raw_keys]
    if not isinstance(raw_keys, list | tuple) or not raw_keys:
        raise ValueError("Missing a non-empty collated __key__ list.")

    keys: list[str] = []
    for raw_key in raw_keys:
        if isinstance(raw_key, bytes):
            key = raw_key.decode("utf-8")
        elif isinstance(raw_key, str):
            key = raw_key
        else:
            raise TypeError(f"Expected string __key__ values, got {type(raw_key).__name__}.")
        if not key:
            raise ValueError("Encountered an empty __key__ value.")
        keys.append(key)
    return keys


class ExecutedKeyTrackingDataloader:
    """Track keys in the batches actually consumed by an evaluator."""

    dataloader: Any
    skip_first_batches: int
    track_temporal_frames: bool
    local_keys: list[str]
    local_key_errors: list[str]
    local_temporal_frame_counts: list[tuple[str, int]]
    local_temporal_errors: list[str]

    def __init__(
        self,
        dataloader: Any,
        *,
        skip_first_batches: int = 0,
        track_temporal_frames: bool = False,
    ) -> None:
        if skip_first_batches < 0:
            raise ValueError(f"skip_first_batches must be non-negative, got {skip_first_batches}.")
        self.dataloader = dataloader
        self.skip_first_batches = skip_first_batches
        self.track_temporal_frames = track_temporal_frames
        self.local_keys = []
        self.local_key_errors = []
        self.local_temporal_frame_counts = []
        self.local_temporal_errors = []

    def __iter__(self) -> Iterator[Any]:
        """Yield wrapped batches while recording key-capture failures for coordinated handling."""
        for batch_index, batch in enumerate(self.dataloader):
            if batch_index < self.skip_first_batches:
                yield batch
                continue
            try:
                keys = batch_sample_keys(batch)
            except (TypeError, UnicodeDecodeError, ValueError) as error:
                self.local_key_errors.append(f"batch {batch_index}: {error}")
            else:
                self.local_keys.extend(keys)
                try:
                    if not self.track_temporal_frames:
                        yield batch
                        continue
                    frame_counts = batch_temporal_frame_counts(batch, expected_samples=len(keys))
                    self.local_temporal_frame_counts.extend(zip(keys, frame_counts, strict=True))
                except (TypeError, ValueError) as error:
                    self.local_temporal_errors.append(f"batch {batch_index}: {error}")
            yield batch

    def __len__(self) -> int:
        """Delegate finite dataloader lengths when one is available."""
        return len(self.dataloader)


def gather_executed_keys(tracker: ExecutedKeyTrackingDataloader, world_size: int) -> list[str]:
    """Gather executed keys and fail collectively on any rank-local capture error."""
    return gather_sample_keys(tracker.local_keys, tracker.local_key_errors, world_size)


def batch_temporal_frame_counts(batch: Any, *, expected_samples: int) -> list[int]:
    """Return exact unpadded temporal lengths from one TokenBench batch."""
    if not isinstance(batch, Mapping):
        raise TypeError(f"Expected a mapping batch, got {type(batch).__name__}.")
    raw_video_shapes = batch.get("video_shape")
    if not isinstance(raw_video_shapes, torch.Tensor):
        raise TypeError("TokenBench coverage requires a tensor video_shape field.")
    video_shapes = raw_video_shapes  # [B,3]
    if video_shapes.ndim != 2 or video_shapes.shape[0] != expected_samples or video_shapes.shape[1] < 1:
        raise ValueError(
            "TokenBench video_shape coverage mismatch: "
            f"shape={tuple(video_shapes.shape)}, expected_samples={expected_samples}."
        )
    frame_counts_tensor = video_shapes[:, 0].detach().cpu()  # [B]
    frame_counts = [int(value) for value in frame_counts_tensor.tolist()]
    if any(value <= 0 for value in frame_counts):
        raise ValueError(f"TokenBench video_shape contains non-positive temporal lengths: {frame_counts}.")
    return frame_counts


def gather_sample_keys(local_keys: list[str], local_key_errors: list[str], world_size: int) -> list[str]:
    """Gather rank-local keys and fail collectively on capture errors."""
    local_payload = {
        "keys": list(local_keys),
        "errors": list(local_key_errors),
    }
    if world_size == 1:
        gathered_payloads: list[dict[str, list[str]] | None] = [local_payload]
    else:
        gathered_payloads = [None] * world_size
        dist.all_gather_object(gathered_payloads, local_payload)

    failures: list[str] = []
    keys: list[str] = []
    for rank, payload in enumerate(gathered_payloads):
        if payload is None:
            failures.append(f"rank {rank}: missing key-tracking payload")
            continue
        failures.extend(f"rank {rank}: {error}" for error in payload["errors"])
        keys.extend(payload["keys"])
    if failures:
        raise RuntimeError("Executed sample-key capture failed: " + "; ".join(failures))
    return keys


def gather_executed_temporal_frame_counts(
    tracker: ExecutedKeyTrackingDataloader,
    world_size: int,
) -> dict[str, int]:
    """Gather TokenBench frame counts and preserve their exact key association."""
    local_payload = {
        "frame_counts": list(tracker.local_temporal_frame_counts),
        "errors": list(tracker.local_temporal_errors),
    }
    if world_size == 1:
        gathered_payloads: list[dict[str, object] | None] = [local_payload]
    else:
        gathered_payloads = [None] * world_size
        dist.all_gather_object(gathered_payloads, local_payload)

    failures: list[str] = []
    keyed_frame_counts: list[tuple[str, int]] = []
    for rank, payload in enumerate(gathered_payloads):
        if payload is None:
            failures.append(f"rank {rank}: missing temporal-coverage payload")
            continue
        raw_errors = payload.get("errors")
        if not isinstance(raw_errors, list):
            failures.append(f"rank {rank}: invalid temporal-error payload")
            continue
        failures.extend(f"rank {rank}: {error}" for error in raw_errors)
        raw_frame_counts = payload.get("frame_counts")
        if not isinstance(raw_frame_counts, list):
            failures.append(f"rank {rank}: invalid temporal-frame payload")
            continue
        for item in raw_frame_counts:
            if (
                not isinstance(item, tuple | list)
                or len(item) != 2
                or not isinstance(item[0], str)
                or isinstance(item[1], bool)
                or not isinstance(item[1], int)
                or item[1] <= 0
            ):
                failures.append(f"rank {rank}: invalid keyed temporal-frame count {item!r}")
                continue
            keyed_frame_counts.append((item[0], item[1]))
    if failures:
        raise RuntimeError("Executed temporal-frame capture failed: " + "; ".join(failures))
    duplicate_keys = sorted(key for key, count in Counter(key for key, _ in keyed_frame_counts).items() if count > 1)
    if duplicate_keys:
        raise RuntimeError(f"Executed temporal-frame coverage contains duplicate sample keys: {duplicate_keys[:10]}.")
    if not keyed_frame_counts:
        raise RuntimeError("Executed temporal-frame coverage is empty.")
    return dict(sorted(keyed_frame_counts))


def gather_executed_temporal_frame_count(tracker: ExecutedKeyTrackingDataloader, world_size: int) -> int:
    """Gather TokenBench per-key frame counts and return their exact global sum."""
    return sum(gather_executed_temporal_frame_counts(tracker, world_size).values())


def validate_dataset_identity(identity: object, task_name: str) -> dict[str, object]:
    """Require a non-empty self-validating evaluation dataset identity."""
    if not isinstance(identity, dict):
        raise ValueError(f"Evaluation task {task_name!r} is missing its dataset content identity.")
    kind = identity.get("kind")
    identity_sha256 = identity.get("identity_sha256")
    if not isinstance(kind, str) or not kind:
        raise ValueError(f"Evaluation task {task_name!r} has an invalid dataset identity kind.")
    if (
        not isinstance(identity_sha256, str)
        or len(identity_sha256) != 64
        or any(character not in "0123456789abcdef" for character in identity_sha256)
    ):
        raise ValueError(f"Evaluation task {task_name!r} has an invalid dataset identity SHA256.")
    content_digests = {
        key: value for key, value in identity.items() if key != "identity_sha256" and key.endswith("_sha256")
    }
    if not content_digests:
        raise ValueError(f"Evaluation task {task_name!r} dataset identity has no immutable content digest.")
    invalid_content_digests = {
        key: value
        for key, value in content_digests.items()
        if not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    }
    if invalid_content_digests:
        raise ValueError(
            f"Evaluation task {task_name!r} dataset identity has invalid content digests: {invalid_content_digests}."
        )
    identity_payload = {key: value for key, value in identity.items() if key != "identity_sha256"}
    if _canonical_json_sha256(identity_payload) != identity_sha256:
        raise ValueError(f"Evaluation task {task_name!r} dataset identity SHA256 does not match its fields.")
    return identity


def build_executed_sample_manifest(
    task_name: str,
    keys: list[str],
    expected_sample_count: int | None = None,
    *,
    protocol_expected_sample_count: int | None = None,
    temporal_frame_count: int | None = None,
    temporal_frame_counts_by_key: Mapping[str, int] | None = None,
) -> dict[str, object]:
    """Validate unique coverage and return a canonical ordered-key manifest."""
    if not keys:
        raise RuntimeError(f"{task_name} executed zero samples.")
    if expected_sample_count is not None and len(keys) != expected_sample_count:
        raise RuntimeError(f"{task_name} executed {len(keys)} samples; expected exactly {expected_sample_count}.")
    duplicate_keys = sorted(key for key, count in Counter(keys).items() if count > 1)
    if duplicate_keys:
        raise RuntimeError(f"{task_name} executed duplicate sample keys: {duplicate_keys[:10]}.")

    resolved_expected_sample_count = expected_sample_count if expected_sample_count is not None else len(keys)
    resolved_protocol_sample_count = (
        protocol_expected_sample_count if protocol_expected_sample_count is not None else resolved_expected_sample_count
    )
    if resolved_protocol_sample_count <= 0:
        raise RuntimeError(
            f"{task_name} protocol expected sample count must be positive, got {resolved_protocol_sample_count}."
        )
    if temporal_frame_count is not None and temporal_frame_counts_by_key is not None:
        raise RuntimeError(
            f"{task_name} temporal coverage must be supplied as either a total or keyed counts, not both."
        )
    if temporal_frame_count is not None and temporal_frame_count <= 0:
        raise RuntimeError(f"{task_name} temporal frame count must be positive, got {temporal_frame_count}.")

    ordered_keys = sorted(keys)
    ordered_key_bytes = "\n".join(ordered_keys).encode()
    manifest: dict[str, object] = {
        "sample_count": len(ordered_keys),
        "expected_sample_count": resolved_expected_sample_count,
        "protocol_expected_sample_count": resolved_protocol_sample_count,
        "sample_key_order": "lexicographic_v1",
        "sample_keys": ordered_keys,
        "ordered_keys_sha256_newline_v1": hashlib.sha256(ordered_key_bytes).hexdigest(),
    }
    if temporal_frame_count is not None:
        manifest["temporal_frame_count"] = temporal_frame_count
    if temporal_frame_counts_by_key is not None:
        invalid_keyed_counts = {
            key: value
            for key, value in temporal_frame_counts_by_key.items()
            if not isinstance(key, str)
            or not key
            or isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        }
        if invalid_keyed_counts:
            raise RuntimeError(f"{task_name} has invalid keyed temporal frame counts: {invalid_keyed_counts}.")
        if set(temporal_frame_counts_by_key) != set(ordered_keys):
            missing = sorted(set(ordered_keys) - set(temporal_frame_counts_by_key))
            unexpected = sorted(set(temporal_frame_counts_by_key) - set(ordered_keys))
            raise RuntimeError(
                f"{task_name} keyed temporal coverage does not match its executed keys: "
                f"missing={missing[:10]}, unexpected={unexpected[:10]}."
            )
        ordered_frame_counts = [{"key": key, "frame_count": temporal_frame_counts_by_key[key]} for key in ordered_keys]
        manifest["temporal_frame_count"] = sum(temporal_frame_counts_by_key.values())
        manifest["temporal_frame_counts_by_key"] = ordered_frame_counts
        manifest["temporal_frame_counts_sha256"] = _canonical_json_sha256(ordered_frame_counts)
    return manifest


def validate_executed_sample_manifest(
    manifest: object,
    task_name: str,
    *,
    require_protocol_complete: bool,
) -> dict[str, object]:
    """Validate every sample-manifest field and optionally require full protocol coverage."""
    if not isinstance(manifest, dict):
        raise ValueError(f"Evaluation task {task_name!r} is missing its executed-sample manifest.")
    sample_count = manifest.get("sample_count")
    expected_sample_count = manifest.get("expected_sample_count")
    protocol_expected_sample_count = manifest.get("protocol_expected_sample_count")
    for field_name, value in (
        ("sample_count", sample_count),
        ("expected_sample_count", expected_sample_count),
        ("protocol_expected_sample_count", protocol_expected_sample_count),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Evaluation task {task_name!r} manifest field {field_name!r} must be a positive integer.")
    if sample_count != expected_sample_count:
        raise ValueError(
            f"Evaluation task {task_name!r} executed {sample_count} samples; expected {expected_sample_count}."
        )
    if require_protocol_complete and sample_count != protocol_expected_sample_count:
        raise ValueError(
            f"Evaluation task {task_name!r} executed {sample_count} samples; "
            f"the complete protocol requires {protocol_expected_sample_count}."
        )
    if sample_count > protocol_expected_sample_count:
        raise ValueError(
            f"Evaluation task {task_name!r} executed {sample_count} samples, exceeding its "
            f"protocol count {protocol_expected_sample_count}."
        )

    sample_keys = manifest.get("sample_keys")
    if manifest.get("sample_key_order") != "lexicographic_v1":
        raise ValueError(f"Evaluation task {task_name!r} has an unsupported sample-key ordering contract.")
    if (
        not isinstance(sample_keys, list)
        or len(sample_keys) != sample_count
        or any(not isinstance(key, str) or not key for key in sample_keys)
        or len(set(sample_keys)) != sample_count
        or sample_keys != sorted(sample_keys)
    ):
        raise ValueError(f"Evaluation task {task_name!r} has an invalid ordered sample-key list.")
    expected_hash = hashlib.sha256("\n".join(sample_keys).encode()).hexdigest()
    if manifest.get("ordered_keys_sha256_newline_v1") != expected_hash:
        raise ValueError(f"Evaluation task {task_name!r} sample-key hash does not match its keys.")
    temporal_frame_count = manifest.get("temporal_frame_count")
    if temporal_frame_count is not None and (
        isinstance(temporal_frame_count, bool) or not isinstance(temporal_frame_count, int) or temporal_frame_count <= 0
    ):
        raise ValueError(f"Evaluation task {task_name!r} has an invalid temporal frame count.")
    raw_keyed_counts = manifest.get("temporal_frame_counts_by_key")
    keyed_counts_sha256 = manifest.get("temporal_frame_counts_sha256")
    if (raw_keyed_counts is None) != (keyed_counts_sha256 is None):
        raise ValueError(f"Evaluation task {task_name!r} has an incomplete keyed temporal-coverage manifest.")
    if raw_keyed_counts is not None:
        if not isinstance(raw_keyed_counts, list) or len(raw_keyed_counts) != sample_count:
            raise ValueError(f"Evaluation task {task_name!r} has an invalid keyed temporal-frame list.")
        keyed_counts: dict[str, int] = {}
        for item in raw_keyed_counts:
            if not isinstance(item, dict) or set(item) != {"key", "frame_count"}:
                raise ValueError(f"Evaluation task {task_name!r} has a malformed keyed temporal-frame entry.")
            key = item.get("key")
            frame_count = item.get("frame_count")
            if (
                not isinstance(key, str)
                or not key
                or isinstance(frame_count, bool)
                or not isinstance(frame_count, int)
                or frame_count <= 0
                or key in keyed_counts
            ):
                raise ValueError(f"Evaluation task {task_name!r} has an invalid keyed temporal-frame entry.")
            keyed_counts[key] = frame_count
        if list(keyed_counts) != sample_keys:
            raise ValueError(
                f"Evaluation task {task_name!r} keyed temporal coverage does not match its ordered sample keys."
            )
        if temporal_frame_count != sum(keyed_counts.values()):
            raise ValueError(f"Evaluation task {task_name!r} temporal-frame total does not match its keyed counts.")
        if keyed_counts_sha256 != _canonical_json_sha256(raw_keyed_counts):
            raise ValueError(f"Evaluation task {task_name!r} keyed temporal-frame hash does not match its entries.")
    return manifest


__all__ = [
    "ExecutedKeyTrackingDataloader",
    "batch_sample_keys",
    "batch_temporal_frame_counts",
    "build_dataset_identity",
    "build_executed_sample_manifest",
    "gather_executed_keys",
    "gather_executed_temporal_frame_count",
    "gather_executed_temporal_frame_counts",
    "gather_sample_keys",
    "validate_dataset_identity",
    "validate_executed_sample_manifest",
]

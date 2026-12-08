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

"""Callbacks for tokenizer dataloader checkpoint state."""

from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from types import FrameType
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.data.tokenizer.visual.collate import (
    PACKED_TEXT_SEGMENT_LENGTHS_KEY,
    PACKED_TEXT_WORK_COUNTS_KEY,
)
from cosmos_framework.data.tokenizer.visual.object_identity import (
    OBJECT_IDENTITY_MANIFEST_ID_ENV,
    OBJECT_IDENTITY_MANIFEST_ROOT_ENV,
    OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT_ENV,
    OBJECT_IDENTITY_SNAPSHOT_SHA256_ENV,
    ObjectIdentitySnapshot,
    PinnedObjectIdentityManifest,
)
from cosmos_framework.data.tokenizer.visual.resume_state import (
    require_nonempty_string,
    require_nonnegative_int,
    require_topology_fingerprint,
)
from cosmos_framework.data.tokenizer.visual.task_types import TaskFamily, task_type_is
from cosmos_framework.runtime.logging import log

if TYPE_CHECKING:
    from cosmos_framework.trainer.pipelines.base import PipelineBase

_NO_REPLACE_DATALOADER_STATE_FORMAT = "no_replace_stream_rank_worker_v3"
_NO_REPLACE_STREAM_RANK_WORKER_V2_FORMAT = "no_replace_stream_rank_worker_v2"
_NO_REPLACE_STREAM_RANK_WORKER_V1_FORMAT = "no_replace_stream_rank_worker_v1"
_NO_REPLACE_LEGACY_RANK_WORKER_FORMAT = "no_replace_rank_worker_v1"
NO_REPLACE_STATE_ENV = "NSL_STATE_JSON"
NO_REPLACE_DEFAULT_STREAM = "default"
TOKENIZER_SOURCE_GIT_COMMIT_ENV = "TOKENIZER_SOURCE_GIT_COMMIT"
TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_GIT_COMMIT_ENV = "TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_GIT_COMMIT"
TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_TREE_SHA256_ENV = "TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_TREE_SHA256"
TOKENIZER_SOURCE_TREE_SHA256_ENV = "TOKENIZER_SOURCE_TREE_SHA256"
TOKENIZER_CONFIG_SHA256_ENV = "TOKENIZER_CONFIG_SHA256"
SAMPLE_KEY_TRACE_LOG_PREFIX = "TOKENIZER_SAMPLE_KEY_TRACE"
SAMPLE_KEY_TRACE_BATCH_START_LOG_PREFIX = "TOKENIZER_SAMPLE_KEY_TRACE_BATCH_START"
EXECUTION_RECEIPT_LOG_PREFIX = "TOKENIZER_LANCE_EXECUTION"
CHECKPOINT_LOAD_RECEIPT_LOG_PREFIX = "TOKENIZER_DATALOADER_CHECKPOINT_LOAD"
CHECKPOINT_SAVE_RECEIPT_LOG_PREFIX = "TOKENIZER_DATALOADER_CHECKPOINT_SAVE"
_EXECUTION_RECEIPT_SCHEMA_VERSION = 1
_CHECKPOINT_RECEIPT_SCHEMA_VERSION = 1
POST_COLLATE_CONTENT_SHA256_KEY = "post_collate_content_sha256"
POST_COLLATE_PRESENT_KEYS_KEY = "post_collate_present_keys"
POST_COLLATE_WORK_KEY = "post_collate_work"
_POST_COLLATE_COPY_CHUNK_BYTES = 8 * 1024 * 1024
_POST_COLLATE_METADATA_MAX_BYTES = 64 * 1024
_POST_COLLATE_METADATA_MAX_DEPTH = 8
_PACKED_DATASET_NAMES_MAX_DEPTH = 8
_POST_COLLATE_CONTENT_KEYS = (
    "coords",
    "feats",
    "image_patch_indices",
    "position_ids",
    "resolved_task_type",
    "segment_ids",
    "task_type",
    "text_inputs",
    "text_targets",
    PACKED_TEXT_SEGMENT_LENGTHS_KEY,
    PACKED_TEXT_WORK_COUNTS_KEY,
)
_POST_COLLATE_REQUIRED_KEYS = {"coords", "feats"}
_POST_COLLATE_REQUIRED_VQA_KEYS = {
    "image_patch_indices",
    "segment_ids",
    "text_inputs",
    "text_targets",
    PACKED_TEXT_SEGMENT_LENGTHS_KEY,
    PACKED_TEXT_WORK_COUNTS_KEY,
}
_PACKED_TEXT_WORK_COUNT_KEYS = (
    "natten_attention_pairs",
    "natten_compute_tokens",
    "sdpa_attention_pairs",
    "sdpa_compute_tokens",
)


@contextmanager
def _object_identity_snapshot_deadline(
    timeout_seconds: int,
    *,
    operation: str,
) -> Iterator[None]:
    """Bound rank-zero manifest filesystem work without extending an earlier alarm."""
    if not hasattr(signal, "SIGALRM"):
        log.warning(
            f"Tokenizer object identity {operation} is proceeding without its configured "
            f"{timeout_seconds}-second filesystem deadline because SIGALRM is unavailable."
        )
        yield
        return
    if threading.current_thread() is not threading.main_thread():
        log.warning(
            f"Tokenizer object identity {operation} is proceeding without its configured "
            f"{timeout_seconds}-second filesystem deadline because the callback is not running on the main thread."
        )
        yield
        return

    previous_delay, previous_interval = signal.getitimer(signal.ITIMER_REAL)
    if 0 < previous_delay <= timeout_seconds:
        yield
        return
    previous_handler = signal.getsignal(signal.SIGALRM)
    started_at = time.monotonic()

    def raise_snapshot_timeout(signum: int, frame: FrameType | None) -> None:
        del signum, frame
        raise TimeoutError(
            f"Tokenizer object identity {operation} exceeded its {timeout_seconds}-second filesystem deadline."
        )

    signal.signal(signal.SIGALRM, raise_snapshot_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_delay > 0:
            elapsed = time.monotonic() - started_at
            remaining_delay = max(previous_delay - elapsed, 1e-6)
            signal.setitimer(signal.ITIMER_REAL, remaining_delay, previous_interval)


def _update_framed_bytes(digest: Any, payload: bytes) -> None:
    """Add one unambiguous byte field to a post-collate digest."""
    digest.update(len(payload).to_bytes(8, byteorder="big", signed=False))
    digest.update(payload)


def _canonical_json_bytes(value: Any) -> bytes:
    """Serialize validated fingerprint metadata deterministically."""
    return json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _normalize_fingerprint_metadata(value: Any, *, depth: int = 0) -> Any:
    """Return a bounded JSON value without lossy scalar conversions."""
    if depth > _POST_COLLATE_METADATA_MAX_DEPTH:
        raise ValueError("Post-collate fingerprint metadata is nested too deeply.")
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Post-collate fingerprint metadata must contain only finite floats.")
        return {"float_hex": value.hex()}
    if isinstance(value, list | tuple):
        return [_normalize_fingerprint_metadata(item, depth=depth + 1) for item in value]
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Post-collate fingerprint metadata dictionaries require string keys.")
        return {key: _normalize_fingerprint_metadata(value[key], depth=depth + 1) for key in sorted(value)}
    raise TypeError(f"Unsupported post-collate fingerprint metadata type: {type(value).__name__}.")


def _update_dense_tensor_bytes(digest: Any, tensor: torch.Tensor) -> None:  # tensor: [*shape]
    """Hash exact logical row-major tensor bytes through bounded host copies."""
    if tensor.layout != torch.strided:
        raise TypeError(f"Post-collate tracing requires strided tensors, got {tensor.layout}.")
    detached = tensor.detach()  # [*shape]
    flattened = detached.reshape(-1) if detached.is_contiguous() else None  # [N] or None
    element_size = detached.element_size()
    total_elements = detached.numel()
    total_bytes = total_elements * element_size
    digest.update(total_bytes.to_bytes(8, byteorder="big", signed=False))
    if total_bytes == 0:
        return

    elements_per_chunk = max(1, _POST_COLLATE_COPY_CHUNK_BYTES // element_size)
    for start in range(0, total_elements, elements_per_chunk):
        end = min(total_elements, start + elements_per_chunk)
        if flattened is None:
            linear_indices = torch.arange(start, end, device=detached.device, dtype=torch.int64)  # [K]
            device_chunk = torch.take(detached, linear_indices)  # [K]
        else:
            device_chunk = flattened[start:end]  # [K]
        host_chunk = device_chunk.to(device="cpu", copy=True)  # [K]
        byte_chunk = host_chunk.contiguous().view(torch.uint8)  # [K_bytes]
        digest.update(byte_chunk.numpy().tobytes())


def _update_tensor_fingerprint(digest: Any, tensor: torch.Tensor) -> None:  # tensor: [*shape]
    """Hash one strided tensor's logical values, including its type and shape."""
    metadata = {
        "dtype": str(tensor.dtype),
        "kind": "tensor",
        "layout": "strided",
        "shape": [int(dimension) for dimension in tensor.shape],
    }
    _update_framed_bytes(digest, _canonical_json_bytes(metadata))
    _update_dense_tensor_bytes(digest, tensor)


def _post_collate_work_summary(data_batch: dict[str, Any]) -> dict[str, Any]:
    """Return privacy-safe structural work counts for one collated batch."""
    feats = data_batch["feats"]
    coords = data_batch["coords"]
    if not isinstance(feats, torch.Tensor) or not isinstance(coords, torch.Tensor):
        raise TypeError("Post-collate tracing requires tensor feats and coords.")
    work: dict[str, Any] = {
        "coord_rows": int(coords.shape[0]),
        "coords_shape": [int(dimension) for dimension in coords.shape],
        "feats_shape": [int(dimension) for dimension in feats.shape],
        "vision_patch_rows": int(feats.shape[0]),
    }

    for key in ("image_patch_indices", "position_ids", "segment_ids", "text_inputs", "text_targets"):
        value = data_batch.get(key)
        if value is None:
            continue
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Post-collate field {key!r} must be a tensor.")
        work[f"{key}_shape"] = [int(dimension) for dimension in value.shape]

    image_patch_indices = data_batch.get("image_patch_indices")
    if isinstance(image_patch_indices, torch.Tensor):
        work["image_patch_index_count"] = int(image_patch_indices.numel())
    text_targets = data_batch.get("text_targets")
    if isinstance(text_targets, torch.Tensor):
        work["supervised_target_tokens"] = int((text_targets != -100).count_nonzero().item())

    packed_segment_lengths = data_batch.get(PACKED_TEXT_SEGMENT_LENGTHS_KEY)
    if packed_segment_lengths is not None:
        normalized_segment_lengths = _normalize_fingerprint_metadata(packed_segment_lengths)
        if not isinstance(normalized_segment_lengths, list):
            raise TypeError(f"{PACKED_TEXT_SEGMENT_LENGTHS_KEY} must be a nested list of integers.")
        if any(not isinstance(row, list) for row in normalized_segment_lengths):
            raise TypeError(f"{PACKED_TEXT_SEGMENT_LENGTHS_KEY} must be a nested list of integers.")
        segment_lengths = [length for row in normalized_segment_lengths for length in row]
        if any(not isinstance(length, int) or isinstance(length, bool) or length < 0 for length in segment_lengths):
            raise TypeError(f"{PACKED_TEXT_SEGMENT_LENGTHS_KEY} must contain non-negative integers.")
        work["packed_segment_count"] = len(segment_lengths)
        work["packed_valid_tokens"] = sum(segment_lengths)

    packed_work_counts = data_batch.get(PACKED_TEXT_WORK_COUNTS_KEY)
    if packed_work_counts is not None:
        if not isinstance(packed_work_counts, dict) or set(packed_work_counts) != set(_PACKED_TEXT_WORK_COUNT_KEYS):
            raise TypeError(f"{PACKED_TEXT_WORK_COUNTS_KEY} must contain the exact packed work counters.")
        normalized_work_counts: dict[str, int] = {}
        for key in _PACKED_TEXT_WORK_COUNT_KEYS:
            value = packed_work_counts[key]
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise TypeError(f"Packed text work counter {key!r} must be a non-negative integer.")
            normalized_work_counts[key] = value
        work["packed_text_work_counts"] = normalized_work_counts
    return work


def _post_collate_fingerprint(
    data_batch: dict[str, Any],
    *,
    task_type: str,
) -> tuple[str, list[str], dict[str, Any]]:
    """Return an exact content digest and bounded work summary for one batch."""
    present_keys = sorted(key for key in _POST_COLLATE_CONTENT_KEYS if key in data_batch)
    missing_keys = _POST_COLLATE_REQUIRED_KEYS - set(present_keys)
    if task_type_is(task_type, TaskFamily.IMAGE_VQA, TaskFamily.IMAGE_CAPTION):
        missing_keys |= _POST_COLLATE_REQUIRED_VQA_KEYS - set(present_keys)
    if missing_keys:
        raise KeyError(f"Post-collate trace is missing required fields: {sorted(missing_keys)}.")

    digest = hashlib.sha256()
    for key in present_keys:
        _update_framed_bytes(digest, key.encode("utf-8"))
        value = data_batch[key]
        if isinstance(value, torch.Tensor):
            _update_tensor_fingerprint(digest, value)
            continue
        normalized = _normalize_fingerprint_metadata(value)
        encoded = _canonical_json_bytes({"kind": "metadata", "value": normalized})
        if len(encoded) > _POST_COLLATE_METADATA_MAX_BYTES:
            raise ValueError(f"Post-collate metadata for {key!r} exceeds the trace size bound.")
        _update_framed_bytes(digest, encoded)

    work = _post_collate_work_summary(data_batch)
    return digest.hexdigest(), present_keys, work


@dataclass
class NoReplaceShardlistState:
    """Resume position for one no-replace dataloader worker."""

    stream_name: str = NO_REPLACE_DEFAULT_STREAM
    rank: int = 0
    worker_id: int = 0
    epoch: int = 0
    index: int = 0
    anchor_index: int = 0
    anchor_sample_offset: int = 0
    topology_fingerprint: str = ""


class DataLoaderStateCallback(Callback):
    """Save and restore no-replace dataloader worker positions."""

    checkpoint_component: str = "dataloader"
    config: Any

    def __init__(
        self,
        distributor_type: str | None = None,
        expected_stream_workers: Mapping[str, int] | None = None,
        sample_trace_start_iteration: int | None = None,
        sample_trace_end_iteration: int | None = None,
        sample_trace_post_collate_content: bool = False,
        require_object_identity_manifest: bool = False,
        require_finalized_object_identity_manifest: bool = False,
        require_source_git_commit: bool = False,
        require_source_tree_sha256: bool = False,
        require_config_sha256: bool = False,
        object_identity_snapshot_timeout_seconds: int = 300,
        source_coverage_stream_name: str | None = None,
        source_coverage_expected_sources: tuple[str, ...] = (),
        source_coverage_ignored_sources: tuple[str, ...] = (),
        source_coverage_deadline_iteration: int | None = None,
    ) -> None:
        super().__init__()
        if (sample_trace_start_iteration is None) != (sample_trace_end_iteration is None):
            raise ValueError("Sample-key tracing requires both start and end iterations.")
        if (
            sample_trace_start_iteration is not None
            and sample_trace_end_iteration is not None
            and sample_trace_end_iteration <= sample_trace_start_iteration
        ):
            raise ValueError("Sample-key trace end iteration must be greater than its start iteration.")
        if not isinstance(require_object_identity_manifest, bool):
            raise ValueError("require_object_identity_manifest must be a boolean.")
        if not isinstance(require_finalized_object_identity_manifest, bool):
            raise ValueError("require_finalized_object_identity_manifest must be a boolean.")
        if require_finalized_object_identity_manifest and not require_object_identity_manifest:
            raise ValueError("A finalized object identity manifest requires object identity manifest support.")
        if not isinstance(require_source_git_commit, bool):
            raise ValueError("require_source_git_commit must be a boolean.")
        if not isinstance(require_source_tree_sha256, bool):
            raise ValueError("require_source_tree_sha256 must be a boolean.")
        if not isinstance(require_config_sha256, bool):
            raise ValueError("require_config_sha256 must be a boolean.")
        if (
            isinstance(object_identity_snapshot_timeout_seconds, bool)
            or not isinstance(object_identity_snapshot_timeout_seconds, int)
            or object_identity_snapshot_timeout_seconds <= 0
        ):
            raise ValueError("object_identity_snapshot_timeout_seconds must be a positive integer.")
        source_coverage_enabled = source_coverage_stream_name is not None
        if source_coverage_enabled != bool(source_coverage_expected_sources) or source_coverage_enabled != (
            source_coverage_deadline_iteration is not None
        ):
            raise ValueError(
                "Accepted-sample source coverage requires a stream name, expected source manifest, "
                "and deadline iteration together."
            )
        if source_coverage_enabled:
            if distributor_type not in {"no_replace", "stream_scoped"}:
                raise ValueError("Accepted-sample source coverage requires a resumable no-replace distributor.")
            if not isinstance(source_coverage_stream_name, str) or not source_coverage_stream_name:
                raise ValueError("source_coverage_stream_name must be a non-empty string.")
            if (
                isinstance(source_coverage_deadline_iteration, bool)
                or not isinstance(source_coverage_deadline_iteration, int)
                or source_coverage_deadline_iteration < 0
            ):
                raise ValueError("source_coverage_deadline_iteration must be a non-negative integer.")
            if any(not isinstance(source, str) or not source for source in source_coverage_expected_sources):
                raise ValueError("source_coverage_expected_sources must contain only non-empty strings.")
            if len(set(source_coverage_expected_sources)) != len(source_coverage_expected_sources):
                raise ValueError("source_coverage_expected_sources must not contain duplicates.")
            if any(not isinstance(source, str) or not source for source in source_coverage_ignored_sources):
                raise ValueError("source_coverage_ignored_sources must contain only non-empty strings.")
            if len(set(source_coverage_ignored_sources)) != len(source_coverage_ignored_sources):
                raise ValueError("source_coverage_ignored_sources must not contain duplicates.")
            unexpected_ignored_sources = sorted(
                set(source_coverage_ignored_sources) - set(source_coverage_expected_sources)
            )
            if unexpected_ignored_sources:
                raise ValueError(
                    "source_coverage_ignored_sources must be a subset of source_coverage_expected_sources: "
                    f"unexpected={unexpected_ignored_sources}."
                )
        elif source_coverage_ignored_sources:
            raise ValueError("source_coverage_ignored_sources requires accepted-sample source coverage.")
        try:
            validated_stream_workers = self._validate_stream_worker_manifest(
                {} if expected_stream_workers is None else expected_stream_workers,
                context="configured expected stream/worker manifest",
            )
        except RuntimeError as error:
            raise ValueError(str(error)) from error
        self.distributor_type = distributor_type
        self.expected_stream_workers = validated_stream_workers
        self.sample_trace_start_iteration = sample_trace_start_iteration
        self.sample_trace_end_iteration = sample_trace_end_iteration
        self.sample_trace_post_collate_content: bool = sample_trace_post_collate_content
        self.require_object_identity_manifest = require_object_identity_manifest
        self.require_finalized_object_identity_manifest = require_finalized_object_identity_manifest
        self.require_source_git_commit = require_source_git_commit
        self.require_source_tree_sha256 = require_source_tree_sha256
        self.require_config_sha256 = require_config_sha256
        self.object_identity_snapshot_timeout_seconds = object_identity_snapshot_timeout_seconds
        self.source_coverage_stream_name: str | None = source_coverage_stream_name
        self.source_coverage_expected_sources: tuple[str, ...] = tuple(source_coverage_expected_sources)
        self._source_coverage_expected_source_set: frozenset[str] = frozenset(source_coverage_expected_sources)
        self.source_coverage_ignored_sources: tuple[str, ...] = tuple(source_coverage_ignored_sources)
        self._source_coverage_ignored_source_set: frozenset[str] = frozenset(source_coverage_ignored_sources)
        self.source_coverage_deadline_iteration: int | None = source_coverage_deadline_iteration
        self._object_identity_manifest_root: str | None = None
        self._object_identity_manifest_id: str | None = None
        self._object_identity_snapshot: ObjectIdentitySnapshot | None = None
        self._object_identity_finalized_snapshot: ObjectIdentitySnapshot | None = None
        self._checkpoint_state_restored = False
        self._loaded_checkpoint_state_sha256: str | None = None
        self._checkpoint_save_iteration: int | None = None
        self._pending_checkpoint_state_sha256: dict[int, str] = {}
        self._checkpoint_receipt_lock = threading.Lock()
        self.state: dict[tuple[str, int, int], NoReplaceShardlistState] = {}
        self._gathered_state: dict[str, dict[str, Any]] | None = None
        self._sample_trace_iteration: int | None = None
        self._sample_trace_microbatch_index = 0
        self._pending_post_collate_trace: tuple[int, str, str, list[str], dict[str, Any]] | None = None
        self._source_coverage_observed_sources: set[str] = set()
        self._source_coverage_verified: bool = False
        self.verbose = True

    @property
    def _source_coverage_enabled(self) -> bool:
        """Return whether accepted packed-source coverage is configured."""
        return self.source_coverage_stream_name is not None

    def _source_coverage_state_dict(self) -> dict[str, Any]:
        """Return the exact-resume state for accepted packed-source coverage."""
        assert self.source_coverage_stream_name is not None
        assert self.source_coverage_deadline_iteration is not None
        return {
            "stream_name": self.source_coverage_stream_name,
            "expected_sources": self.source_coverage_expected_sources,
            "ignored_sources": self.source_coverage_ignored_sources,
            "deadline_iteration": self.source_coverage_deadline_iteration,
            "observed_sources": tuple(sorted(self._source_coverage_observed_sources)),
            "verified": self._source_coverage_verified,
        }

    def _load_source_coverage_state(self, payload: Any) -> None:
        """Restore and validate accepted packed-source coverage state."""
        if not isinstance(payload, Mapping):
            raise RuntimeError("Tokenizer dataloader checkpoint is missing accepted-sample source coverage state.")
        saved_stream_name = payload.get("stream_name")
        saved_expected_sources = payload.get("expected_sources")
        saved_ignored_sources = payload.get("ignored_sources", ())
        saved_deadline_iteration = payload.get("deadline_iteration")
        saved_observed_sources = payload.get("observed_sources")
        saved_verified = payload.get("verified")
        normalized_saved_expected_sources = (
            tuple(saved_expected_sources) if isinstance(saved_expected_sources, (list, tuple)) else None
        )
        normalized_saved_ignored_sources = (
            tuple(saved_ignored_sources) if isinstance(saved_ignored_sources, (list, tuple)) else None
        )
        if (
            saved_stream_name != self.source_coverage_stream_name
            or normalized_saved_expected_sources != self.source_coverage_expected_sources
            or normalized_saved_ignored_sources not in {(), self.source_coverage_ignored_sources}
            or saved_deadline_iteration != self.source_coverage_deadline_iteration
        ):
            raise RuntimeError("Tokenizer checkpoint accepted-sample source coverage configuration changed.")
        if not isinstance(saved_observed_sources, (list, tuple)) or any(
            not isinstance(source, str) or not source for source in saved_observed_sources
        ):
            raise RuntimeError("Tokenizer checkpoint contains invalid observed source coverage state.")
        observed_sources = set(saved_observed_sources)
        expected_sources = self._source_coverage_expected_source_set
        saved_ignored_source_set = frozenset(normalized_saved_ignored_sources or ())
        unexpected_sources = sorted(observed_sources - expected_sources)
        if unexpected_sources:
            raise RuntimeError(
                f"Tokenizer checkpoint source coverage contains unexpected sources: {unexpected_sources}."
            )
        saved_required_sources = expected_sources - saved_ignored_source_set
        if not isinstance(saved_verified, bool) or (saved_verified and not saved_required_sources <= observed_sources):
            raise RuntimeError("Tokenizer checkpoint contains inconsistent source coverage verification state.")
        self._source_coverage_observed_sources = observed_sources
        required_sources = expected_sources - self._source_coverage_ignored_source_set
        self._source_coverage_verified = saved_verified or required_sources <= observed_sources

    @staticmethod
    def _iter_packed_dataset_names(value: Any) -> Iterator[str]:
        """Yield source names from bounded nested packed-collate metadata."""
        pending: list[tuple[Any, int]] = [(value, 0)]
        while pending:
            current, depth = pending.pop()
            if current is None:
                continue
            if isinstance(current, str):
                if not current:
                    raise RuntimeError("Packed VQA source metadata contains an empty source name.")
                yield current
                continue
            if not isinstance(current, (list, tuple)):
                raise RuntimeError("Packed VQA source metadata must contain only nested lists, strings, or nulls.")
            if depth >= _PACKED_DATASET_NAMES_MAX_DEPTH:
                raise RuntimeError(
                    f"Packed VQA source metadata nesting exceeds {_PACKED_DATASET_NAMES_MAX_DEPTH} container levels."
                )
            pending.extend((item, depth + 1) for item in reversed(current))

    def _gather_source_coverage(self) -> set[str]:
        """Return the union of accepted sources observed by all ranks."""
        if not self._distributed_available():
            return set(self._source_coverage_observed_sources)
        gathered_sources: list[set[str] | None] = [None for _ in range(self._world_size())]
        dist.all_gather_object(gathered_sources, self._source_coverage_observed_sources)
        return {source for rank_sources in gathered_sources if rank_sources for source in rank_sources}

    def _validate_gathered_source_coverage(self, *, iteration: int) -> None:
        """Validate globally gathered accepted-source coverage at one synchronized boundary."""
        expected_sources = self._source_coverage_expected_source_set
        required_sources = expected_sources - self._source_coverage_ignored_source_set
        missing_sources = sorted(required_sources - self._source_coverage_observed_sources)
        unexpected_sources = sorted(self._source_coverage_observed_sources - expected_sources)
        if unexpected_sources:
            raise RuntimeError(f"Accepted VQA sample coverage contains unexpected sources: {unexpected_sources}.")
        assert self.source_coverage_deadline_iteration is not None
        if missing_sources and iteration >= self.source_coverage_deadline_iteration:
            raise RuntimeError(
                "Accepted VQA sample coverage is incomplete at or after iteration "
                f"{self.source_coverage_deadline_iteration}: iteration={iteration}, "
                f"missing={missing_sources}, unexpected={unexpected_sources}."
            )
        if missing_sources:
            return
        if not self._source_coverage_verified:
            log.info(
                f"Verified accepted VQA sample coverage for all {len(required_sources)} required sources "
                f"({len(expected_sources)} frozen, {len(self._source_coverage_ignored_source_set)} ignored) "
                f"at iteration {iteration}."
            )
        self._source_coverage_verified = True

    def _track_source_coverage(self, data_batch: dict[str, Any], iteration: int) -> None:
        """Track packed VQA sources and enforce complete global coverage at the deadline."""
        if not self._source_coverage_enabled or self._source_coverage_verified:
            return
        stream_names_raw = data_batch.get("sample_stream_name")
        if not isinstance(stream_names_raw, (list, tuple)):
            return
        stream_names = {str(stream_name) for stream_name in stream_names_raw}
        assert self.source_coverage_stream_name is not None
        if self.source_coverage_stream_name not in stream_names:
            return
        if stream_names != {self.source_coverage_stream_name}:
            raise RuntimeError(f"Accepted-sample source coverage batch mixes streams: {sorted(stream_names)}.")
        if "packed_dataset_names" not in data_batch:
            raise RuntimeError("Accepted-sample source coverage requires packed_dataset_names collate metadata.")
        self._source_coverage_observed_sources.update(
            self._iter_packed_dataset_names(data_batch["packed_dataset_names"])
        )
        expected_sources = self._source_coverage_expected_source_set
        unexpected_sources = sorted(self._source_coverage_observed_sources - expected_sources)
        if unexpected_sources:
            raise RuntimeError(f"Accepted VQA sample coverage contains unexpected sources: {unexpected_sources}.")
        assert self.source_coverage_deadline_iteration is not None
        if iteration < self.source_coverage_deadline_iteration:
            return
        self._source_coverage_observed_sources = self._gather_source_coverage()
        self._validate_gathered_source_coverage(iteration=iteration)

    @staticmethod
    def _validate_stream_worker_manifest(manifest: Any, *, context: str) -> dict[str, int]:
        """Return one canonical positive stream/worker manifest."""
        if not isinstance(manifest, Mapping):
            raise RuntimeError(f"Invalid {context}: expected a mapping.")
        normalized: dict[str, int] = {}
        for stream_name_raw, worker_count_raw in manifest.items():
            stream_name = require_nonempty_string(
                stream_name_raw,
                field_name="stream_name",
                context=context,
            )
            worker_count = require_nonnegative_int(
                worker_count_raw,
                field_name="worker_count",
                context=f"{context} stream {stream_name!r}",
            )
            if worker_count < 1:
                raise RuntimeError(
                    f"Invalid positive worker_count for {context} stream {stream_name!r}: {worker_count!r}."
                )
            normalized[stream_name] = worker_count
        return dict(sorted(normalized.items()))

    @staticmethod
    def _distributed_available() -> bool:
        """Return whether torch.distributed is usable for collectives."""
        return dist.is_available() and dist.is_initialized()

    @classmethod
    def _current_rank(cls) -> int:
        """Return the current distributed rank, or zero outside distributed training."""
        if cls._distributed_available():
            return int(dist.get_rank())
        return 0

    @classmethod
    def _world_size(cls) -> int:
        """Return the current distributed world size, or one outside distributed training."""
        if cls._distributed_available():
            return int(dist.get_world_size())
        return 1

    @staticmethod
    def _state_key(stream_name: str, rank: int, worker_id: int) -> tuple[str, int, int]:
        """Return the in-memory state key for one stream/rank-local worker."""
        return (stream_name, rank, worker_id)

    @staticmethod
    def _payload_key(stream_name: str, rank: int, worker_id: int) -> str:
        """Return the checkpoint payload key for one stream/rank-local worker."""
        return f"{stream_name}:{rank}:{worker_id}"

    def _source_git_commit(self) -> str:
        """Return strict source provenance when configured for production resume."""
        source_commit = os.environ.get(TOKENIZER_SOURCE_GIT_COMMIT_ENV, "")
        if self.require_source_git_commit and not source_commit:
            raise RuntimeError(f"Tokenizer exact resume requires non-empty {TOKENIZER_SOURCE_GIT_COMMIT_ENV}.")
        return source_commit

    def _source_tree_sha256(self) -> str:
        """Return the exact staged source-tree identity when configured for diagnostic resume."""
        source_tree_sha256 = os.environ.get(TOKENIZER_SOURCE_TREE_SHA256_ENV, "")
        if source_tree_sha256 and (
            len(source_tree_sha256) != 64
            or any(character not in "0123456789abcdef" for character in source_tree_sha256)
        ):
            raise RuntimeError(f"{TOKENIZER_SOURCE_TREE_SHA256_ENV} must be a lowercase SHA256 digest.")
        if self.require_source_tree_sha256 and not source_tree_sha256:
            raise RuntimeError(f"Tokenizer exact resume requires non-empty {TOKENIZER_SOURCE_TREE_SHA256_ENV}.")
        return source_tree_sha256

    def _config_sha256(self) -> str:
        """Return the launch configuration identity when required for replay evidence."""
        config_sha256 = os.environ.get(TOKENIZER_CONFIG_SHA256_ENV, "")
        if config_sha256 and (
            len(config_sha256) != 64 or any(character not in "0123456789abcdef" for character in config_sha256)
        ):
            raise RuntimeError(f"{TOKENIZER_CONFIG_SHA256_ENV} must be a lowercase SHA256 digest.")
        if self.require_config_sha256 and not config_sha256:
            raise RuntimeError(f"Tokenizer replay evidence requires non-empty {TOKENIZER_CONFIG_SHA256_ENV}.")
        return config_sha256

    def _execution_receipt_payload(self, *, source_tree_sha256: str, config_sha256: str) -> dict[str, Any]:
        """Bind one rank's runtime evidence to its Slurm job, source, and launch config."""
        slurm_job_id_raw = os.environ.get("SLURM_JOB_ID", "")
        if not slurm_job_id_raw.isdigit() or int(slurm_job_id_raw) < 1:
            raise RuntimeError("Tokenizer replay evidence requires a positive integer SLURM_JOB_ID.")
        return {
            "config_sha256": config_sha256,
            "rank": self._current_rank(),
            "schema_version": _EXECUTION_RECEIPT_SCHEMA_VERSION,
            "slurm_job_id": int(slurm_job_id_raw),
            "source_tree_sha256": source_tree_sha256,
            "world_size": self._world_size(),
        }

    def _ensure_object_identity_manifest(self) -> None:
        """Load the configured shared object-version manifest and export it to workers."""
        if not self.require_object_identity_manifest:
            return
        root = self._object_identity_manifest_root or os.environ.get(OBJECT_IDENTITY_MANIFEST_ROOT_ENV, "")
        if not root:
            raise RuntimeError(f"Tokenizer exact resume requires non-empty {OBJECT_IDENTITY_MANIFEST_ROOT_ENV}.")
        manifest = PinnedObjectIdentityManifest(root)
        if self._object_identity_manifest_id is not None and manifest.manifest_id != self._object_identity_manifest_id:
            raise RuntimeError(
                "Tokenizer checkpoint object identity manifest does not match its persisted directory: "
                f"checkpoint={self._object_identity_manifest_id}, current={manifest.manifest_id}."
            )
        self._object_identity_manifest_root = str(manifest.root)
        self._object_identity_manifest_id = manifest.manifest_id
        if self.require_finalized_object_identity_manifest:
            finalized_snapshot = manifest.validate_finalized()
            if (
                self._object_identity_finalized_snapshot is not None
                and finalized_snapshot != self._object_identity_finalized_snapshot
            ):
                raise RuntimeError(
                    "Tokenizer checkpoint finalized object identity snapshot does not match its persisted manifest."
                )
            self._object_identity_finalized_snapshot = finalized_snapshot
        os.environ[OBJECT_IDENTITY_MANIFEST_ROOT_ENV] = self._object_identity_manifest_root
        os.environ[OBJECT_IDENTITY_MANIFEST_ID_ENV] = self._object_identity_manifest_id

    def _capture_object_identity_snapshot(self) -> None:
        """Create one rank-zero checkpoint snapshot and distribute its digest metadata."""
        if not self.require_object_identity_manifest:
            return
        self._ensure_object_identity_manifest()
        assert self._object_identity_manifest_root is not None
        result: dict[str, Any] | None = None
        if not self._distributed_available() or self._current_rank() == 0:
            try:
                manifest = PinnedObjectIdentityManifest(self._object_identity_manifest_root)
                with _object_identity_snapshot_deadline(
                    self.object_identity_snapshot_timeout_seconds,
                    operation="checkpoint snapshot creation",
                ):
                    if self._object_identity_snapshot is not None:
                        snapshot = manifest.create_successor_snapshot(self._object_identity_snapshot)
                    else:
                        snapshot = manifest.create_snapshot()
                result = {"snapshot": snapshot.to_dict()}
            except Exception as error:
                result = {"error": f"{type(error).__name__}: {error}"}
        if self._distributed_available():
            broadcast_payload = [result]
            dist.broadcast_object_list(broadcast_payload, src=0)
            result = broadcast_payload[0]
        if not isinstance(result, dict):
            raise RuntimeError("Tokenizer object identity snapshot broadcast returned an invalid payload.")
        snapshot_error = result.get("error")
        if snapshot_error is not None:
            raise RuntimeError(f"Could not create tokenizer object identity checkpoint snapshot: {snapshot_error}")
        self._object_identity_snapshot = ObjectIdentitySnapshot.from_dict(result.get("snapshot"))
        self._export_object_identity_snapshot()

    def _export_object_identity_snapshot(self) -> None:
        """Export checkpoint snapshot metadata inherited by subsequently created workers."""
        if self._object_identity_snapshot is None:
            os.environ.pop(OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT_ENV, None)
            os.environ.pop(OBJECT_IDENTITY_SNAPSHOT_SHA256_ENV, None)
            return
        os.environ[OBJECT_IDENTITY_SNAPSHOT_ENTRY_COUNT_ENV] = str(self._object_identity_snapshot.entry_count)
        os.environ[OBJECT_IDENTITY_SNAPSHOT_SHA256_ENV] = self._object_identity_snapshot.content_sha256

    def _validate_object_identity_snapshot(self) -> None:
        """Validate the compact checkpoint index on rank zero before workers start."""
        if self._object_identity_snapshot is None:
            raise RuntimeError("Tokenizer exact resume checkpoint is missing its object identity entry snapshot.")
        assert self._object_identity_manifest_root is not None
        result: dict[str, str] | None = None
        if not self._distributed_available() or self._current_rank() == 0:
            try:
                manifest = PinnedObjectIdentityManifest(self._object_identity_manifest_root)
                with _object_identity_snapshot_deadline(
                    self.object_identity_snapshot_timeout_seconds,
                    operation="checkpoint snapshot validation",
                ):
                    manifest.validate_snapshot_envelope(self._object_identity_snapshot)
                result = {"status": "ok"}
            except Exception as error:
                result = {"error": f"{type(error).__name__}: {error}"}
        if self._distributed_available():
            broadcast_payload = [result]
            dist.broadcast_object_list(broadcast_payload, src=0)
            result = broadcast_payload[0]
        if not isinstance(result, dict) or result.get("status") != "ok":
            snapshot_error = None if not isinstance(result, dict) else result.get("error")
            raise RuntimeError(f"Tokenizer object identity checkpoint snapshot validation failed: {snapshot_error}")
        self._export_object_identity_snapshot()

    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        """Validate shared source and object-manifest provenance before workers start."""
        del model
        strict_resume = (
            self.require_object_identity_manifest
            or self.require_source_git_commit
            or self.require_source_tree_sha256
            or self.require_config_sha256
        )
        local_resume_ready = not strict_resume or iteration == 0 or self._checkpoint_state_restored
        resume_readiness = [local_resume_ready]
        if self._distributed_available():
            gathered_readiness: list[bool | None] = [None for _ in range(self._world_size())]
            dist.all_gather_object(gathered_readiness, local_resume_ready)
            resume_readiness = [readiness is True for readiness in gathered_readiness]
        if not all(resume_readiness):
            raise RuntimeError(
                "Tokenizer exact resume reached a positive iteration without restoring its dataloader checkpoint "
                f"component on every rank: readiness={resume_readiness}. Refusing to start with fresh cursors or "
                "object identities."
            )
        self._source_git_commit()
        source_tree_sha256 = self._source_tree_sha256()
        config_sha256 = self._config_sha256()
        if self.require_source_tree_sha256 and self._distributed_available():
            gathered_source_trees: list[str | None] = [None for _ in range(self._world_size())]
            dist.all_gather_object(gathered_source_trees, source_tree_sha256)
            if any(candidate != source_tree_sha256 for candidate in gathered_source_trees):
                raise RuntimeError(
                    f"Tokenizer ranks loaded different staged source trees: source_tree_sha256={gathered_source_trees}."
                )
        if self.require_config_sha256 and self._distributed_available():
            gathered_configs: list[str | None] = [None for _ in range(self._world_size())]
            dist.all_gather_object(gathered_configs, config_sha256)
            if any(candidate != config_sha256 for candidate in gathered_configs):
                raise RuntimeError(
                    f"Tokenizer ranks loaded different launch configurations: config_sha256={gathered_configs}."
                )
        if self.require_config_sha256:
            execution_payload = self._execution_receipt_payload(
                source_tree_sha256=source_tree_sha256,
                config_sha256=config_sha256,
            )
            serialized = json.dumps(execution_payload, allow_nan=False, separators=(",", ":"), sort_keys=True)
            log.info(f"{EXECUTION_RECEIPT_LOG_PREFIX} {serialized}", rank0_only=False)
        self._ensure_object_identity_manifest()
        if not self.require_object_identity_manifest:
            return
        assert self._object_identity_manifest_root is not None
        assert self._object_identity_manifest_id is not None
        snapshot_identity = None
        if self._object_identity_snapshot is not None:
            snapshot_identity = (
                self._object_identity_snapshot.entry_count,
                self._object_identity_snapshot.content_sha256,
            )
        finalized_snapshot_identity = None
        if self._object_identity_finalized_snapshot is not None:
            finalized_snapshot_identity = (
                self._object_identity_finalized_snapshot.entry_count,
                self._object_identity_finalized_snapshot.content_sha256,
            )
        local_identity = (
            self._object_identity_manifest_root,
            self._object_identity_manifest_id,
            snapshot_identity,
            finalized_snapshot_identity,
        )
        if self._distributed_available():
            gathered_identities: list[tuple[str, str, tuple[int, str] | None, tuple[int, str] | None] | None] = [
                None for _ in range(self._world_size())
            ]
            dist.all_gather_object(gathered_identities, local_identity)
            if any(identity != local_identity for identity in gathered_identities):
                raise RuntimeError(
                    f"Tokenizer ranks configured different object identity manifests: {gathered_identities!r}."
                )
        if self._checkpoint_state_restored:
            self._validate_object_identity_snapshot()
        else:
            self._export_object_identity_snapshot()

    def _local_payload(self) -> dict[str, dict[str, Any]]:
        """Return this rank's dataloader state payload."""
        current_rank = self._current_rank()
        payload = {
            self._payload_key(stream_name, rank, worker_id): {
                "stream_name": stream_name,
                "rank": rank,
                "worker_id": worker_id,
                "anchor_epoch": state.epoch,
                "anchor_index": state.anchor_index,
                "anchor_sample_offset": state.anchor_sample_offset,
                "sample_offset": state.index,
                "topology_fingerprint": state.topology_fingerprint,
            }
            for (stream_name, rank, worker_id), state in sorted(self.state.items())
            if rank == current_rank
        }
        for stream_name, worker_count in self.expected_stream_workers.items():
            for worker_id in range(worker_count):
                payload.setdefault(
                    self._payload_key(stream_name, current_rank, worker_id),
                    {
                        "stream_name": stream_name,
                        "rank": current_rank,
                        "worker_id": worker_id,
                        "anchor_epoch": 0,
                        "anchor_index": 0,
                        "anchor_sample_offset": 0,
                        "sample_offset": 0,
                        "topology_fingerprint": "",
                    },
                )
        return payload

    def _rank_env_payload(self) -> dict[str, dict[str, dict[str, Any]]]:
        """Return current-rank stream state in the format consumed by workers."""
        payload: dict[str, dict[str, dict[str, Any]]] = {}
        for worker_state in self._local_payload().values():
            stream_name = worker_state["stream_name"]
            worker_id = worker_state["worker_id"]
            payload.setdefault(stream_name, {})[str(worker_id)] = {
                "epoch": worker_state["anchor_epoch"],
                "anchor_epoch": worker_state["anchor_epoch"],
                "anchor_index": worker_state["anchor_index"],
                "anchor_sample_offset": worker_state["anchor_sample_offset"],
                "sample_offset": worker_state["sample_offset"],
                "topology_fingerprint": worker_state["topology_fingerprint"],
            }
        return payload

    def _publish_rank_state_to_env(self) -> None:
        """Expose current-rank no-replace offsets to future DataLoader workers."""
        payload = self._rank_env_payload()
        if len(payload) == 0:
            os.environ.pop(NO_REPLACE_STATE_ENV, None)
            return
        os.environ[NO_REPLACE_STATE_ENV] = json.dumps(payload, sort_keys=True)

    def has_checkpoint_state(self) -> bool:
        """Return whether the DCP checkpointer should persist this callback's state."""
        return self.distributor_type in {"no_replace", "stream_scoped"}

    def state_dict(self) -> dict[str, Any]:
        """Return rank-local state for the DCP dataloader component."""
        payload: dict[str, Any] = {
            "format": _NO_REPLACE_DATALOADER_STATE_FORMAT,
            "source_git_commit": self._source_git_commit(),
            "workers": self._local_payload(),
        }
        source_tree_sha256 = self._source_tree_sha256()
        if source_tree_sha256:
            payload["source_tree_sha256"] = source_tree_sha256
        config_sha256 = self._config_sha256()
        if config_sha256:
            payload["config_sha256"] = config_sha256
        if self.require_object_identity_manifest:
            self._ensure_object_identity_manifest()
            if self._object_identity_snapshot is None:
                if self._distributed_available():
                    raise RuntimeError(
                        "Distributed tokenizer checkpointing must call on_save_checkpoint_start before state_dict."
                    )
                self._capture_object_identity_snapshot()
            assert self._object_identity_snapshot is not None
            payload["object_identity_manifest_root"] = self._object_identity_manifest_root
            payload["object_identity_manifest_id"] = self._object_identity_manifest_id
            payload["object_identity_snapshot"] = self._object_identity_snapshot.to_dict()
            if self.require_finalized_object_identity_manifest:
                assert self._object_identity_finalized_snapshot is not None
                payload["object_identity_finalized_snapshot"] = self._object_identity_finalized_snapshot.to_dict()
        if self.expected_stream_workers:
            payload["expected_stream_workers"] = self.expected_stream_workers
        if self._source_coverage_enabled:
            payload["source_coverage"] = self._source_coverage_state_dict()
        self._record_pending_checkpoint_state(payload)
        return payload

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore this rank's state from a DCP dataloader component."""
        self._checkpoint_state_restored = False
        self._loaded_checkpoint_state_sha256 = None
        self._object_identity_snapshot = None
        self._object_identity_finalized_snapshot = None
        self._source_coverage_observed_sources = set()
        self._source_coverage_verified = False
        if not isinstance(state_dict, dict):
            raise RuntimeError("Tokenizer dataloader checkpoint state must be a dictionary.")
        saved_commit_raw = state_dict.get("source_git_commit", "")
        if not isinstance(saved_commit_raw, str):
            raise RuntimeError("Tokenizer dataloader checkpoint source_git_commit must be a string.")
        saved_commit = saved_commit_raw
        current_commit = os.environ.get(TOKENIZER_SOURCE_GIT_COMMIT_ENV, "")
        if self.require_source_git_commit and (not saved_commit or not current_commit):
            raise RuntimeError("Tokenizer exact resume requires non-empty checkpoint and current source commits.")
        if saved_commit and current_commit and saved_commit != current_commit:
            compatible_checkpoint_commit = os.environ.get(TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_GIT_COMMIT_ENV, "")
            if saved_commit != compatible_checkpoint_commit:
                raise RuntimeError(
                    f"Tokenizer checkpoint source commit {saved_commit} does not match current source {current_commit}."
                )
            log.warning(
                "Allowing explicit tokenizer checkpoint source migration "
                f"from {saved_commit} to {current_commit}; newly saved checkpoints will record the current source."
            )
        saved_source_tree_raw = state_dict.get("source_tree_sha256", "")
        if not isinstance(saved_source_tree_raw, str):
            raise RuntimeError("Tokenizer dataloader checkpoint source_tree_sha256 must be a string.")
        saved_source_tree = saved_source_tree_raw
        if saved_source_tree and (
            len(saved_source_tree) != 64 or any(character not in "0123456789abcdef" for character in saved_source_tree)
        ):
            raise RuntimeError("Tokenizer dataloader checkpoint source_tree_sha256 must be a lowercase SHA256 digest.")
        current_source_tree = self._source_tree_sha256()
        if self.require_source_tree_sha256 and not saved_source_tree:
            raise RuntimeError("Tokenizer exact resume requires a source_tree_sha256 in its dataloader checkpoint.")
        if self.require_source_tree_sha256 and saved_source_tree != current_source_tree:
            compatible_checkpoint_source_tree = os.environ.get(
                TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_TREE_SHA256_ENV,
                "",
            )
            if compatible_checkpoint_source_tree and (
                len(compatible_checkpoint_source_tree) != 64
                or any(character not in "0123456789abcdef" for character in compatible_checkpoint_source_tree)
            ):
                raise RuntimeError(
                    f"{TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_TREE_SHA256_ENV} must be a lowercase SHA256 digest."
                )
            if saved_source_tree != compatible_checkpoint_source_tree:
                raise RuntimeError(
                    "Tokenizer checkpoint source tree does not match the current staged source tree: "
                    f"checkpoint={saved_source_tree}, current={current_source_tree}."
                )
            log.warning(
                "Allowing explicit tokenizer checkpoint source-tree migration "
                f"from {saved_source_tree} to {current_source_tree}; newly saved checkpoints will record the "
                "current staged source tree."
            )
        saved_config_raw = state_dict.get("config_sha256", "")
        if not isinstance(saved_config_raw, str):
            raise RuntimeError("Tokenizer dataloader checkpoint config_sha256 must be a string.")
        saved_config = saved_config_raw
        if saved_config and (
            len(saved_config) != 64 or any(character not in "0123456789abcdef" for character in saved_config)
        ):
            raise RuntimeError("Tokenizer dataloader checkpoint config_sha256 must be a lowercase SHA256 digest.")
        current_config = self._config_sha256()
        if self.require_config_sha256 and not saved_config:
            raise RuntimeError("Tokenizer exact resume requires a config_sha256 in its dataloader checkpoint.")
        if self.require_config_sha256 and saved_config != current_config:
            raise RuntimeError(
                "Tokenizer checkpoint launch configuration does not match the current launch: "
                f"checkpoint={saved_config}, current={current_config}."
            )
        if self.require_object_identity_manifest:
            self._object_identity_manifest_root = require_nonempty_string(
                state_dict.get("object_identity_manifest_root"),
                field_name="object_identity_manifest_root",
                context="tokenizer dataloader checkpoint",
            )
            self._object_identity_manifest_id = require_nonempty_string(
                state_dict.get("object_identity_manifest_id"),
                field_name="object_identity_manifest_id",
                context="tokenizer dataloader checkpoint",
            )
            if self.require_finalized_object_identity_manifest:
                self._object_identity_finalized_snapshot = ObjectIdentitySnapshot.from_dict(
                    state_dict.get("object_identity_finalized_snapshot")
                )
            self._ensure_object_identity_manifest()
            self._object_identity_snapshot = ObjectIdentitySnapshot.from_dict(
                state_dict.get("object_identity_snapshot")
            )
        if self.expected_stream_workers:
            saved_stream_workers = self._validate_stream_worker_manifest(
                state_dict.get("expected_stream_workers"),
                context="checkpoint expected stream/worker manifest",
            )
            if saved_stream_workers != self.expected_stream_workers:
                raise RuntimeError(
                    "Tokenizer checkpoint does not contain the exact expected stream/worker manifest: "
                    f"checkpoint={saved_stream_workers!r}, current={self.expected_stream_workers!r}."
                )
        if self._source_coverage_enabled:
            self._load_source_coverage_state(state_dict.get("source_coverage"))
        self.state = {}
        current_rank = self._current_rank()
        workers = self._normalize_state_payload(state_dict)
        if self.expected_stream_workers:
            expected_keys = {
                self._payload_key(stream_name, current_rank, worker_id)
                for stream_name, worker_count in self.expected_stream_workers.items()
                for worker_id in range(worker_count)
            }
            for per_worker_state in workers.values():
                stream_name = per_worker_state["stream_name"]
                rank = per_worker_state["rank"]
                worker_id = per_worker_state["worker_id"]
                if rank >= self._world_size():
                    raise RuntimeError(
                        "Tokenizer checkpoint contains a cursor for an impossible rank: "
                        f"rank={rank}, world_size={self._world_size()}."
                    )
                worker_count = self.expected_stream_workers.get(stream_name)
                if worker_count is None or worker_id >= worker_count:
                    raise RuntimeError(
                        "Tokenizer checkpoint contains a cursor outside the expected stream/worker manifest: "
                        f"stream={stream_name!r}, worker={worker_id}."
                    )
            current_rank_keys = {
                key for key, per_worker_state in workers.items() if per_worker_state["rank"] == current_rank
            }
            if current_rank_keys != expected_keys:
                raise RuntimeError(
                    "Tokenizer checkpoint does not contain the exact current-rank stream/worker cursors: "
                    f"missing={sorted(expected_keys - current_rank_keys)}, "
                    f"unexpected={sorted(current_rank_keys - expected_keys)}."
                )
        for per_worker_state in workers.values():
            rank = per_worker_state["rank"]
            if rank != current_rank:
                continue
            stream_name = per_worker_state["stream_name"]
            worker_id = per_worker_state["worker_id"]
            epoch = per_worker_state["epoch"]
            index = per_worker_state["index"]
            anchor_index = per_worker_state["anchor_index"]
            anchor_sample_offset = per_worker_state["anchor_sample_offset"]
            topology_fingerprint = per_worker_state["topology_fingerprint"]
            self.state[self._state_key(stream_name, rank, worker_id)] = NoReplaceShardlistState(
                stream_name=stream_name,
                rank=rank,
                worker_id=worker_id,
                epoch=epoch,
                index=index,
                anchor_index=anchor_index,
                anchor_sample_offset=anchor_sample_offset,
                topology_fingerprint=topology_fingerprint,
            )
            log.info(
                f"Loaded no_replace dataloader state for stream {stream_name} rank {rank} worker {worker_id}: "
                f"anchor_epoch={epoch}, anchor_index={anchor_index}, "
                f"anchor_sample_offset={anchor_sample_offset}, sample_offset={index}"
            )
        self._publish_rank_state_to_env()
        self._checkpoint_state_restored = True
        self._loaded_checkpoint_state_sha256 = self._checkpoint_payload_sha256(state_dict)

    @staticmethod
    def _checkpoint_payload_sha256(payload: dict[str, Any]) -> str:
        """Hash the complete JSON-compatible dataloader checkpoint component."""
        serialized = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()

    def _record_pending_checkpoint_state(self, payload: dict[str, Any]) -> None:
        """Bind the exact dataloader payload to the save currently being prepared."""
        digest = self._checkpoint_payload_sha256(payload)
        with self._checkpoint_receipt_lock:
            iteration = self._checkpoint_save_iteration
            if iteration is None:
                return
            previous_digest = self._pending_checkpoint_state_sha256.get(iteration)
            if previous_digest is not None and previous_digest != digest:
                raise RuntimeError(
                    "Tokenizer checkpoint iteration received two different dataloader state components: "
                    f"iteration={iteration}."
                )
            self._pending_checkpoint_state_sha256[iteration] = digest

    def _take_pending_checkpoint_state_sha256(self, *, iteration: int) -> str:
        """Consume the exact state digest belonging to one durable checkpoint."""
        with self._checkpoint_receipt_lock:
            digest = self._pending_checkpoint_state_sha256.pop(iteration, None)
        if digest is None:
            raise RuntimeError(
                f"Tokenizer checkpoint success has no matching dataloader state component: iteration={iteration}."
            )
        return digest

    def _checkpoint_receipt_payload(
        self,
        *,
        iteration: int,
        dataloader_state_sha256: str,
    ) -> dict[str, Any]:
        """Return common fail-closed provenance for one checkpoint receipt."""
        source_tree_sha256 = self._source_tree_sha256()
        if self.require_source_tree_sha256 and not source_tree_sha256:
            raise RuntimeError("Tokenizer checkpoint receipt requires staged source provenance.")
        return {
            "config_sha256": self._config_sha256(),
            "dataloader_state_sha256": dataloader_state_sha256,
            "iteration": iteration,
            "rank": self._current_rank(),
            "schema_version": _CHECKPOINT_RECEIPT_SCHEMA_VERSION,
            "source_tree_sha256": source_tree_sha256,
        }

    def _normalize_state_payload(self, payload: Any) -> dict[str, dict[str, Any]]:
        """Normalize current and legacy dataloader-state payloads."""
        if not isinstance(payload, dict):
            raise RuntimeError("Tokenizer dataloader checkpoint state must be a dictionary.")

        workers = payload.get("workers")
        if payload.get("format") == _NO_REPLACE_DATALOADER_STATE_FORMAT and isinstance(workers, dict):
            return self._normalize_exact_workers(workers, include_anchor_sample_offset=True)
        if payload.get("format") == _NO_REPLACE_STREAM_RANK_WORKER_V2_FORMAT and isinstance(workers, dict):
            return self._normalize_exact_workers(workers, include_anchor_sample_offset=False)
        if payload.get("format") == _NO_REPLACE_STREAM_RANK_WORKER_V1_FORMAT and isinstance(workers, dict):
            return self._normalize_coarse_workers(workers, stream_scoped=True)
        if payload.get("format") == _NO_REPLACE_LEGACY_RANK_WORKER_FORMAT and isinstance(workers, dict):
            return self._normalize_coarse_workers(workers, stream_scoped=False)
        if "format" in payload:
            raise RuntimeError(f"Unsupported tokenizer dataloader checkpoint format: {payload.get('format')!r}.")

        # Backward-compatible fallback for the initial rank-local prototype:
        # {worker_id: {"epoch": ..., "index": ...}}.
        current_rank = self._current_rank()
        if current_rank != 0:
            log.warning(
                "Ignoring legacy rank-local no_replace dataloader state on nonzero rank; "
                "resume requires the rank-aware no_replace_rank_worker_v1 payload."
            )
            return {}
        normalized = {}
        for worker_id_raw, per_worker_state in payload.items():
            context = f"legacy rank-local worker {worker_id_raw!r}"
            if not isinstance(worker_id_raw, str) or not isinstance(per_worker_state, dict):
                raise RuntimeError(f"Invalid {context} payload.")
            try:
                worker_id = int(worker_id_raw)
            except ValueError as error:
                raise RuntimeError(f"Invalid worker key for {context}.") from error
            worker_id = require_nonnegative_int(worker_id, field_name="worker_id", context=context)
            if worker_id_raw != str(worker_id):
                raise RuntimeError(f"Noncanonical worker key for {context}.")
            normalized[self._payload_key(NO_REPLACE_DEFAULT_STREAM, current_rank, worker_id)] = {
                "stream_name": NO_REPLACE_DEFAULT_STREAM,
                "rank": current_rank,
                "worker_id": worker_id,
                "epoch": require_nonnegative_int(per_worker_state.get("epoch"), field_name="epoch", context=context),
                "index": 0,
                "anchor_index": require_nonnegative_int(
                    per_worker_state.get("index"), field_name="index", context=context
                ),
                "anchor_sample_offset": 0,
                "topology_fingerprint": "",
            }
        return normalized

    def _normalize_exact_workers(
        self,
        workers: dict[Any, Any],
        *,
        include_anchor_sample_offset: bool,
    ) -> dict[str, dict[str, Any]]:
        """Validate exact stream/rank/worker cursor records."""
        normalized: dict[str, dict[str, Any]] = {}
        for key, value in workers.items():
            context = f"exact dataloader worker {key!r}"
            if not isinstance(key, str) or not isinstance(value, dict):
                raise RuntimeError(f"Invalid {context} payload.")
            stream_name = require_nonempty_string(value.get("stream_name"), field_name="stream_name", context=context)
            rank = require_nonnegative_int(value.get("rank"), field_name="rank", context=context)
            worker_id = require_nonnegative_int(value.get("worker_id"), field_name="worker_id", context=context)
            expected_key = self._payload_key(stream_name, rank, worker_id)
            if key != expected_key:
                raise RuntimeError(f"Dataloader worker key {key!r} does not match embedded identity {expected_key!r}.")
            epoch = require_nonnegative_int(value.get("anchor_epoch"), field_name="anchor_epoch", context=context)
            index = require_nonnegative_int(value.get("sample_offset"), field_name="sample_offset", context=context)
            anchor_index = require_nonnegative_int(
                value.get("anchor_index", 0), field_name="anchor_index", context=context
            )
            anchor_sample_offset = require_nonnegative_int(
                value.get("anchor_sample_offset", 0) if include_anchor_sample_offset else 0,
                field_name="anchor_sample_offset",
                context=context,
            )
            positive_state = any((epoch, index, anchor_index, anchor_sample_offset))
            topology_fingerprint = require_topology_fingerprint(
                value.get("topology_fingerprint", ""),
                context=context,
                required=positive_state,
            )
            normalized[key] = {
                "stream_name": stream_name,
                "rank": rank,
                "worker_id": worker_id,
                "epoch": epoch,
                "index": index,
                "anchor_index": anchor_index,
                "anchor_sample_offset": anchor_sample_offset,
                "topology_fingerprint": topology_fingerprint,
            }
        return normalized

    def _normalize_coarse_workers(
        self,
        workers: dict[Any, Any],
        *,
        stream_scoped: bool,
    ) -> dict[str, dict[str, Any]]:
        """Validate historical TAR-granular cursor records."""
        normalized: dict[str, dict[str, Any]] = {}
        for key, value in workers.items():
            context = f"coarse dataloader worker {key!r}"
            if not isinstance(key, str) or not isinstance(value, dict):
                raise RuntimeError(f"Invalid {context} payload.")
            stream_name = (
                require_nonempty_string(value.get("stream_name"), field_name="stream_name", context=context)
                if stream_scoped
                else NO_REPLACE_DEFAULT_STREAM
            )
            rank = require_nonnegative_int(value.get("rank"), field_name="rank", context=context)
            worker_id = require_nonnegative_int(value.get("worker_id"), field_name="worker_id", context=context)
            expected_key = self._payload_key(stream_name, rank, worker_id) if stream_scoped else f"{rank}:{worker_id}"
            if key != expected_key:
                raise RuntimeError(f"Dataloader worker key {key!r} does not match embedded identity {expected_key!r}.")
            normalized[self._payload_key(stream_name, rank, worker_id)] = {
                "stream_name": stream_name,
                "rank": rank,
                "worker_id": worker_id,
                "epoch": require_nonnegative_int(value.get("epoch"), field_name="epoch", context=context),
                "index": 0,
                "anchor_index": require_nonnegative_int(value.get("index"), field_name="index", context=context),
                "anchor_sample_offset": 0,
                "topology_fingerprint": "",
            }
        return normalized

    def _track_batch_state(
        self,
        data_batch: dict[str, torch.Tensor],
        iteration: int = 0,
    ) -> None:
        """Track latest no-replace position reported by the collate output."""
        if self.distributor_type not in {"no_replace", "stream_scoped"}:
            return
        required_keys = {"sample_worker_id", "sample_epoch", "sample_index"}
        if not required_keys.issubset(data_batch):
            return

        if "sample_rank" in data_batch:
            ranks = data_batch["sample_rank"].detach().cpu().tolist()  # [N]
        else:
            ranks = [self._current_rank()] * len(data_batch["sample_worker_id"])  # [N]
        worker_ids = data_batch["sample_worker_id"].detach().cpu().tolist()  # [N]
        if "sample_resume_anchor_epoch" in data_batch:
            epochs = data_batch["sample_resume_anchor_epoch"].detach().cpu().tolist()  # [N]
        else:
            epochs = data_batch["sample_epoch"].detach().cpu().tolist()  # [N]
        if "sample_resume_anchor_index" in data_batch:
            anchor_indices = data_batch["sample_resume_anchor_index"].detach().cpu().tolist()  # [N]
        else:
            anchor_indices = [0] * len(worker_ids)
        if "sample_resume_anchor_sample_offset" in data_batch:
            anchor_sample_offsets = data_batch["sample_resume_anchor_sample_offset"].detach().cpu().tolist()  # [N]
        else:
            anchor_sample_offsets = [0] * len(worker_ids)
        indices = data_batch["sample_index"].detach().cpu().tolist()  # [N]
        stream_names = data_batch.get("sample_stream_name")
        if stream_names is None:
            stream_names = [NO_REPLACE_DEFAULT_STREAM] * len(worker_ids)
        topology_fingerprints = data_batch.get("sample_topology_fingerprint")
        if topology_fingerprints is None:
            topology_fingerprints = [""] * len(worker_ids)
        batch_worker_ids: dict[str, int] = {}
        for (
            stream_name_raw,
            rank_raw,
            worker_id_raw,
            epoch_raw,
            anchor_index_raw,
            anchor_sample_offset_raw,
            index_raw,
            fingerprint_raw,
        ) in zip(
            stream_names,
            ranks,
            worker_ids,
            epochs,
            anchor_indices,
            anchor_sample_offsets,
            indices,
            topology_fingerprints,
            strict=True,
        ):
            stream_name = str(stream_name_raw)
            rank = int(rank_raw)
            worker_id = int(worker_id_raw)
            epoch = int(epoch_raw)
            anchor_index = int(anchor_index_raw)
            anchor_sample_offset = int(anchor_sample_offset_raw)
            index = int(index_raw)
            topology_fingerprint = str(fingerprint_raw)
            if self.expected_stream_workers:
                worker_count = self.expected_stream_workers.get(stream_name)
                if worker_count is None:
                    raise RuntimeError(f"Observed unconfigured stream-scoped cursor {stream_name!r}.")
                current_rank = self._current_rank()
                if rank != current_rank:
                    raise RuntimeError(f"Observed stream-scoped cursor for rank {rank}, expected rank {current_rank}.")
                if not 0 <= worker_id < worker_count:
                    raise RuntimeError(
                        f"Observed invalid worker {worker_id} for stream {stream_name!r} with {worker_count} workers."
                    )
                previous_batch_worker_id = batch_worker_ids.setdefault(stream_name, worker_id)
                if previous_batch_worker_id != worker_id:
                    raise RuntimeError(
                        f"One collated batch mixed DataLoader workers for stream {stream_name!r}: "
                        f"{previous_batch_worker_id} and {worker_id}."
                    )
            state_key = self._state_key(stream_name, rank, worker_id)
            current = self.state.get(state_key)
            if (
                current is not None
                and current.topology_fingerprint
                and topology_fingerprint
                and current.topology_fingerprint != topology_fingerprint
            ):
                raise RuntimeError(
                    f"No-replace topology fingerprint changed for stream {stream_name!r}, "
                    f"rank {rank}, worker {worker_id}."
                )
            same_anchor = current is not None and (
                current.epoch,
                current.anchor_index,
                current.anchor_sample_offset,
            ) == (epoch, anchor_index, anchor_sample_offset)
            if current is None or not same_anchor or current.index < index:
                self.state[state_key] = NoReplaceShardlistState(
                    stream_name=stream_name,
                    rank=rank,
                    worker_id=worker_id,
                    epoch=epoch,
                    index=index,
                    anchor_index=anchor_index,
                    anchor_sample_offset=anchor_sample_offset,
                    topology_fingerprint=topology_fingerprint,
                )
        self._publish_rank_state_to_env()

        if self.verbose and iteration % self.config.trainer.logging_iter == 0:
            message = "\n".join(
                f"no_replace stream {stream_name} rank {rank} worker {worker_id}: "
                f"anchor_epoch={state.epoch}, anchor_index={state.anchor_index}, "
                f"anchor_sample_offset={state.anchor_sample_offset}, sample_offset={state.index}"
                for (stream_name, rank, worker_id), state in sorted(self.state.items())
            )
            if message:
                log.info(message)

    def _trace_sample_keys(
        self,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int,
    ) -> None:
        """Emit a bounded per-rank sample trace for resume acceptance tests."""
        if not self._sample_trace_iteration_is_active(iteration):
            return

        if self._sample_trace_iteration != iteration:
            self._sample_trace_iteration = iteration
            self._sample_trace_microbatch_index = 0
        task_type = self._trace_task_type(output_batch.get("task_type", data_batch.get("task_type")))
        payload = {
            "collate_counts": {
                "dropped": self._trace_scalar_int(data_batch.get("collate_dropped_samples")),
                "raw": self._trace_scalar_int(data_batch.get("collate_raw_samples")),
                "used": self._trace_scalar_int(data_batch.get("collate_used_samples")),
            },
            "consumed_sample_cursors": self._trace_consumed_sample_cursors(data_batch),
            "iteration": iteration,
            "loss": self._trace_scalar_float(loss),
            "microbatch_index": self._sample_trace_microbatch_index,
            "packed_sample_keys": data_batch.get("packed_sample_keys", []),
            "packed_source_urls": data_batch.get("packed_source_urls", []),
            "packed_dataset_names": data_batch.get("packed_dataset_names", []),
            "rank": self._current_rank(),
            "task_type": task_type,
        }
        if self.sample_trace_post_collate_content:
            pending_trace = self._pending_post_collate_trace
            self._pending_post_collate_trace = None
            if pending_trace is None:
                raise RuntimeError("Post-collate tracing requires a matching batch-start fingerprint.")
            pending_iteration, pending_task_type, content_sha256, present_keys, post_collate_work = pending_trace
            if pending_iteration != iteration or pending_task_type != task_type:
                raise RuntimeError("Post-collate batch-start and batch-end trace metadata do not match.")
            payload.update(
                {
                    POST_COLLATE_CONTENT_SHA256_KEY: content_sha256,
                    POST_COLLATE_PRESENT_KEYS_KEY: present_keys,
                    POST_COLLATE_WORK_KEY: post_collate_work,
                }
            )
        self._sample_trace_microbatch_index += 1
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        log.info(f"{SAMPLE_KEY_TRACE_LOG_PREFIX} {serialized}", rank0_only=False)

    def _sample_trace_iteration_is_active(self, iteration: int) -> bool:
        """Return whether one microbatch falls inside the configured trace window."""
        start_iteration = self.sample_trace_start_iteration
        end_iteration = self.sample_trace_end_iteration
        return (
            start_iteration is not None and end_iteration is not None and start_iteration <= iteration < end_iteration
        )

    @staticmethod
    def _trace_task_type(value: Any) -> str:
        """Normalize the task label shared by batch-start and batch-end hooks."""
        if isinstance(value, list | tuple):
            return str(value[0]) if value else ""
        return "" if value is None else str(value)

    def on_training_step_batch_start(
        self,
        model: PipelineBase,
        data: dict[str, Any],
        iteration: int = 0,
    ) -> None:
        """Capture traced input content before the model can mutate its batch."""
        del model
        if not self.sample_trace_post_collate_content or not self._sample_trace_iteration_is_active(iteration):
            return
        if self._pending_post_collate_trace is not None:
            raise RuntimeError("Previous post-collate batch-start fingerprint was not consumed.")
        if self._sample_trace_iteration != iteration:
            self._sample_trace_iteration = iteration
            self._sample_trace_microbatch_index = 0
        task_type = self._trace_task_type(data.get("task_type"))
        content_sha256, present_keys, post_collate_work = _post_collate_fingerprint(data, task_type=task_type)
        self._pending_post_collate_trace = (
            iteration,
            task_type,
            content_sha256,
            present_keys,
            post_collate_work,
        )
        # Emit the exact structural record before model execution. A CUDA or
        # distributed backward hang cannot reach the paired batch-end hook, so
        # retaining this start record is necessary to identify and replay the
        # triggering batch without weakening deterministic sample selection.
        payload = {
            "consumed_sample_cursors": self._trace_consumed_sample_cursors(data),
            "iteration": iteration,
            "microbatch_index": self._sample_trace_microbatch_index,
            "packed_dataset_names": data.get("packed_dataset_names", []),
            "packed_sample_keys": data.get("packed_sample_keys", []),
            "packed_source_urls": data.get("packed_source_urls", []),
            POST_COLLATE_CONTENT_SHA256_KEY: content_sha256,
            POST_COLLATE_PRESENT_KEYS_KEY: present_keys,
            POST_COLLATE_WORK_KEY: post_collate_work,
            "rank": self._current_rank(),
            "task_type": task_type,
        }
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        log.info(f"{SAMPLE_KEY_TRACE_BATCH_START_LOG_PREFIX} {serialized}", rank0_only=False)

    @staticmethod
    def _trace_scalar_int(value: Any) -> int | None:
        """Convert one scalar collate statistic into a JSON-safe integer."""
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                return None
            return int(value.detach().cpu().item())  # []
        if isinstance(value, int | float):
            return int(value)
        return None

    @staticmethod
    def _trace_scalar_float(value: Any) -> float | None:
        """Convert one scalar loss to a JSON-safe floating-point value."""
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                return None
            return float(value.detach().cpu().item())  # []
        if isinstance(value, int | float):
            return float(value)
        return None

    @staticmethod
    def _trace_list(value: Any) -> list[Any]:
        """Convert one batch metadata vector into a JSON-safe list."""
        if isinstance(value, torch.Tensor):
            converted = value.detach().cpu().tolist()  # [N]
            return converted if isinstance(converted, list) else [converted]
        if isinstance(value, list | tuple):
            return list(value)
        return []

    def _trace_consumed_sample_cursors(self, data_batch: dict[str, Any]) -> list[dict[str, Any]]:
        """Return exact raw-row cursors, including rows later dropped by packing."""
        required_keys = {"sample_worker_id", "sample_epoch", "sample_index"}
        if not required_keys.issubset(data_batch):
            return []

        worker_ids = self._trace_list(data_batch["sample_worker_id"])
        sample_count = len(worker_ids)
        sample_epochs = self._trace_list(data_batch["sample_epoch"])
        sample_indices = self._trace_list(data_batch["sample_index"])
        ranks = self._trace_list(data_batch.get("sample_rank")) or [self._current_rank()] * sample_count
        stream_names = (
            self._trace_list(data_batch.get("sample_stream_name")) or [NO_REPLACE_DEFAULT_STREAM] * sample_count
        )
        anchor_epochs = self._trace_list(data_batch.get("sample_resume_anchor_epoch")) or sample_epochs
        anchor_indices = self._trace_list(data_batch.get("sample_resume_anchor_index")) or [0] * sample_count
        anchor_sample_offsets = (
            self._trace_list(data_batch.get("sample_resume_anchor_sample_offset")) or [0] * sample_count
        )
        topology_fingerprints = self._trace_list(data_batch.get("sample_topology_fingerprint")) or [""] * sample_count

        return [
            {
                "anchor_epoch": int(anchor_epoch),
                "anchor_index": int(anchor_index),
                "anchor_sample_offset": int(anchor_sample_offset),
                "epoch": int(sample_epoch),
                "rank": int(rank),
                "sample_index": int(sample_index),
                "stream_name": str(stream_name),
                "topology_fingerprint": str(topology_fingerprint),
                "worker_id": int(worker_id),
            }
            for (
                stream_name,
                rank,
                worker_id,
                sample_epoch,
                sample_index,
                anchor_epoch,
                anchor_index,
                anchor_sample_offset,
                topology_fingerprint,
            ) in zip(
                stream_names,
                ranks,
                worker_ids,
                sample_epochs,
                sample_indices,
                anchor_epochs,
                anchor_indices,
                anchor_sample_offsets,
                topology_fingerprints,
                strict=True,
            )
        ]

    def on_training_step_batch_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """Track no-replace state before checkpoint save boundaries."""
        del model
        self._trace_sample_keys(data_batch=data_batch, output_batch=output_batch, loss=loss, iteration=iteration)
        self._track_source_coverage(data_batch=data_batch, iteration=iteration)
        self._track_batch_state(data_batch=data_batch, iteration=iteration)

    def on_save_checkpoint_start(self, model: PipelineBase, iteration: int = 0) -> None:
        """Gather rank-local no-replace state before rank 0 writes the checkpoint."""
        del model
        if self.distributor_type not in {"no_replace", "stream_scoped"}:
            return

        with self._checkpoint_receipt_lock:
            if self._checkpoint_save_iteration is not None:
                raise RuntimeError(
                    "Tokenizer checkpoint preparation overlapped another synchronous checkpoint phase: "
                    f"active_iteration={self._checkpoint_save_iteration}, next_iteration={iteration}."
                )
            self._checkpoint_save_iteration = iteration

        self._capture_object_identity_snapshot()
        if self._source_coverage_enabled:
            self._source_coverage_observed_sources = self._gather_source_coverage()
            self._validate_gathered_source_coverage(iteration=iteration)

        local_payload = self._local_payload()
        if self._distributed_available():
            gathered_payloads: list[dict[str, dict[str, Any]] | None] = [None for _ in range(self._world_size())]
            dist.all_gather_object(gathered_payloads, local_payload)
            merged_payload: dict[str, dict[str, Any]] = {}
            for payload in gathered_payloads:
                if payload:
                    merged_payload.update(payload)
            self._gathered_state = merged_payload
        else:
            self._gathered_state = local_payload

    def on_save_checkpoint(self, model: PipelineBase, state_dict: dict[str, Any]) -> None:
        """Write dataloader state into the checkpoint payload."""
        del model
        if self.distributor_type not in {"no_replace", "stream_scoped"}:
            return
        if "dataloader" in state_dict:
            # DCP obtains the rank-local payload through state_dict(). Keep the
            # gathered payload below only for legacy monolithic checkpoints.
            self._gathered_state = None
            return
        if self._gathered_state is None:
            if self._world_size() > 1:
                log.warning(
                    "DataLoaderStateCallback is writing rank-local no_replace dataloader state without "
                    "a prior all-rank gather; resume may lose offsets for other ranks."
                )
            workers = self._local_payload()
        else:
            workers = self._gathered_state
        dataloader_state: dict[str, Any] = {
            "format": _NO_REPLACE_DATALOADER_STATE_FORMAT,
            "source_git_commit": self._source_git_commit(),
            "workers": workers,
        }
        source_tree_sha256 = self._source_tree_sha256()
        if source_tree_sha256:
            dataloader_state["source_tree_sha256"] = source_tree_sha256
        config_sha256 = self._config_sha256()
        if config_sha256:
            dataloader_state["config_sha256"] = config_sha256
        if self.require_object_identity_manifest:
            self._ensure_object_identity_manifest()
            if self._object_identity_snapshot is None:
                raise RuntimeError("Tokenizer checkpoint boundary did not create an object identity entry snapshot.")
            dataloader_state["object_identity_manifest_root"] = self._object_identity_manifest_root
            dataloader_state["object_identity_manifest_id"] = self._object_identity_manifest_id
            dataloader_state["object_identity_snapshot"] = self._object_identity_snapshot.to_dict()
            if self.require_finalized_object_identity_manifest:
                assert self._object_identity_finalized_snapshot is not None
                dataloader_state["object_identity_finalized_snapshot"] = (
                    self._object_identity_finalized_snapshot.to_dict()
                )
        if self.expected_stream_workers:
            dataloader_state["expected_stream_workers"] = self.expected_stream_workers
        if self._source_coverage_enabled:
            dataloader_state["source_coverage"] = self._source_coverage_state_dict()
        state_dict["dataloader"] = dataloader_state
        self._record_pending_checkpoint_state(dataloader_state)
        for worker_key, state in sorted(workers.items()):
            log.info(
                f"Saved no_replace dataloader state for stream:rank:worker {worker_key}: "
                f"anchor_epoch={state['anchor_epoch']}, anchor_index={state['anchor_index']}, "
                f"anchor_sample_offset={state['anchor_sample_offset']}, sample_offset={state['sample_offset']}"
            )
        self._gathered_state = None

    def on_save_checkpoint_end(self, model: PipelineBase, iteration: int = 0) -> None:
        """Close only the synchronous preparation phase; the save may remain in flight."""
        del model
        if self.distributor_type not in {"no_replace", "stream_scoped"}:
            return
        with self._checkpoint_receipt_lock:
            if self._checkpoint_save_iteration != iteration:
                raise RuntimeError(
                    "Tokenizer checkpoint preparation ended at a different iteration: "
                    f"active_iteration={self._checkpoint_save_iteration}, end_iteration={iteration}."
                )
            self._checkpoint_save_iteration = None

    def on_load_checkpoint(self, model: PipelineBase, state_dict: dict[str, Any]) -> None:
        """Restore dataloader state and expose it to worker processes via env vars."""
        del model
        if self.distributor_type not in {"no_replace", "stream_scoped"}:
            return
        if "dataloader" not in state_dict:
            if self._checkpoint_state_restored:
                log.info("Dataloader state was already restored from the DCP component")
                return
            os.environ.pop(NO_REPLACE_STATE_ENV, None)
            log.info("No dataloader state found in checkpoint")
            return
        self.load_state_dict(state_dict["dataloader"])

    def on_load_checkpoint_end(
        self,
        model: PipelineBase,
        iteration: int = 0,
        checkpoint_path: str | None = None,
    ) -> None:
        """Publish a receipt binding a resumed run to its exact dataloader state."""
        del model
        if self.distributor_type not in {"no_replace", "stream_scoped"} or iteration == 0:
            return
        if not self._checkpoint_state_restored or not isinstance(checkpoint_path, str) or not checkpoint_path:
            raise RuntimeError("Tokenizer resume requires a restored dataloader state and checkpoint path.")
        if self._current_rank() != 0:
            return
        if self._loaded_checkpoint_state_sha256 is None:
            raise RuntimeError("Tokenizer checkpoint load receipt requires a hashed dataloader state component.")
        payload = {
            **self._checkpoint_receipt_payload(
                iteration=iteration,
                dataloader_state_sha256=self._loaded_checkpoint_state_sha256,
            ),
            "checkpoint_path": checkpoint_path,
        }
        serialized = json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True)
        log.info(f"{CHECKPOINT_LOAD_RECEIPT_LOG_PREFIX} {serialized}")

    def on_save_checkpoint_success(self, iteration: int = 0, elapsed_time: float = 0) -> None:
        """Publish a receipt only after the exact dataloader checkpoint is durable."""
        del elapsed_time
        if self.distributor_type not in {"no_replace", "stream_scoped"}:
            return
        dataloader_state_sha256 = self._take_pending_checkpoint_state_sha256(iteration=iteration)
        if self._current_rank() != 0:
            return
        payload = {
            **self._checkpoint_receipt_payload(
                iteration=iteration,
                dataloader_state_sha256=dataloader_state_sha256,
            ),
        }
        checkpoint_config = getattr(getattr(self, "config", None), "checkpoint", None)
        if bool(getattr(checkpoint_config, "require_tokenizer_acceptance_marker", False)):
            checkpointer = getattr(getattr(self, "trainer", None), "checkpointer", None)
            publish_acceptance = getattr(checkpointer, "publish_tokenizer_checkpoint_acceptance", None)
            if not callable(publish_acceptance):
                raise RuntimeError(
                    "Tokenizer checkpoint acceptance is required, but the active checkpointer cannot publish it."
                )
            publish_acceptance(payload)
        serialized = json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True)
        log.info(f"{CHECKPOINT_SAVE_RECEIPT_LOG_PREFIX} {serialized}")


__all__ = [
    "CHECKPOINT_LOAD_RECEIPT_LOG_PREFIX",
    "CHECKPOINT_SAVE_RECEIPT_LOG_PREFIX",
    "DataLoaderStateCallback",
    "EXECUTION_RECEIPT_LOG_PREFIX",
    "NoReplaceShardlistState",
    "TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_GIT_COMMIT_ENV",
    "TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_TREE_SHA256_ENV",
]

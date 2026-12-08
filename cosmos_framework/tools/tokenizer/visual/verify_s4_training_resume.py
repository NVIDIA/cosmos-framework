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

"""Compare privacy-sensitive S4 reference/resume logs without exporting identities."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
from pathlib import Path
from typing import Any

from cosmos_framework.callbacks.tokenizer.uniae.dataloader_state import SAMPLE_KEY_TRACE_LOG_PREFIX

_SCHEMA_VERSION = 2
_GIT_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}\Z")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
_REQUIRED_TRACE_FIELDS: frozenset[str] = frozenset(
    {
        "collate_counts",
        "consumed_sample_cursors",
        "iteration",
        "loss",
        "microbatch_index",
        "packed_sample_keys",
        "packed_source_urls",
        "post_collate_content_sha256",
        "post_collate_present_keys",
        "post_collate_work",
        "rank",
        "task_type",
    }
)
_REQUIRED_CURSOR_FIELDS: frozenset[str] = frozenset(
    {
        "anchor_epoch",
        "anchor_index",
        "anchor_sample_offset",
        "epoch",
        "rank",
        "sample_index",
        "stream_name",
        "topology_fingerprint",
        "worker_id",
    }
)
_CURSOR_INTEGER_FIELDS: frozenset[str] = frozenset(
    {
        "anchor_epoch",
        "anchor_index",
        "anchor_sample_offset",
        "epoch",
        "rank",
        "sample_index",
        "worker_id",
    }
)
_TRACE_CONTAINER_TYPES: dict[str, type] = {
    "collate_counts": dict,
    "consumed_sample_cursors": list,
    "packed_sample_keys": list,
    "packed_source_urls": list,
    "post_collate_present_keys": list,
    "post_collate_work": dict,
}
_REQUIRED_POST_COLLATE_KEYS: frozenset[str] = frozenset({"coords", "feats"})
_REQUIRED_POST_COLLATE_WORK_FIELDS: frozenset[str] = frozenset(
    {"coord_rows", "coords_shape", "feats_shape", "vision_patch_rows"}
)


def _canonical_json_bytes(value: Any) -> bytes:
    """Serialize one trace deterministically."""
    return json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()


def _sha256_json(value: Any) -> str:
    """Return a privacy-safe digest for one exact trace."""
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _sha256_file(path: Path) -> str:
    """Return the digest of one regular provenance file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_private_log(path: Path) -> str:
    """Read one regular rank log that is inaccessible to other users."""
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"Training-resume log is not a regular file: {path}.")
    if path.stat().st_mode & 0o077:
        raise RuntimeError(f"Training-resume log must be private: {path}.")
    return path.read_text(encoding="utf-8", errors="replace")


def _parse_trace_records(text: str) -> list[dict[str, Any]]:
    """Extract exact sample-trace dictionaries from one rank log."""
    decoder = json.JSONDecoder()
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        marker_index = line.find(SAMPLE_KEY_TRACE_LOG_PREFIX)
        if marker_index < 0:
            continue
        payload_start = marker_index + len(SAMPLE_KEY_TRACE_LOG_PREFIX)
        payload, _end = decoder.raw_decode(line[payload_start:].lstrip())
        if not isinstance(payload, dict):
            raise RuntimeError("Training sample trace payload must be a dictionary.")
        records.append(payload)
    return records


def _expected_trace_positions(
    *,
    boundary_iteration: int,
    compare_steps: int,
    sentinel_steps: int,
    grad_accum_iter: int,
) -> list[tuple[int, int]]:
    """Return every expected optimizer-iteration and microbatch position."""
    return [
        (iteration, microbatch_index)
        for iteration in range(boundary_iteration, boundary_iteration + compare_steps + sentinel_steps)
        for microbatch_index in range(grad_accum_iter)
    ]


def _is_nonnegative_int(value: Any) -> bool:
    """Return whether a JSON value is an integer count rather than a boolean."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_collate_counts(value: dict[str, Any], *, rank: int) -> None:
    """Require coherent raw, used, and dropped sample counts."""
    expected_keys = {"dropped", "raw", "used"}
    if set(value) != expected_keys or any(not _is_nonnegative_int(value[key]) for key in expected_keys):
        raise RuntimeError(f"Training trace has invalid collate counts on rank {rank}.")
    if value["raw"] != value["used"] + value["dropped"]:
        raise RuntimeError(f"Training trace has incoherent collate counts on rank {rank}.")


def _validate_consumed_cursors(value: list[Any], *, rank: int, expected_count: int) -> None:
    """Require one well-typed cursor for every raw sample occurrence."""
    if not value or len(value) != expected_count:
        raise RuntimeError(f"Training trace has incomplete consumed-sample cursors on rank {rank}.")
    for cursor_index, cursor in enumerate(value):
        if not isinstance(cursor, dict):
            raise RuntimeError(f"Training trace cursor {cursor_index} is not a dictionary on rank {rank}.")
        missing_fields = sorted(_REQUIRED_CURSOR_FIELDS.difference(cursor))
        if missing_fields:
            raise RuntimeError(
                f"Training trace cursor {cursor_index} is missing fields on rank {rank}: {missing_fields}."
            )
        unexpected_fields = sorted(set(cursor).difference(_REQUIRED_CURSOR_FIELDS))
        if unexpected_fields:
            raise RuntimeError(
                f"Training trace cursor {cursor_index} has unexpected fields on rank {rank}: {unexpected_fields}."
            )
        if any(not _is_nonnegative_int(cursor[field]) for field in _CURSOR_INTEGER_FIELDS):
            raise RuntimeError(f"Training trace cursor {cursor_index} has invalid integer fields on rank {rank}.")
        if cursor["rank"] != rank:
            raise RuntimeError(f"Training trace cursor {cursor_index} has a different rank identity on rank {rank}.")
        if not isinstance(cursor["stream_name"], str) or not cursor["stream_name"]:
            raise RuntimeError(f"Training trace cursor {cursor_index} has an invalid stream name on rank {rank}.")
        topology_fingerprint = cursor["topology_fingerprint"]
        if not isinstance(topology_fingerprint, str) or _SHA256_PATTERN.fullmatch(topology_fingerprint) is None:
            raise RuntimeError(
                f"Training trace cursor {cursor_index} has an invalid topology fingerprint on rank {rank}."
            )


def _validate_post_collate_metadata(record: dict[str, Any], *, rank: int) -> None:
    """Require the exact-content digest and its minimum structural work schema."""
    content_sha256 = record["post_collate_content_sha256"]
    if not isinstance(content_sha256, str) or _SHA256_PATTERN.fullmatch(content_sha256) is None:
        raise RuntimeError(f"Training trace has an invalid post-collate content digest on rank {rank}.")

    present_keys = record["post_collate_present_keys"]
    if (
        not all(isinstance(key, str) and key for key in present_keys)
        or present_keys != sorted(set(present_keys))
        or not _REQUIRED_POST_COLLATE_KEYS.issubset(present_keys)
    ):
        raise RuntimeError(f"Training trace has invalid post-collate present keys on rank {rank}.")

    work = record["post_collate_work"]
    missing_work_fields = sorted(_REQUIRED_POST_COLLATE_WORK_FIELDS.difference(work))
    if missing_work_fields:
        raise RuntimeError(f"Training trace post-collate work is missing fields on rank {rank}: {missing_work_fields}.")
    for field in ("coord_rows", "vision_patch_rows"):
        if not _is_nonnegative_int(work[field]):
            raise RuntimeError(f"Training trace post-collate work field {field!r} is invalid on rank {rank}.")
    for field in ("coords_shape", "feats_shape"):
        shape = work[field]
        if not isinstance(shape, list) or not shape or any(not _is_nonnegative_int(dimension) for dimension in shape):
            raise RuntimeError(f"Training trace post-collate work field {field!r} is invalid on rank {rank}.")
    if work["coords_shape"][0] != work["coord_rows"] or work["feats_shape"][0] != work["vision_patch_rows"]:
        raise RuntimeError(f"Training trace post-collate work shapes are incoherent on rank {rank}.")
    if work["coord_rows"] != work["vision_patch_rows"]:
        raise RuntimeError(f"Training trace coordinate and feature row counts differ on rank {rank}.")


def _validate_trace(
    records: list[dict[str, Any]],
    *,
    rank: int,
    boundary_iteration: int,
    compare_steps: int,
    sentinel_steps: int,
    grad_accum_iter: int,
) -> None:
    """Require complete finite trace coverage for one rank."""
    expected_positions = _expected_trace_positions(
        boundary_iteration=boundary_iteration,
        compare_steps=compare_steps,
        sentinel_steps=sentinel_steps,
        grad_accum_iter=grad_accum_iter,
    )
    for record in records:
        missing_fields = sorted(_REQUIRED_TRACE_FIELDS.difference(record))
        if missing_fields:
            raise RuntimeError(f"Training trace is missing required fields on rank {rank}: {missing_fields}.")
        if not _is_nonnegative_int(record["rank"]) or record["rank"] != rank:
            raise RuntimeError(f"Training trace rank identity differs for rank {rank}.")
        if not _is_nonnegative_int(record["iteration"]) or not _is_nonnegative_int(record["microbatch_index"]):
            raise RuntimeError(f"Training trace has invalid iteration metadata on rank {rank}.")
        loss = record.get("loss")
        if isinstance(loss, bool) or not isinstance(loss, int | float) or not math.isfinite(float(loss)):
            raise RuntimeError(f"Training trace has an invalid loss on rank {rank}.")
        if not isinstance(record.get("task_type"), str) or not record["task_type"]:
            raise RuntimeError(f"Training trace has an invalid task type on rank {rank}.")
        for field, expected_type in _TRACE_CONTAINER_TYPES.items():
            if not isinstance(record.get(field), expected_type):
                raise RuntimeError(
                    f"Training trace field {field!r} has invalid type on rank {rank}: "
                    f"expected={expected_type.__name__}."
                )
        collate_counts = record["collate_counts"]
        consumed_sample_cursors = record["consumed_sample_cursors"]
        _validate_collate_counts(collate_counts, rank=rank)
        _validate_consumed_cursors(consumed_sample_cursors, rank=rank, expected_count=collate_counts["raw"])
        _validate_post_collate_metadata(record, rank=rank)
    observed_positions = [(record["iteration"], record["microbatch_index"]) for record in records]
    if observed_positions != expected_positions:
        raise RuntimeError(f"Rank {rank} training trace positions differ from the required continuation window.")


def _require_positive_int(name: str, value: int) -> None:
    """Reject empty, boolean, or negative comparison dimensions."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive non-boolean integer.")


def _require_git_commit(environment_name: str) -> str:
    """Return one explicit full Git commit or fail closed."""
    value = os.environ.get(environment_name)
    if value is None or _GIT_COMMIT_PATTERN.fullmatch(value) is None:
        raise RuntimeError(f"{environment_name} must be an explicit full lowercase 40-hex Git commit.")
    return value


def _require_finalized_manifest_root() -> tuple[Path, Path]:
    """Return an explicit absolute manifest root and regular finalization marker."""
    raw_root = os.environ.get("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT")
    if not raw_root:
        raise RuntimeError("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT must be an explicit absolute path.")
    manifest_root = Path(raw_root).expanduser()
    if not manifest_root.is_absolute():
        raise RuntimeError("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT must be an explicit absolute path.")
    manifest_root = manifest_root.resolve()
    if not manifest_root.is_dir():
        raise RuntimeError("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT must name an existing directory.")
    finalized_path = manifest_root / "finalized.json"
    if not finalized_path.is_file() or finalized_path.is_symlink():
        raise RuntimeError("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT must contain a regular finalized.json.")
    return manifest_root, finalized_path


def verify_training_resume(
    *,
    artifact_root: Path,
    world_size: int,
    boundary_iteration: int,
    compare_steps: int,
    sentinel_steps: int,
    grad_accum_iter: int,
    output_path: Path,
    empirical_loss_max_abs: float | None = None,
    empirical_loss_median_abs: float | None = None,
    boundary_anchor_task_type: str | None = None,
) -> dict[str, Any]:
    """Require exact continuation metadata and the declared scalar-loss policy."""
    for name, value in (
        ("world_size", world_size),
        ("boundary_iteration", boundary_iteration),
        ("compare_steps", compare_steps),
        ("sentinel_steps", sentinel_steps),
        ("grad_accum_iter", grad_accum_iter),
    ):
        _require_positive_int(name, value)

    source_git_commit = _require_git_commit("TOKENIZER_SOURCE_GIT_COMMIT")
    verifier_git_commit = _require_git_commit("TOKENIZER_VERIFIER_GIT_COMMIT")
    manifest_root, finalized_path = _require_finalized_manifest_root()
    manifest_finalized_sha256 = _sha256_file(finalized_path)

    empirical_loss_enabled = empirical_loss_max_abs is not None or empirical_loss_median_abs is not None
    if boundary_anchor_task_type is not None and not empirical_loss_enabled:
        raise ValueError("A boundary anchor task type is valid only for empirical loss replay verification.")
    if empirical_loss_enabled:
        if empirical_loss_max_abs is None or empirical_loss_median_abs is None:
            raise ValueError("Empirical loss replay verification requires both maximum and median loss bounds.")
        for name, value in (
            ("empirical_loss_max_abs", empirical_loss_max_abs),
            ("empirical_loss_median_abs", empirical_loss_median_abs),
        ):
            if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite nonnegative number.")
            if value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number.")
        if not isinstance(boundary_anchor_task_type, str) or not boundary_anchor_task_type:
            raise ValueError("Empirical loss replay verification requires a nonempty boundary anchor task type.")

    rank_results: list[dict[str, Any]] = []
    absolute_loss_deltas: list[float] = []
    exact_loss_records = 0
    for rank in range(world_size):
        reference_text = _read_private_log(artifact_root / f"reference_rank_{rank}.log")
        resumed_text = _read_private_log(artifact_root / f"resumed_rank_{rank}.log")
        reference_records = _parse_trace_records(reference_text)
        resumed_records = _parse_trace_records(resumed_text)
        for records in (reference_records, resumed_records):
            _validate_trace(
                records,
                rank=rank,
                boundary_iteration=boundary_iteration,
                compare_steps=compare_steps,
                sentinel_steps=sentinel_steps,
                grad_accum_iter=grad_accum_iter,
            )
        if boundary_anchor_task_type is not None:
            for arm_name, records in (("reference", reference_records), ("resumed", resumed_records)):
                if records[0]["task_type"] != boundary_anchor_task_type:
                    raise RuntimeError(
                        "S4 empirical loss replay boundary task differs from its declared deterministic anchor: "
                        f"rank={rank}, arm={arm_name}, observed={records[0]['task_type']!r}, "
                        f"expected={boundary_anchor_task_type!r}."
                    )
        rank_exact_loss_records = 0
        for record_index, (reference, resumed) in enumerate(zip(reference_records, resumed_records, strict=True)):
            differing_fields = sorted(
                key
                for key in set(reference) | set(resumed)
                if key not in reference
                or key not in resumed
                or _canonical_json_bytes(reference[key]) != _canonical_json_bytes(resumed[key])
            )
            if not differing_fields:
                rank_exact_loss_records += 1
                absolute_loss_deltas.append(0.0)
                continue
            if not empirical_loss_enabled or differing_fields != ["loss"]:
                raise RuntimeError(
                    f"S4 training resume differs at rank={rank}, record={record_index}, fields={differing_fields}."
                )
            if record_index == 0:
                raise RuntimeError(f"S4 empirical loss replay must retain an exact boundary loss on rank={rank}.")
            absolute_loss_deltas.append(abs(float(reference["loss"]) - float(resumed["loss"])))

        exact_loss_records += rank_exact_loss_records
        reference_trace_sha256 = _sha256_json(reference_records)
        resumed_trace_sha256 = _sha256_json(resumed_records)
        rank_results.append(
            {
                "rank": rank,
                "records": len(reference_records),
                "exact_loss_records": rank_exact_loss_records,
                "trace_sha256": reference_trace_sha256,
                "reference_trace_sha256": reference_trace_sha256,
                "resumed_trace_sha256": resumed_trace_sha256,
            }
        )

    if empirical_loss_enabled:
        assert empirical_loss_max_abs is not None
        assert empirical_loss_median_abs is not None
        maximum_absolute_loss_delta = max(absolute_loss_deltas, default=0.0)
        median_absolute_loss_delta = statistics.median(absolute_loss_deltas) if absolute_loss_deltas else 0.0
        if maximum_absolute_loss_delta > empirical_loss_max_abs:
            raise RuntimeError(
                "S4 empirical loss replay maximum absolute delta exceeds its bound: "
                f"observed={maximum_absolute_loss_delta}, limit={empirical_loss_max_abs}."
            )
        if median_absolute_loss_delta > empirical_loss_median_abs:
            raise RuntimeError(
                "S4 empirical loss replay median absolute delta exceeds its bound: "
                f"observed={median_absolute_loss_delta}, limit={empirical_loss_median_abs}."
            )
        loss_comparison = {
            "mode": "bounded_empirical_loss_replay",
            "boundary_anchor_task_type": boundary_anchor_task_type,
            "exact_records": exact_loss_records,
            "mismatched_records": len(absolute_loss_deltas) - exact_loss_records,
            "maximum_absolute_delta": maximum_absolute_loss_delta,
            "maximum_absolute_delta_limit": empirical_loss_max_abs,
            "median_absolute_delta": median_absolute_loss_delta,
            "median_absolute_delta_limit": empirical_loss_median_abs,
        }
    else:
        loss_comparison = {
            "mode": "exact_trace_replay",
            "exact_records": exact_loss_records,
            "mismatched_records": 0,
            "maximum_absolute_delta": 0.0,
            "median_absolute_delta": 0.0,
        }

    rank0_resume_log = _read_private_log(artifact_root / "resumed_rank_0.log")
    loaded_pattern = re.compile(
        rf"Loaded checkpoint from .*iter_{boundary_iteration:09}.* in iteration {boundary_iteration}(?:\D|$)"
    )
    if loaded_pattern.search(rank0_resume_log) is None:
        raise RuntimeError(f"Rank zero did not prove a DCP resume from iteration {boundary_iteration}.")
    if not finalized_path.is_file() or finalized_path.is_symlink():
        raise RuntimeError("Object-identity finalization marker changed while verifying training resume.")
    if _sha256_file(finalized_path) != manifest_finalized_sha256:
        raise RuntimeError("Object-identity finalization marker changed while verifying training resume.")

    payload = {
        "schema_version": _SCHEMA_VERSION,
        "status": "passed",
        "world_size": world_size,
        "boundary_iteration": boundary_iteration,
        "compare_steps": compare_steps,
        "sentinel_steps": sentinel_steps,
        "grad_accum_iter": grad_accum_iter,
        "source_git_commit": source_git_commit,
        "verifier_git_commit": verifier_git_commit,
        "manifest_root_sha256": hashlib.sha256(str(manifest_root).encode()).hexdigest(),
        "manifest_finalized_sha256": manifest_finalized_sha256,
        "loss_comparison": loss_comparison,
        "rank_results": rank_results,
    }
    output_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(output_path.parent, 0o700)
    temporary_path = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    descriptor = os.open(temporary_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(_canonical_json_bytes(payload))
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, output_path)
        os.chmod(output_path, 0o600)
    finally:
        temporary_path.unlink(missing_ok=True)
    return payload


def _parse_args() -> argparse.Namespace:
    """Parse the bounded training-resume verifier CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--boundary-iteration", type=int, required=True)
    parser.add_argument("--compare-steps", type=int, required=True)
    parser.add_argument("--sentinel-steps", type=int, required=True)
    parser.add_argument("--grad-accum-iter", type=int, required=True)
    parser.add_argument("--empirical-loss-max-abs", type=float, default=None)
    parser.add_argument("--empirical-loss-median-abs", type=float, default=None)
    parser.add_argument("--boundary-anchor-task-type", default=None)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Verify the training continuation and emit only privacy-safe evidence."""
    args = _parse_args()
    payload = verify_training_resume(
        artifact_root=args.artifact_root,
        world_size=args.world_size,
        boundary_iteration=args.boundary_iteration,
        compare_steps=args.compare_steps,
        sentinel_steps=args.sentinel_steps,
        grad_accum_iter=args.grad_accum_iter,
        output_path=args.output,
        empirical_loss_max_abs=args.empirical_loss_max_abs,
        empirical_loss_median_abs=args.empirical_loss_median_abs,
        boundary_anchor_task_type=args.boundary_anchor_task_type,
    )
    print(json.dumps(payload, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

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

"""Verify exact S4 post-collate replay across two distributed processes."""

from __future__ import annotations  # noqa: I001

import argparse
import hashlib
import json
import os
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch.distributed as dist

from cosmos_framework.configs.base.config import load_config
from cosmos_framework.configs.core import instantiate
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.launch import process as misc
from cosmos_framework.runtime.launch.context_managers import data_loader_init, distributed_init
from cosmos_framework.callbacks.tokenizer.uniae.dataloader_state import (
    DataLoaderStateCallback,
    _post_collate_fingerprint,
)

_ARTIFACT_VERSION = 1
_EXPORT_MODE = "export"
_RESUME_MODE = "resume"


def _canonical_json_bytes(value: Any) -> bytes:
    """Serialize one validated privacy-safe payload deterministically."""
    return json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()


def _sha256_json(value: Any) -> str:
    """Return a canonical JSON digest without retaining raw sample identity."""
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _require_positive_int(value: int, *, name: str) -> int:
    """Validate one non-boolean positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _shutdown_dataloader_tree(dataloader: Any) -> None:
    """Synchronously stop all nested persistent workers."""
    child_dataloaders = getattr(dataloader, "dataloaders", None)
    if isinstance(child_dataloaders, Mapping):
        for child_dataloader in child_dataloaders.values():
            _shutdown_dataloader_tree(child_dataloader)
    reset = getattr(dataloader, "reset", None)
    if callable(reset):
        reset()


def _write_private_json(path: Path, payload: Any) -> None:
    """Atomically write one rank artifact with private permissions."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    descriptor = os.open(temporary_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(_canonical_json_bytes(payload))
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, path)
        os.chmod(path, 0o600)
    finally:
        temporary_path.unlink(missing_ok=True)


def _read_private_json(path: Path) -> dict[str, Any]:
    """Read one private rank artifact and require a dictionary payload."""
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"Exact-resume artifact is not a regular file: {path}.")
    if path.stat().st_mode & 0o077:
        raise RuntimeError(f"Exact-resume artifact must be private (0600): {path}.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Exact-resume artifact must contain a dictionary: {path}.")
    return payload


def _task_type(batch: Mapping[str, Any]) -> str:
    """Return the resolved task label used by the training callback."""
    value = batch.get("task_type")
    if isinstance(value, list | tuple):
        return str(value[0]) if value else ""
    return "" if value is None else str(value)


def _trace_record(callback: DataLoaderStateCallback, batch: dict[str, Any]) -> dict[str, Any]:
    """Build one privacy-safe exact post-collate replay record."""
    task_type = _task_type(batch)
    content_sha256, present_keys, work = _post_collate_fingerprint(batch, task_type=task_type)
    packed_identity = {
        "packed_sample_keys": batch.get("packed_sample_keys", []),
        "packed_source_urls": batch.get("packed_source_urls", []),
    }
    consumed_cursors = callback._trace_consumed_sample_cursors(batch)  # noqa: SLF001 - shared acceptance schema.
    return {
        "consumed_sample_cursors_sha256": _sha256_json(consumed_cursors),
        "packed_identity_sha256": _sha256_json(packed_identity),
        "post_collate_content_sha256": content_sha256,
        "post_collate_present_keys": present_keys,
        "post_collate_work": work,
        "task_type": task_type,
    }


def _track_batch(callback: DataLoaderStateCallback, batch: dict[str, Any], microstep: int) -> None:
    """Advance the real callback cursor state without executing the model."""
    callback._track_batch_state(batch, iteration=microstep)  # noqa: SLF001 - loader-only checkpoint gate.


def _instantiate_components(config: Any) -> tuple[Any, DataLoaderStateCallback]:
    """Instantiate the production loader and its exact-state callback."""
    callback = instantiate(config.trainer.callbacks.dataloader_state)
    if not isinstance(callback, DataLoaderStateCallback):
        raise TypeError("S4 exact replay requires DataLoaderStateCallback.")
    # Trainer normally attaches its config before invoking the callback. This
    # loader-only gate needs the state machine, not interval-based cursor logs.
    callback.verbose = False
    with data_loader_init():
        dataloader = instantiate(config.dataloader_train)
    return dataloader, callback


def _rank_artifact_path(root: Path, rank: int) -> Path:
    """Return one canonical rank artifact path."""
    return root / f"rank_{rank:05d}.json"


def _validate_loaded_artifact(
    payload: dict[str, Any],
    *,
    rank: int,
    world_size: int,
    boundary_microsteps: int,
    compare_microsteps: int,
) -> None:
    """Reject replay artifacts from a different topology or work boundary."""
    expected_scalars = {
        "artifact_version": _ARTIFACT_VERSION,
        "boundary_microsteps": boundary_microsteps,
        "compare_microsteps": compare_microsteps,
        "rank": rank,
        "world_size": world_size,
    }
    mismatched = [key for key, value in expected_scalars.items() if payload.get(key) != value]
    if mismatched:
        raise RuntimeError(f"Exact-resume artifact metadata mismatch for fields: {mismatched}.")
    reference_records = payload.get("reference_records")
    if not isinstance(reference_records, list) or len(reference_records) != compare_microsteps:
        raise RuntimeError("Exact-resume artifact has an invalid reference record count.")
    if not isinstance(payload.get("dataloader_state"), dict):
        raise RuntimeError("Exact-resume artifact is missing its dataloader checkpoint component.")


def _run_export(
    config: Any,
    *,
    artifact_root: Path,
    boundary_microsteps: int,
    compare_microsteps: int,
) -> dict[str, Any]:
    """Capture a checkpoint boundary and the uninterrupted reference suffix."""
    rank = dist.get_rank()
    dataloader, callback = _instantiate_components(config)
    callback.on_train_start(None, iteration=0)
    dataloader_iterator = iter(dataloader)
    try:
        for microstep in range(boundary_microsteps):
            batch = next(dataloader_iterator)
            _track_batch(callback, batch, microstep)
            del batch

        callback.on_save_checkpoint_start(None, iteration=boundary_microsteps)
        dataloader_state = callback.state_dict()
        reference_records: list[dict[str, Any]] = []
        task_counts: Counter[str] = Counter()
        for compare_index in range(compare_microsteps):
            microstep = boundary_microsteps + compare_index
            batch = next(dataloader_iterator)
            record = _trace_record(callback, batch)
            reference_records.append(record)
            task_counts[record["task_type"]] += 1
            _track_batch(callback, batch, microstep)
            del batch
    finally:
        _shutdown_dataloader_tree(dataloader)

    payload = {
        "artifact_version": _ARTIFACT_VERSION,
        "boundary_microsteps": boundary_microsteps,
        "compare_microsteps": compare_microsteps,
        "dataloader_state": dataloader_state,
        "rank": rank,
        "reference_records": reference_records,
        "reference_records_sha256": _sha256_json(reference_records),
        "task_counts": dict(sorted(task_counts.items())),
        "world_size": dist.get_world_size(),
    }
    _write_private_json(_rank_artifact_path(artifact_root, rank), payload)
    return {
        "rank": rank,
        "reference_records_sha256": payload["reference_records_sha256"],
        "task_counts": payload["task_counts"],
    }


def _run_resume(
    config: Any,
    *,
    artifact_root: Path,
    boundary_microsteps: int,
    compare_microsteps: int,
) -> dict[str, Any]:
    """Restore a fresh loader process and require an exact reference suffix."""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    payload = _read_private_json(_rank_artifact_path(artifact_root, rank))
    _validate_loaded_artifact(
        payload,
        rank=rank,
        world_size=world_size,
        boundary_microsteps=boundary_microsteps,
        compare_microsteps=compare_microsteps,
    )
    reference_records = payload["reference_records"]
    dataloader, callback = _instantiate_components(config)
    callback.load_state_dict(payload["dataloader_state"])
    set_start_iteration = getattr(dataloader, "set_start_iteration", None)
    if not callable(set_start_iteration):
        raise TypeError("S4 exact replay loader must implement set_start_iteration().")
    set_start_iteration(boundary_microsteps)
    callback.on_train_start(None, iteration=boundary_microsteps)
    dataloader_iterator = iter(dataloader)
    replay_records: list[dict[str, Any]] = []
    try:
        for compare_index in range(compare_microsteps):
            microstep = boundary_microsteps + compare_index
            batch = next(dataloader_iterator)
            record = _trace_record(callback, batch)
            replay_records.append(record)
            expected = reference_records[compare_index]
            if record != expected:
                all_fields = set(record) | set(expected)
                differing_fields = sorted(key for key in all_fields if record.get(key) != expected.get(key))
                raise RuntimeError(
                    "S4 exact resume post-collate mismatch at "
                    f"rank={rank}, compare_index={compare_index}, fields={differing_fields}."
                )
            _track_batch(callback, batch, microstep)
            del batch
    finally:
        _shutdown_dataloader_tree(dataloader)

    replay_digest = _sha256_json(replay_records)
    if replay_digest != payload["reference_records_sha256"]:
        raise RuntimeError(f"S4 exact resume aggregate digest mismatch on rank {rank}.")
    return {
        "rank": rank,
        "reference_records_sha256": payload["reference_records_sha256"],
        "replay_records_sha256": replay_digest,
        "task_counts": payload["task_counts"],
    }


def _parse_args() -> argparse.Namespace:
    """Parse the strict two-process replay CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=(_EXPORT_MODE, _RESUME_MODE), required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--boundary-microsteps", type=int, default=40)
    parser.add_argument("--compare-microsteps", type=int, default=20)
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> None:
    """Run one side of the exact four-node resume gate."""
    args = _parse_args()
    boundary_microsteps = _require_positive_int(args.boundary_microsteps, name="boundary_microsteps")
    compare_microsteps = _require_positive_int(args.compare_microsteps, name="compare_microsteps")
    artifact_root = args.artifact_root.expanduser().resolve()
    if not artifact_root.is_absolute():
        raise ValueError("artifact_root must resolve to an absolute path.")

    config = load_config(args.config, args.opts, enable_one_logger=False)
    with distributed_init():
        distributed.init()
    try:
        misc.set_random_seed(seed=config.trainer.seed, by_rank=True)
        if args.mode == _EXPORT_MODE:
            local_result = _run_export(
                config,
                artifact_root=artifact_root,
                boundary_microsteps=boundary_microsteps,
                compare_microsteps=compare_microsteps,
            )
        else:
            local_result = _run_resume(
                config,
                artifact_root=artifact_root,
                boundary_microsteps=boundary_microsteps,
                compare_microsteps=compare_microsteps,
            )
        gathered_results: list[dict[str, Any] | None] = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered_results, local_result)
        if distributed.is_rank0():
            print(
                json.dumps(
                    {
                        "artifact_root_sha256": hashlib.sha256(str(artifact_root).encode()).hexdigest(),
                        "boundary_microsteps": boundary_microsteps,
                        "compare_microsteps": compare_microsteps,
                        "mode": args.mode,
                        "rank_results": gathered_results,
                        "status": "passed",
                        "world_size": dist.get_world_size(),
                    },
                    allow_nan=False,
                    sort_keys=True,
                ),
                flush=True,
            )
        dist.barrier()
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

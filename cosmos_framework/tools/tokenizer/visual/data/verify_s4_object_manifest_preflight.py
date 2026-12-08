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

"""Verify a CPU-produced S4 object-manifest preflight before GPU training."""

from __future__ import annotations

import argparse
import json
import os
import stat
from pathlib import Path
from typing import Any

from cosmos_framework.configs.base.config import load_config
from cosmos_framework.data.tokenizer.visual.object_identity import (
    OBJECT_IDENTITY_MANIFEST_ROOT_ENV,
    ObjectIdentitySnapshot,
    PinnedObjectIdentityManifest,
)
from cosmos_framework.tools.tokenizer.visual.data.finalize_s4_object_manifest import (
    S4_MANIFEST_PREFLIGHT_CONFIG_SHA256_ENV,
    S4_MANIFEST_PREFLIGHT_RECEIPT_FILENAME,
    S4_MANIFEST_PREFLIGHT_RECEIPT_FORMAT,
    S4_MANIFEST_PREFLIGHT_SOURCE_COMMIT_ENV,
    expected_s4_task_schedule,
    s4_manifest_config_sha256,
    verify_staged_source_provenance,
)

S4_MANIFEST_PREFLIGHT_JOB_ID_ENV = "TOKENIZER_S4_MANIFEST_PREFLIGHT_JOB_ID"
_MAX_RECEIPT_BYTES = 1 << 20
_LOWER_HEX = frozenset("0123456789abcdef")
_RECEIPT_FIELDS = {
    "config",
    "config_sha256",
    "expected_nodes",
    "expected_task_counts",
    "expected_tasks_per_node",
    "format",
    "lookahead_microsteps",
    "manifest_id",
    "microsteps",
    "rank_task_counts",
    "slurm_job_id",
    "snapshot",
    "source_git_commit",
    "task_pattern",
    "total_microsteps",
    "world_size",
}


def _require_positive_int(value: object, *, field_name: str) -> int:
    """Return one strict positive integer without scalar coercion."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RuntimeError(f"S4 manifest preflight {field_name} must be a positive integer, got {value!r}.")
    return value


def _require_environment_positive_int(name: str) -> int:
    """Return one canonical positive integer environment value."""
    value = os.environ.get(name, "")
    if not value.isascii() or not value.isdigit() or value.startswith("0"):
        raise RuntimeError(f"{name} must contain a canonical positive integer, got {value!r}.")
    return _require_positive_int(int(value), field_name=name)


def _require_environment_lower_hex(name: str, *, length: int) -> str:
    """Return one strict lowercase hexadecimal provenance value."""
    value = os.environ.get(name, "")
    if len(value) != length or any(character not in _LOWER_HEX for character in value):
        raise RuntimeError(f"{name} must contain exactly {length} lowercase hexadecimal characters.")
    return value


def _read_receipt(manifest_root: Path) -> dict[str, Any]:
    """Read one bounded private receipt without following a symlink."""
    receipt_path = manifest_root / S4_MANIFEST_PREFLIGHT_RECEIPT_FILENAME
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise RuntimeError(f"S4 manifest preflight receipt is missing or invalid: {receipt_path}")
    receipt_stat = receipt_path.stat()
    if not stat.S_ISREG(receipt_stat.st_mode) or stat.S_IMODE(receipt_stat.st_mode) & 0o077:
        raise RuntimeError(f"S4 manifest preflight receipt must be a private regular file: {receipt_path}")
    if receipt_stat.st_size < 2 or receipt_stat.st_size > _MAX_RECEIPT_BYTES:
        raise RuntimeError(f"S4 manifest preflight receipt has an invalid size: {receipt_path}")
    with receipt_path.open("rb") as file:
        serialized = file.read(_MAX_RECEIPT_BYTES + 1)
    if len(serialized) > _MAX_RECEIPT_BYTES:
        raise RuntimeError(f"S4 manifest preflight receipt exceeds the size limit: {receipt_path}")
    try:
        payload = json.loads(serialized)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"S4 manifest preflight receipt is not valid JSON: {receipt_path}") from error
    if not isinstance(payload, dict) or set(payload) != _RECEIPT_FIELDS:
        raise RuntimeError("S4 manifest preflight receipt has unexpected fields.")
    return payload


def _validate_rank_task_counts(
    value: object,
    *,
    world_size: int,
    total_microsteps: int,
    expected_task_counts: dict[str, int],
) -> None:
    """Validate the privacy-safe per-rank schedule summary schema."""
    if not isinstance(value, list) or len(value) != world_size:
        raise RuntimeError("S4 manifest preflight receipt rank_task_counts has the wrong world size.")
    for rank_counts in value:
        if not isinstance(rank_counts, dict) or any(
            not isinstance(task_name, str)
            or isinstance(task_count, bool)
            or not isinstance(task_count, int)
            or task_count < 0
            for task_name, task_count in rank_counts.items()
        ):
            raise RuntimeError("S4 manifest preflight receipt contains invalid rank task counts.")
        if sum(rank_counts.values()) != total_microsteps:
            raise RuntimeError("S4 manifest preflight receipt rank task counts do not cover the exact prefix.")
        if rank_counts != expected_task_counts:
            raise RuntimeError("S4 manifest preflight receipt rank task mix does not match the staged config.")
    if any(rank_counts != value[0] for rank_counts in value[1:]):
        raise RuntimeError("S4 manifest preflight receipt ranks consumed different task schedules.")


def verify_preflight_receipt(
    *,
    manifest_root: str,
    config: str,
    microsteps: int,
    lookahead_microsteps: int,
    expected_world_size: int,
    expected_nodes: int,
    expected_tasks_per_node: int,
) -> ObjectIdentitySnapshot:
    """Fail closed unless the CPU receipt, manifest, provenance, and GPU topology agree."""
    root = Path(manifest_root)
    if not root.is_absolute():
        raise RuntimeError(f"S4 manifest preflight root must be absolute, got {manifest_root!r}.")
    payload = _read_receipt(root)
    if payload.get("format") != S4_MANIFEST_PREFLIGHT_RECEIPT_FORMAT:
        raise RuntimeError("Unsupported S4 manifest preflight receipt format.")

    actual_nodes = _require_environment_positive_int("SLURM_NNODES")
    actual_tasks_per_node = _require_environment_positive_int("SLURM_NTASKS_PER_NODE")
    actual_world_size = _require_environment_positive_int("WORLD_SIZE")
    if (actual_nodes, actual_tasks_per_node, actual_world_size) != (
        expected_nodes,
        expected_tasks_per_node,
        expected_world_size,
    ) or expected_nodes * expected_tasks_per_node != expected_world_size:
        raise RuntimeError(
            "S4 GPU sequence topology does not match its preflight contract: "
            f"expected=({expected_nodes}, {expected_tasks_per_node}, {expected_world_size}), "
            f"actual=({actual_nodes}, {actual_tasks_per_node}, {actual_world_size})."
        )

    source_commit = _require_environment_lower_hex(S4_MANIFEST_PREFLIGHT_SOURCE_COMMIT_ENV, length=40)
    verify_staged_source_provenance(expected_commit=source_commit)
    config_sha256 = _require_environment_lower_hex(S4_MANIFEST_PREFLIGHT_CONFIG_SHA256_ENV, length=64)
    preflight_job_id = str(_require_environment_positive_int(S4_MANIFEST_PREFLIGHT_JOB_ID_ENV))
    expected_scalars = {
        "config": config,
        "config_sha256": config_sha256,
        "expected_nodes": expected_nodes,
        "expected_tasks_per_node": expected_tasks_per_node,
        "lookahead_microsteps": lookahead_microsteps,
        "microsteps": microsteps,
        "slurm_job_id": preflight_job_id,
        "source_git_commit": source_commit,
        "total_microsteps": microsteps + lookahead_microsteps,
        "world_size": expected_world_size,
    }
    for field_name, expected_value in expected_scalars.items():
        if payload.get(field_name) != expected_value:
            raise RuntimeError(
                f"S4 manifest preflight receipt {field_name} mismatch: "
                f"expected={expected_value!r}, actual={payload.get(field_name)!r}."
            )
    staged_config = load_config(config, [], enable_one_logger=False)
    staged_config_sha256 = s4_manifest_config_sha256(
        config_path=config,
        dataloader_train=staged_config.dataloader_train,
        seed=staged_config.trainer.seed,
    )
    if staged_config_sha256 != config_sha256:
        raise RuntimeError(
            "S4 staged manifest configuration digest mismatch: "
            f"expected={config_sha256}, actual={staged_config_sha256}."
        )
    expected_task_pattern, expected_task_counts = expected_s4_task_schedule(
        staged_config.dataloader_train,
        total_microsteps=microsteps + lookahead_microsteps,
    )
    if payload.get("task_pattern") != list(expected_task_pattern):
        raise RuntimeError("S4 manifest preflight receipt task pattern does not match the staged config.")
    if payload.get("expected_task_counts") != expected_task_counts:
        raise RuntimeError("S4 manifest preflight receipt task mix does not match the staged config.")
    _validate_rank_task_counts(
        payload.get("rank_task_counts"),
        world_size=expected_world_size,
        total_microsteps=microsteps + lookahead_microsteps,
        expected_task_counts=expected_task_counts,
    )

    manifest = PinnedObjectIdentityManifest(root)
    if payload.get("manifest_id") != manifest.manifest_id:
        raise RuntimeError("S4 manifest preflight receipt belongs to a different manifest.")
    receipt_snapshot = ObjectIdentitySnapshot.from_dict(payload.get("snapshot"))
    finalized_snapshot = manifest.validate_finalized()
    if finalized_snapshot != receipt_snapshot:
        raise RuntimeError("S4 manifest preflight receipt snapshot does not match the finalized manifest.")
    return finalized_snapshot


def _parse_args() -> argparse.Namespace:
    """Parse one strict GPU-side receipt validation command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--microsteps", type=int, required=True)
    parser.add_argument("--lookahead-microsteps", type=int, required=True)
    parser.add_argument("--expected-world-size", type=int, required=True)
    parser.add_argument("--expected-nodes", type=int, required=True)
    parser.add_argument("--expected-tasks-per-node", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    """Validate the CPU preflight receipt and emit its privacy-safe snapshot."""
    args = _parse_args()
    manifest_root = os.environ.get(OBJECT_IDENTITY_MANIFEST_ROOT_ENV, "")
    if not manifest_root:
        raise RuntimeError(f"{OBJECT_IDENTITY_MANIFEST_ROOT_ENV} must be configured before receipt validation.")
    for field_name in (
        "microsteps",
        "lookahead_microsteps",
        "expected_world_size",
        "expected_nodes",
        "expected_tasks_per_node",
    ):
        value = getattr(args, field_name)
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < (0 if field_name == "lookahead_microsteps" else 1)
        ):
            raise ValueError(f"--{field_name.replace('_', '-')} has an invalid value: {value!r}.")
    snapshot = verify_preflight_receipt(
        manifest_root=manifest_root,
        config=args.config,
        microsteps=args.microsteps,
        lookahead_microsteps=args.lookahead_microsteps,
        expected_world_size=args.expected_world_size,
        expected_nodes=args.expected_nodes,
        expected_tasks_per_node=args.expected_tasks_per_node,
    )
    print(
        json.dumps(
            {
                "manifest_root": manifest_root,
                "preflight_job_id": os.environ[S4_MANIFEST_PREFLIGHT_JOB_ID_ENV],
                "snapshot": snapshot.to_dict(),
            },
            allow_nan=False,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

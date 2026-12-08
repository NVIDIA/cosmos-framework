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

"""Populate and finalize one shared object-version manifest with the S4 loader."""

from __future__ import annotations  # noqa: I001

import argparse
import hashlib
import json
import os
import random
import tempfile
from collections import Counter
from collections.abc import Mapping
from contextlib import nullcontext
from datetime import timedelta
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from cosmos_framework.configs.base.config import load_config
from cosmos_framework.configs.core import instantiate
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.launch.context_managers import data_loader_init, distributed_init
from cosmos_framework.data.tokenizer.visual.object_identity import (
    OBJECT_IDENTITY_MANIFEST_ROOT_ENV,
    ObjectIdentitySnapshot,
    PinnedObjectIdentityManifest,
)

S4_MANIFEST_PREFLIGHT_RECEIPT_FILENAME = "s4_manifest_preflight.json"
S4_MANIFEST_PREFLIGHT_CONFIG_SHA256_ENV = "TOKENIZER_S4_MANIFEST_CONFIG_SHA256"
S4_MANIFEST_PREFLIGHT_SOURCE_COMMIT_ENV = "TOKENIZER_SOURCE_GIT_COMMIT"
S4_MANIFEST_PREFLIGHT_RECEIPT_FORMAT = "tokenizer-s4-manifest-preflight-v1"
_LOWER_HEX = frozenset("0123456789abcdef")


def _canonical_config_value(value: Any) -> Any:
    """Return a deterministic JSON value for staged configuration hashing."""
    if OmegaConf.is_config(value):
        return _canonical_config_value(OmegaConf.to_container(value, resolve=True))
    if isinstance(value, Mapping):
        return {
            str(key): _canonical_config_value(item)
            for key, item in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, list | tuple):
        return [_canonical_config_value(item) for item in value]
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Enum):
        return {
            "enum": f"{type(value).__module__}.{type(value).__qualname__}",
            "name": value.name,
        }
    if isinstance(value, type) or callable(value):
        module_name = getattr(value, "__module__", None)
        qualified_name = getattr(value, "__qualname__", None)
        if not isinstance(module_name, str) or not isinstance(qualified_name, str):
            raise TypeError("Callable config values require stable module and qualified names.")
        return {"callable": f"{module_name}.{qualified_name}"}
    value_text = str(value)
    if value_text.startswith("torch.") or value_text == "<factory>":
        return {
            "object_type": f"{type(value).__module__}.{type(value).__qualname__}",
            "value": value_text,
        }
    raise TypeError(f"Unsupported value type in manifest configuration digest: {type(value).__name__}.")


def s4_manifest_config_sha256(*, config_path: str, dataloader_train: Any, seed: int) -> str:
    """Hash the staged data configuration and seed defining the preflight prefix."""
    canonical = _canonical_config_value(
        {
            "config": config_path,
            "dataloader_train": dataloader_train,
            "seed": seed,
        }
    )
    serialized = json.dumps(canonical, allow_nan=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def expected_s4_task_schedule(
    dataloader_train: Any, *, total_microsteps: int
) -> tuple[tuple[str, ...], dict[str, int]]:
    """Derive the exact preflight pattern and its complete-prefix counts."""
    if not isinstance(dataloader_train, Mapping):
        raise RuntimeError("S4 manifest preflight dataloader_train must be a mapping.")
    dataloader_cfg = dataloader_train.get("dataloader_cfg")
    if dataloader_cfg is None:
        # Synthetic and direct PatternDataLoader configs may already expose
        # the pattern at this level. Production LazyCall configs wrap it in
        # ``dataloader_cfg`` after ``load_config``.
        pattern = dataloader_train.get("pattern")
    else:
        if not isinstance(dataloader_cfg, Mapping):
            raise RuntimeError("S4 manifest preflight dataloader_cfg must be a mapping.")
        pattern = dataloader_cfg.get("pattern")
    if OmegaConf.is_list(pattern):
        pattern = OmegaConf.to_container(pattern, resolve=True)
    if not isinstance(pattern, list | tuple) or not pattern:
        raise RuntimeError("S4 manifest preflight requires a nonempty explicit task pattern.")
    task_pattern = tuple(pattern)
    if any(not isinstance(task_type, str) or not task_type for task_type in task_pattern):
        raise RuntimeError("S4 manifest preflight task pattern must contain nonempty strings.")
    if total_microsteps < 1:
        raise RuntimeError(f"S4 manifest preflight total microsteps must be positive, got {total_microsteps}.")
    if total_microsteps < len(task_pattern):
        # A production curriculum can materialize the complete run rather than
        # one short repeated cycle. Preflight only the requested deterministic
        # prefix and keep its receipt bounded instead of serializing the unused
        # remainder of a potentially 200k-entry schedule.
        prefix = task_pattern[:total_microsteps]
        return prefix, dict(sorted(Counter(prefix).items()))
    if total_microsteps % len(task_pattern) != 0:
        raise RuntimeError(
            "S4 manifest preflight total microsteps must contain complete production task cycles: "
            f"total={total_microsteps}, cycle={len(task_pattern)}."
        )
    repeats = total_microsteps // len(task_pattern)
    task_counts = Counter(task_pattern)
    return task_pattern, {task_type: count * repeats for task_type, count in sorted(task_counts.items())}


def verify_staged_source_provenance(*, expected_commit: str) -> None:
    """Verify the launcher's staged source commit inside a worker."""
    commit_path = Path("git_commit.txt")
    if commit_path.is_symlink() or not commit_path.is_file() or commit_path.stat().st_size > 128:
        raise RuntimeError("S4 staged source commit file is missing or invalid.")
    actual_commit = commit_path.read_text(encoding="utf-8").strip()
    if actual_commit != expected_commit:
        raise RuntimeError(f"S4 staged source commit mismatch: expected={expected_commit!r}, actual={actual_commit!r}.")


def _require_environment_lower_hex(name: str, *, length: int) -> str:
    """Return one strict lowercase hexadecimal provenance value."""
    value = os.environ.get(name, "")
    if len(value) != length or any(character not in _LOWER_HEX for character in value):
        raise RuntimeError(f"{name} must contain exactly {length} lowercase hexadecimal characters.")
    return value


def _require_environment_positive_int(name: str) -> int:
    """Return one strict positive integer from the process environment."""
    value = os.environ.get(name, "")
    if not value.isascii() or not value.isdigit() or value.startswith("0"):
        raise RuntimeError(f"{name} must contain a canonical positive integer, got {value!r}.")
    parsed = int(value)
    if parsed < 1:
        raise RuntimeError(f"{name} must be positive, got {parsed}.")
    return parsed


def _seed_cpu_loader(seed: int) -> None:
    """Seed only CPU RNGs without initializing a CUDA context."""
    rank_seed = seed + dist.get_rank()
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.default_generator.manual_seed(rank_seed)


def _validate_slurm_topology(*, expected_nodes: int, expected_tasks_per_node: int) -> str:
    """Require the exact CPU preflight topology and return its Slurm job ID."""
    actual_nodes = _require_environment_positive_int("SLURM_NNODES")
    actual_tasks_per_node = _require_environment_positive_int("SLURM_NTASKS_PER_NODE")
    actual_world_size = _require_environment_positive_int("WORLD_SIZE")
    expected_world_size = expected_nodes * expected_tasks_per_node
    if (actual_nodes, actual_tasks_per_node, actual_world_size) != (
        expected_nodes,
        expected_tasks_per_node,
        expected_world_size,
    ):
        raise RuntimeError(
            "S4 manifest preflight Slurm topology mismatch: "
            f"expected=({expected_nodes}, {expected_tasks_per_node}, {expected_world_size}), "
            f"actual=({actual_nodes}, {actual_tasks_per_node}, {actual_world_size})."
        )
    return str(_require_environment_positive_int("SLURM_JOB_ID"))


def _initialize_cpu_process_group() -> None:
    """Initialize an env-bound Gloo group without touching the CUDA runtime."""
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU-only S4 manifest preflight found an initialized CUDA context before Gloo setup.")
    timeout_text = os.environ.get("TOKENIZER_S4_PREFLIGHT_GLOO_TIMEOUT_SECONDS", "1800")
    if not timeout_text.isascii() or not timeout_text.isdigit() or timeout_text.startswith("0"):
        raise RuntimeError("TOKENIZER_S4_PREFLIGHT_GLOO_TIMEOUT_SECONDS must be a canonical positive integer.")
    timeout_seconds = int(timeout_text)
    dist.init_process_group(
        backend="gloo",
        init_method="env://",
        timeout=timedelta(seconds=timeout_seconds),
    )


def _publish_preflight_receipt(manifest: PinnedObjectIdentityManifest, payload: dict[str, Any]) -> Path:
    """Publish one private immutable preflight receipt after successful finalization."""
    receipt_path = manifest.root / S4_MANIFEST_PREFLIGHT_RECEIPT_FILENAME
    serialized = json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(prefix=".pending-s4-preflight-", dir=manifest.root)
    temporary_path = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as file:
            descriptor = -1
            file.write(serialized)
            file.flush()
            os.fsync(file.fileno())
        try:
            os.link(temporary_path, receipt_path)
        except FileExistsError as error:
            raise RuntimeError(f"S4 manifest preflight receipt already exists: {receipt_path}") from error
        directory_flags = os.O_RDONLY
        if hasattr(os, "O_DIRECTORY"):
            directory_flags |= os.O_DIRECTORY
        directory_descriptor = os.open(manifest.root, directory_flags)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary_path.unlink(missing_ok=True)
    return receipt_path


def _shutdown_dataloader_tree(dataloader: Any) -> None:
    """Synchronously stop nested persistent workers after fixed-prefix consumption."""
    child_dataloaders = getattr(dataloader, "dataloaders", None)
    if isinstance(child_dataloaders, Mapping):
        for child_dataloader in child_dataloaders.values():
            _shutdown_dataloader_tree(child_dataloader)
    reset = getattr(dataloader, "reset", None)
    if callable(reset):
        reset()


def _consume_microsteps(
    dataloader: Any,
    microsteps: int,
    *,
    expected_task_pattern: tuple[str, ...] | None = None,
) -> Counter[str]:
    """Consume one deterministic fixed prefix and enforce its task cycle."""
    if isinstance(microsteps, bool) or not isinstance(microsteps, int) or microsteps < 1:
        raise ValueError(f"microsteps must be a positive integer, got {microsteps!r}.")
    task_counts: Counter[str] = Counter()
    dataloader_iterator = iter(dataloader)
    try:
        for microstep in range(microsteps):
            batch = next(dataloader_iterator)
            task_type = batch.get("task_type") if isinstance(batch, Mapping) else None
            task_label = str(task_type) if task_type is not None else "<missing>"
            if expected_task_pattern is not None:
                expected_task_type = expected_task_pattern[microstep % len(expected_task_pattern)]
                if task_label != expected_task_type:
                    raise RuntimeError(
                        "S4 manifest preflight task cycle mismatch at microstep "
                        f"{microstep}: expected={expected_task_type!r}, actual={task_label!r}."
                    )
            task_counts[task_label] += 1
            del batch
    finally:
        _shutdown_dataloader_tree(dataloader)
    return task_counts


def _distributed_snapshot_payload(snapshot: ObjectIdentitySnapshot | None) -> ObjectIdentitySnapshot:
    """Broadcast one rank-zero finalized snapshot and validate its scalar schema."""
    payload: list[dict[str, Any] | None] = [None if snapshot is None else snapshot.to_dict()]
    dist.broadcast_object_list(payload, src=0)
    return ObjectIdentitySnapshot.from_dict(payload[0])


def _finalize_shared_manifest(manifest: PinnedObjectIdentityManifest) -> ObjectIdentitySnapshot:
    """Seal on rank zero, then require every rank to validate the identical entry set."""
    dist.barrier()
    rank = dist.get_rank()
    rank_zero_snapshot = manifest.finalize() if rank == 0 else None
    finalized_snapshot = _distributed_snapshot_payload(rank_zero_snapshot)
    local_snapshot = manifest.validate_finalized()
    if local_snapshot != finalized_snapshot:
        raise RuntimeError("Tokenizer ranks observed different finalized object identity snapshots.")
    gathered_snapshots: list[dict[str, Any] | None] = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered_snapshots, local_snapshot.to_dict())
    if any(payload != finalized_snapshot.to_dict() for payload in gathered_snapshots):
        raise RuntimeError(
            f"Tokenizer ranks disagree on the finalized object identity snapshot: {gathered_snapshots!r}."
        )
    return finalized_snapshot


def _parse_args() -> argparse.Namespace:
    """Parse one distributed fixed-prefix manifest preflight command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Python training config used by every crossover arm.")
    parser.add_argument(
        "--microsteps",
        type=int,
        required=True,
        help="Exact training-prefix microsteps to consume before the look-ahead margin.",
    )
    parser.add_argument(
        "--lookahead-microsteps",
        type=int,
        default=100,
        help="Additional deterministic prefix used to cover bounded shuffle and worker prefetch.",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Use a Gloo process group and reject any CUDA initialization.",
    )
    parser.add_argument(
        "--expected-world-size",
        type=int,
        default=None,
        help="Fail unless the initialized process group has this exact size.",
    )
    parser.add_argument(
        "--expected-nodes",
        type=int,
        default=None,
        help="Expected Slurm node count when publishing a preflight receipt.",
    )
    parser.add_argument(
        "--expected-tasks-per-node",
        type=int,
        default=None,
        help="Expected Slurm task count per node when publishing a preflight receipt.",
    )
    parser.add_argument(
        "--write-receipt",
        action="store_true",
        help="Publish an immutable source/config/topology-bound preflight receipt.",
    )
    parser.add_argument(
        "--require-empty-manifest",
        action="store_true",
        help="Reject reused, partially populated, or already finalized manifest roots.",
    )
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="Hydra overrides shared with the training arms.")
    return parser.parse_args()


def _run_preflight(args: argparse.Namespace, config: Any, manifest_root: str) -> None:
    """Run the distributed loader prefix and finalization after process-group setup."""
    if args.expected_world_size is not None and dist.get_world_size() != args.expected_world_size:
        raise RuntimeError(
            f"S4 manifest preflight requires world size {args.expected_world_size}, got {dist.get_world_size()}."
        )
    _seed_cpu_loader(seed=config.trainer.seed)
    total_microsteps = args.microsteps + args.lookahead_microsteps
    expected_task_pattern, expected_task_counts = expected_s4_task_schedule(
        config.dataloader_train,
        total_microsteps=total_microsteps,
    )
    source_commit: str | None = None
    config_sha256: str | None = None
    slurm_job_id: str | None = None
    if args.write_receipt:
        if not args.cpu_only:
            raise RuntimeError("S4 manifest preflight receipts may only be produced by the CPU-only path.")
        if args.expected_nodes is None or args.expected_tasks_per_node is None:
            raise RuntimeError("Receipt publication requires expected Slurm nodes and tasks per node.")
        slurm_job_id = _validate_slurm_topology(
            expected_nodes=args.expected_nodes,
            expected_tasks_per_node=args.expected_tasks_per_node,
        )
        source_commit = _require_environment_lower_hex(S4_MANIFEST_PREFLIGHT_SOURCE_COMMIT_ENV, length=40)
        verify_staged_source_provenance(expected_commit=source_commit)
        config_sha256 = _require_environment_lower_hex(S4_MANIFEST_PREFLIGHT_CONFIG_SHA256_ENV, length=64)
        staged_config_sha256 = s4_manifest_config_sha256(
            config_path=args.config,
            dataloader_train=config.dataloader_train,
            seed=config.trainer.seed,
        )
        if staged_config_sha256 != config_sha256:
            raise RuntimeError(
                "S4 staged manifest configuration digest mismatch: "
                f"expected={config_sha256}, actual={staged_config_sha256}."
            )
        local_binding = (source_commit, config_sha256, slurm_job_id)
        gathered_bindings: list[tuple[str, str, str] | None] = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered_bindings, local_binding)
        if any(binding != local_binding for binding in gathered_bindings):
            raise RuntimeError(f"Tokenizer ranks disagree on preflight provenance: {gathered_bindings!r}.")
    manifest = PinnedObjectIdentityManifest(manifest_root)
    existing_finalized = manifest.is_finalized()
    gathered_finalized_state: list[bool | None] = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered_finalized_state, existing_finalized)
    if any(state != existing_finalized for state in gathered_finalized_state):
        raise RuntimeError(f"Tokenizer ranks disagree on manifest finalization state: {gathered_finalized_state!r}.")
    if args.require_empty_manifest:
        local_entry_count = sum(1 for _path in manifest.entries_root.rglob("*.json"))
        gathered_entry_counts: list[int | None] = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered_entry_counts, local_entry_count)
        if existing_finalized or any(entry_count != 0 for entry_count in gathered_entry_counts):
            raise RuntimeError(
                "S4 manifest preflight requires a fresh empty manifest root, got "
                f"finalized={existing_finalized}, entry_counts={gathered_entry_counts!r}."
            )
    local_task_counts: Counter[str] = Counter()
    if not existing_finalized:
        loader_init_context = nullcontext() if args.cpu_only else data_loader_init()
        with loader_init_context:
            dataloader_train = instantiate(config.dataloader_train)
        local_task_counts = _consume_microsteps(
            dataloader_train,
            total_microsteps,
            expected_task_pattern=expected_task_pattern,
        )
        if dict(sorted(local_task_counts.items())) != expected_task_counts:
            raise RuntimeError(
                "S4 manifest preflight task mix does not match its production config: "
                f"expected={expected_task_counts!r}, actual={dict(sorted(local_task_counts.items()))!r}."
            )
    finalized_snapshot = _finalize_shared_manifest(manifest)

    gathered_task_counts: list[dict[str, int] | None] = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered_task_counts, dict(sorted(local_task_counts.items())))
    if any(task_counts != gathered_task_counts[0] for task_counts in gathered_task_counts):
        raise RuntimeError(f"Tokenizer ranks consumed different task schedules: {gathered_task_counts!r}.")
    if args.write_receipt:
        assert source_commit is not None
        assert config_sha256 is not None
        assert slurm_job_id is not None
        if dist.get_rank() == 0:
            _publish_preflight_receipt(
                manifest,
                {
                    "config": args.config,
                    "config_sha256": config_sha256,
                    "expected_nodes": args.expected_nodes,
                    "expected_task_counts": expected_task_counts,
                    "expected_tasks_per_node": args.expected_tasks_per_node,
                    "format": S4_MANIFEST_PREFLIGHT_RECEIPT_FORMAT,
                    "lookahead_microsteps": args.lookahead_microsteps,
                    "manifest_id": manifest.manifest_id,
                    "microsteps": args.microsteps,
                    "rank_task_counts": gathered_task_counts,
                    "slurm_job_id": slurm_job_id,
                    "snapshot": finalized_snapshot.to_dict(),
                    "source_git_commit": source_commit,
                    "task_pattern": list(expected_task_pattern),
                    "total_microsteps": total_microsteps,
                    "world_size": dist.get_world_size(),
                },
            )
        dist.barrier()
    if distributed.is_rank0():
        print(
            json.dumps(
                {
                    "config": args.config,
                    "existing_finalized": existing_finalized,
                    "finalized_snapshot": finalized_snapshot.to_dict(),
                    "lookahead_microsteps": args.lookahead_microsteps,
                    "microsteps": args.microsteps,
                    "rank_task_counts": gathered_task_counts,
                    "total_microsteps": total_microsteps,
                    "world_size": dist.get_world_size(),
                },
                allow_nan=False,
                sort_keys=True,
            ),
            flush=True,
        )
    dist.barrier()


def main() -> None:
    """Populate a shared fixed-work manifest and publish its immutable snapshot."""
    args = _parse_args()
    if args.microsteps < 1:
        raise ValueError(f"--microsteps must be positive, got {args.microsteps}.")
    if args.lookahead_microsteps < 0:
        raise ValueError(f"--lookahead-microsteps must be nonnegative, got {args.lookahead_microsteps}.")
    for field_name in ("expected_world_size", "expected_nodes", "expected_tasks_per_node"):
        value = getattr(args, field_name)
        if value is not None and value < 1:
            raise ValueError(f"--{field_name.replace('_', '-')} must be positive, got {value}.")
    if args.write_receipt and not args.require_empty_manifest:
        raise ValueError("--write-receipt requires --require-empty-manifest.")
    if args.write_receipt and not args.cpu_only:
        raise ValueError("--write-receipt requires --cpu-only.")
    if args.write_receipt and (args.microsteps, args.lookahead_microsteps) != (700, 100):
        raise ValueError("S4 receipt publication requires exactly 700 microsteps plus 100 lookahead microsteps.")
    if args.write_receipt and (args.expected_nodes is None or args.expected_tasks_per_node is None):
        raise ValueError("--write-receipt requires expected nodes and tasks per node.")
    if (
        args.expected_world_size is not None
        and args.expected_nodes is not None
        and args.expected_tasks_per_node is not None
        and args.expected_nodes * args.expected_tasks_per_node != args.expected_world_size
    ):
        raise ValueError("Expected S4 manifest preflight nodes and tasks per node do not match world size.")
    manifest_root = os.environ.get(OBJECT_IDENTITY_MANIFEST_ROOT_ENV, "")
    if not manifest_root:
        raise RuntimeError(f"{OBJECT_IDENTITY_MANIFEST_ROOT_ENV} must be configured before manifest preflight.")

    config = load_config(args.config, args.opts, enable_one_logger=False)
    if args.cpu_only:
        _initialize_cpu_process_group()
    else:
        with distributed_init():
            distributed.init()
    try:
        _run_preflight(args, config, manifest_root)
        if args.cpu_only and torch.cuda.is_initialized():
            raise RuntimeError("CPU-only S4 manifest preflight unexpectedly initialized CUDA.")
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

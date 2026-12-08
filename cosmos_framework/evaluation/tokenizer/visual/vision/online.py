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

"""Bounded task-space vision canary for unified tokenizer training.

The selection is benchmark-stratified and model-blind. UniAE and the external
Wan 2.2 reference evaluate the exact same native-resolution task images; this
monitor reports absolute values only and never enters the training objective or
the reconstruction composite score.
"""

from __future__ import annotations  # noqa: I001 - preserve source import order

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import torch
import torch.distributed as dist
from cosmos_framework.evaluation.tokenizer.visual.vision.cli import (
    evaluate_depth,
    evaluate_normal,
    evaluate_seg,
    summarize_depth,
    summarize_normal,
    summarize_seg,
)
from cosmos_framework.evaluation.tokenizer.visual.vision.coverage import validate_vision_task_coverage
from cosmos_framework.evaluation.tokenizer.visual.vision.data import (
    BundleItem,
    VisionBenchmarkBundle,
    sync_bundle_items_from_mirror,
    validate_bundle_items,
)
from cosmos_framework.evaluation.tokenizer.visual.vision.runner import (
    TaskImageReconstructor,
    UniAEEvalRunner,
)
from cosmos_framework.runtime.io.tokenizer.uniae_paths import resolve_cache_root

from cosmos_framework.inference.pipelines.tokenizer.visual import Tokenizer

VISION_ONLINE_METRIC_PREFIX = "val_vision"
VISION_ONLINE_CANARY_FILENAME = "online_canary_v1.json"
VISION_ONLINE_CANARY_TASKS = ("depth", "normal", "seg")
VISION_ONLINE_CANARY_SELECTION_SEED = "uniae-s3-vision-canary-v1"


def default_online_canary_manifest_path() -> Path:
    """Return the tracked, immutable online-canary selection manifest."""
    return Path(__file__).with_name(VISION_ONLINE_CANARY_FILENAME)


def load_online_canary_selection(manifest_path: str | Path | None = None) -> tuple[list[BundleItem], str, str]:
    """Load and validate the tracked task/benchmark-stratified sample selection."""
    path = Path(manifest_path) if manifest_path is not None else default_online_canary_manifest_path()
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if int(payload.get("schema", 0)) != 1:
        raise ValueError(f"Unsupported vision online canary schema in {path}: {payload.get('schema')!r}.")
    selection = payload.get("selection")
    if not isinstance(selection, dict) or selection.get("model_blind") is not True:
        raise ValueError("Vision online canary selection must be explicitly model-blind.")
    if selection.get("algorithm") != "lowest_sha256_per_benchmark":
        raise ValueError("Vision online canary selection algorithm must be lowest_sha256_per_benchmark.")
    if selection.get("seed") != VISION_ONLINE_CANARY_SELECTION_SEED:
        raise ValueError(f"Vision online canary selection seed must be {VISION_ONLINE_CANARY_SELECTION_SEED!r}.")
    source_manifest_sha256 = payload.get("source_manifest_sha256")
    if not isinstance(source_manifest_sha256, str) or len(source_manifest_sha256) != 64:
        raise ValueError("Vision online canary requires a pinned source manifest SHA256.")
    source_sha256_manifest_sha256 = payload.get("source_sha256_manifest_sha256")
    if not isinstance(source_sha256_manifest_sha256, str) or len(source_sha256_manifest_sha256) != 64:
        raise ValueError("Vision online canary requires a pinned checksum-manifest SHA256.")

    raw_items = payload.get("items")
    if not isinstance(raw_items, dict) or tuple(raw_items) != VISION_ONLINE_CANARY_TASKS:
        raise ValueError(f"Vision online canary tasks must be ordered as {VISION_ONLINE_CANARY_TASKS}.")
    items: list[BundleItem] = []
    for task, benchmarks in raw_items.items():
        if not isinstance(benchmarks, dict) or not benchmarks:
            raise ValueError(f"Vision online canary task {task!r} has no benchmark strata.")
        expected_count = selection.get("counts_per_benchmark", {}).get(task)
        if not isinstance(expected_count, int) or expected_count <= 0:
            raise ValueError(f"Vision online canary task {task!r} has an invalid stratum count.")
        for benchmark, keys in benchmarks.items():
            if not isinstance(keys, list) or len(keys) != expected_count or len(set(keys)) != len(keys):
                raise ValueError(
                    f"Vision online canary stratum {task}/{benchmark} must contain {expected_count} unique keys."
                )
            items.extend(BundleItem(str(task), str(benchmark), str(key)) for key in keys)
    return items, source_manifest_sha256, source_sha256_manifest_sha256


def _distributed_rank_and_world_size() -> tuple[int, int]:
    """Return the active distributed rank and world size."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _raise_distributed_errors(local_error: str | None, world_size: int, context: str) -> None:
    """Make every rank reject a local canary failure before later collectives."""
    if world_size == 1:
        if local_error is not None:
            raise RuntimeError(f"Vision online canary {context} failed: {local_error}")
        return
    errors: list[str | None] = [None] * world_size
    dist.all_gather_object(errors, local_error)
    failures = [f"rank {rank}: {error}" for rank, error in enumerate(errors) if error is not None]
    if failures:
        raise RuntimeError(f"Vision online canary {context} failed on " + "; ".join(failures))


def _gather_records(records: list[dict[str, Any]], world_size: int) -> list[dict[str, Any]]:
    """Gather variable-size evaluation records in deterministic rank order."""
    if world_size == 1:
        return records
    gathered: list[list[dict[str, Any]] | None] = [None] * world_size
    dist.all_gather_object(gathered, records)
    return [record for shard in gathered if shard is not None for record in shard]


def _resolve_selected_bundle(
    items: list[BundleItem],
    source_manifest_sha256: str,
    source_sha256_manifest_sha256: str,
    data_root: str | None,
    credential_path: str | None,
    rank: int,
    world_size: int,
) -> VisionBenchmarkBundle:
    """Prepare and validate only the selected canary payloads."""
    bundle_root = (
        Path(data_root).expanduser() if data_root is not None else resolve_cache_root() / "vision_benchmark" / "v1"
    )
    local_error: str | None = None
    if rank == 0:
        try:
            if data_root is None:
                sync_bundle_items_from_mirror(
                    bundle_root,
                    credential_path,
                    items,
                    source_manifest_sha256=source_manifest_sha256,
                    source_sha256_manifest_sha256=source_sha256_manifest_sha256,
                )
            validate_bundle_items(
                bundle_root,
                items,
                source_manifest_sha256=source_manifest_sha256,
                source_sha256_manifest_sha256=source_sha256_manifest_sha256,
            )
            _validate_model_blind_selection(VisionBenchmarkBundle(bundle_root), items)
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
    _raise_distributed_errors(local_error, world_size, "bundle preparation")

    bundle: VisionBenchmarkBundle | None = None
    local_error = None
    try:
        bundle = VisionBenchmarkBundle(bundle_root)
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _raise_distributed_errors(local_error, world_size, "bundle loading")
    if bundle is None:
        raise RuntimeError("Vision online canary bundle loading completed without a bundle.")
    return bundle


def _validate_model_blind_selection(bundle: VisionBenchmarkBundle, items: list[BundleItem]) -> None:
    """Verify every stratum is exactly the declared lowest-hash selection."""
    selected_by_stratum: dict[tuple[str, str], list[str]] = {}
    for item in items:
        selected_by_stratum.setdefault((item.task, item.benchmark), []).append(item.key)
    for (task, benchmark), selected_keys in selected_by_stratum.items():
        source_keys = bundle.manifest["items"][task][benchmark]

        def selection_digest(key: str) -> tuple[bytes, str]:
            token = f"{VISION_ONLINE_CANARY_SELECTION_SEED}:{task}:{benchmark}:{key}"
            return hashlib.sha256(token.encode()).digest(), key

        expected_keys = sorted(sorted(source_keys, key=selection_digest)[: len(selected_keys)])
        if sorted(selected_keys) != expected_keys:
            raise ValueError(
                f"Vision online canary stratum {task}/{benchmark} is not the pinned model-blind hash selection."
            )


def _run_task_shard(
    task: str,
    bundle: VisionBenchmarkBundle,
    reconstructor: TaskImageReconstructor,
    items: list[BundleItem],
    rank: int,
) -> list[dict[str, Any]]:
    """Run one task shard with the canonical offline benchmark protocol."""
    if task == "depth":
        return evaluate_depth(bundle, reconstructor, items, "completed", rank)
    if task == "normal":
        return evaluate_normal(bundle, reconstructor, items, rank)
    if task == "seg":
        return evaluate_seg(bundle, reconstructor, items, "guarded", rank)
    raise ValueError(f"Unsupported vision online canary task {task!r}.")


def _summarize_online_records(records_by_task: dict[str, list[dict[str, Any]]]) -> dict[str, float]:
    """Convert canonical records into the five concise absolute monitor values."""
    depth_summary = summarize_depth(records_by_task["depth"], "completed")["summary"]
    normal_summary = summarize_normal(records_by_task["normal"])["summary"]
    seg_summary = summarize_seg(records_by_task["seg"])["per_benchmark"]
    metrics = {
        f"{VISION_ONLINE_METRIC_PREFIX}/depth/d1": float(depth_summary["tok_d1_mean"]),
        f"{VISION_ONLINE_METRIC_PREFIX}/depth/absrel": float(depth_summary["tok_absrel_mean"]),
        f"{VISION_ONLINE_METRIC_PREFIX}/normal/mean_deg": float(normal_summary["tok_mean_deg_mean"]),
        f"{VISION_ONLINE_METRIC_PREFIX}/seg/ade20k_miou": float(seg_summary["ade20k"]["tok_miou"]),
        f"{VISION_ONLINE_METRIC_PREFIX}/seg/cityscapes_miou": float(seg_summary["cityscapes"]["tok_miou"]),
    }
    invalid = {key: value for key, value in metrics.items() if not math.isfinite(value)}
    if invalid:
        raise RuntimeError(f"Vision online canary produced non-finite metrics: {invalid}.")
    return metrics


@torch.inference_mode()
def run_online_vision_canary(
    model: torch.nn.Module,
    *,
    data_root: str | None = None,
    credential_path: str | None = None,
    manifest_path: str | Path | None = None,
    reconstructor_factory: Callable[[torch.nn.Module, torch.device], TaskImageReconstructor] | None = None,
    coverage_manifests: dict[str, dict[str, Any]] | None = None,
) -> dict[str, float]:
    """Evaluate the pinned vision canary using the model currently in EMA scope."""
    rank, world_size = _distributed_rank_and_world_size()

    selection: tuple[list[BundleItem], str, str] | None = None
    local_error: str | None = None
    try:
        selection = load_online_canary_selection(manifest_path)
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _raise_distributed_errors(local_error, world_size, "selection loading")
    if selection is None:
        raise RuntimeError("Vision online canary selection loading completed without a selection.")
    items, source_manifest_sha256, source_sha256_manifest_sha256 = selection
    bundle = _resolve_selected_bundle(
        items,
        source_manifest_sha256,
        source_sha256_manifest_sha256,
        data_root,
        credential_path,
        rank,
        world_size,
    )

    reconstructor: TaskImageReconstructor | None = None
    local_error = None
    try:
        network = getattr(model, "network", None)
        if not isinstance(network, torch.nn.Module):
            raise TypeError("Vision online canary requires a tokenizer model with a network module.")
        try:
            device = next(network.parameters()).device
        except StopIteration as error:
            raise RuntimeError("Vision online canary tokenizer network has no parameters.") from error
        if device.type != "cuda":
            raise RuntimeError(f"Vision online canary requires CUDA model execution, got {device}.")

        if reconstructor_factory is None:
            tokenizer = Tokenizer(model, device=str(device), dtype=torch.float32)
            patch_size = tuple(int(value) for value in tokenizer.patch_size)
            if len(patch_size) != 3 or patch_size[-2] != patch_size[-1]:
                raise ValueError(f"Vision online canary requires a square 3D patch size, got {patch_size}.")
            reconstructor = TaskImageReconstructor(
                UniAEEvalRunner(tokenizer),
                spatial_factor=patch_size[-1],
                device=device,
                dtype=torch.float32,
                compute_model=model,
            )
        else:
            reconstructor = reconstructor_factory(model, device)
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _raise_distributed_errors(local_error, world_size, "reconstructor setup")
    if reconstructor is None:
        raise RuntimeError("Vision online canary reconstructor setup completed without a reconstructor.")

    records_by_task: dict[str, list[dict[str, Any]]] = {}
    for task in VISION_ONLINE_CANARY_TASKS:
        task_items = [item for item in items if item.task == task]
        shard = task_items[rank::world_size]
        local_records: list[dict[str, Any]] = []
        local_error: str | None = None
        try:
            with reconstructor.compute_autocast():
                local_records = _run_task_shard(task, bundle, reconstructor, shard, rank)
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _raise_distributed_errors(local_error, world_size, f"{task} evaluation")
        records_by_task[task] = _gather_records(local_records, world_size)
        coverage_manifest = validate_vision_task_coverage(task, task_items, records_by_task[task])
        if coverage_manifests is not None:
            coverage_manifests[task] = coverage_manifest

    return _summarize_online_records(records_by_task)


__all__ = [
    "VISION_ONLINE_CANARY_FILENAME",
    "VISION_ONLINE_CANARY_SELECTION_SEED",
    "VISION_ONLINE_CANARY_TASKS",
    "VISION_ONLINE_METRIC_PREFIX",
    "default_online_canary_manifest_path",
    "load_online_canary_selection",
    "run_online_vision_canary",
]

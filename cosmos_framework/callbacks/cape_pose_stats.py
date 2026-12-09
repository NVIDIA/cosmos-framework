# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# -----------------------------------------------------------------------------

"""Coverage of CaPE on consumed samples, with explicit missing-pose expectations."""

from collections import Counter
from typing import Any

import torch
import torch.distributed as dist
import wandb

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.data.generator.conditioning.pose_availability import CapePoseObservation
from cosmos_framework.runtime.logging import log


def _counts(row: CapePoseObservation) -> Counter[str]:
    # Deliberate pose dropout is excluded from the missing-pose denominator.
    expected = row["expected"] is True and not row["dropout"]
    counts = Counter(
        samples=1,
        expected_samples=int(expected),
        missing_expected_samples=int(expected and not row["available"]),
        cape_samples=int(row["available"]),
        dropout_samples=int(row["dropout"]),
        unposed_samples=int(row["expected"] is False and not row["available"] and not row["dropout"]),
        unknown_fallback_samples=int(row["expected"] is None and not row["available"] and not row["dropout"]),
    )
    if not row["available"] and not row["dropout"]:
        # Keep metric cardinality bounded. Older adapters publish detailed error
        # text; those details remain in the logged examples, not metric names.
        reason = row["reason"]
        if reason not in {
            "missing_camera_pose",
            "invalid_camera_pose",
            "missing_lidar_pose",
            "invalid_lidar_pose",
            "missing_radar_pose",
            "invalid_radar_pose",
            "unknown_radar_mount",
            "unstable_mean_reference",
            "missing_sensor_reference",
            "missing_rig_asset",
            "invalid_rig_asset",
            "incomplete_pose_set",
            "geometry_disabled_for_source",
        }:
            reason = "other_geometry_failure"
        counts[f"fallback_reason/{reason}"] = 1
    return counts


def _metrics(counts: Counter[str]) -> dict[str, float]:
    result = {name: float(value) for name, value in counts.items()}
    result["cape_fraction"] = counts["cape_samples"] / counts["samples"]
    if counts["expected_samples"]:
        result["missing_expected_fraction"] = counts["missing_expected_samples"] / counts["expected_samples"]
    return result


class CapePoseStats(Callback):
    """Count each completed microbatch once; report globally every ``every_n`` optimizer steps.

    The pipeline publishes observations of the active CP payload. CP rank zero
    counts that payload once; other CP ranks still enter the reporting collective.
    FSDP/DP ranks owning different samples all count. No forward/sampling hook logs
    directly. Totals are explicitly since this process's train start, including on
    resume, rather than pretending to be lifetime checkpoint counters.
    """

    def __init__(self, every_n: int = 100) -> None:
        super().__init__()
        if every_n < 1:
            raise ValueError("CaPE pose stats every_n must be positive")
        self.every_n: int = every_n
        self._window: dict[tuple[str, str], Counter[str]] = {}
        self._total: dict[tuple[str, str], Counter[str]] = {}
        self._examples: dict[str, list[str]] = {}
        self._start_iteration: int = 0

    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        self._window.clear()
        self._total.clear()
        self._examples.clear()
        self._start_iteration = iteration

    def on_training_step_batch_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if not getattr(model, "cape_pose_stats_enabled", False):
            return
        rows: list[CapePoseObservation] | None = getattr(model, "cape_pose_observations", None)
        if rows is None:
            return
        # Drain even on non-counting ranks: replayed callbacks cannot count twice.
        model.cape_pose_observations = None
        parallel_dims = getattr(model, "parallel_dims", None)
        if parallel_dims is not None and parallel_dims.cp_enabled and parallel_dims.cp_rank != 0:
            return
        for row in rows:
            counts = _counts(row)
            dataset = f"{row['domain']}/{row['dataset']}"
            for key in (("all", "all"), ("domain", row["domain"]), ("dataset", dataset)):
                self._window.setdefault(key, Counter()).update(counts)
            if counts["missing_expected_samples"] or counts["unknown_fallback_samples"]:
                examples = self._examples.setdefault(dataset, [])
                if len(examples) < 3:
                    examples.append(f"{row['sample']}: {row['reason']}")

    def _flush(self, iteration: int) -> None:
        local = (self._window, self._examples)
        if dist.is_available() and dist.is_initialized():
            gathered: list[Any] = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, local)
            rank = dist.get_rank()
        else:
            gathered = [local]
            rank = 0
        self._window = {}
        self._examples = {}
        if rank != 0:
            return
        window: dict[tuple[str, str], Counter[str]] = {}
        examples: dict[str, list[str]] = {}
        for counts_by_key, samples_by_dataset in gathered:
            for key, counts in counts_by_key.items():
                window.setdefault(key, Counter()).update(counts)
            for dataset, samples in samples_by_dataset.items():
                examples[dataset] = (examples.get(dataset, []) + samples)[:3]
        if not window:
            return
        metrics: dict[str, float] = {"train_cape_pose/tracking_start_iteration": float(self._start_iteration)}
        for (scope, name), counts in sorted(window.items()):
            total = self._total.setdefault((scope, name), Counter())
            total.update(counts)
            for period, values in (("window", counts), ("since_start", total)):
                metrics.update(
                    {f"train_cape_pose/{period}/{scope}/{name}/{key}": value for key, value in _metrics(values).items()}
                )
            if scope == "domain":
                log.info(
                    f"CaPE pose coverage step={iteration} domain={name}: "
                    f"used={counts['cape_samples']}/{counts['samples']}, "
                    f"missing_expected={counts['missing_expected_samples']}/{counts['expected_samples']}, "
                    f"dropout={counts['dropout_samples']}, unposed={counts['unposed_samples']}, "
                    f"unknown_fallback={counts['unknown_fallback_samples']}"
                )
            if scope == "dataset" and (counts["missing_expected_samples"] or counts["unknown_fallback_samples"]):
                reasons = {
                    key.removeprefix("fallback_reason/"): value
                    for key, value in counts.items()
                    if key.startswith("fallback_reason/")
                }
                log.warning(
                    f"CaPE mRoPE fallback step={iteration} dataset={name}: "
                    f"missing_expected={counts['missing_expected_samples']}/{counts['expected_samples']}, "
                    f"unknown_fallback={counts['unknown_fallback_samples']}; "
                    f"reasons={reasons}; examples={examples.get(name, [])}"
                )
        if wandb.run is not None:
            wandb.log(metrics, step=iteration)

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        # Select participation from model configuration, never rank-local counts:
        # CP replicas with no local rows must still join an enabled collective.
        if getattr(model, "cape_pose_stats_enabled", False) and iteration % self.every_n == 0:
            self._flush(iteration)

    def on_train_end(self, model: Any, iteration: int = 0) -> None:
        if getattr(model, "cape_pose_stats_enabled", False):
            self._flush(iteration)

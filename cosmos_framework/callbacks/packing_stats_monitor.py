# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Log packing statistics independently of detailed dataloader diagnostics."""

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

try:
    import wandb
except ImportError:
    wandb = None  # type: ignore[assignment]

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.callbacks.dataloading_monitor import _first_metadata_label
from cosmos_framework.datasets.generator.joint_dataloader import _PackingMetrics
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.trainer.pipelines.base import PipelineBase


@dataclass
class _PackingStat:
    count: int = 0
    total: int = 0
    minimum: float = float("inf")
    maximum: float = float("-inf")

    def record(self, value: int) -> None:
        self.count += 1
        self.total += value
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)

    def summary(self) -> tuple[int, int, float, float]:
        return self.count, self.total, self.minimum, self.maximum


class PackingStatsMonitor(Callback):
    """Collect end-of-step packing metadata and flush at global optimizer-step intervals.

    Keeps the existing per-source and CP-replica counting semantics of
    DetailedDataLoadingSpeedMonitor. Sources absent from a batch do not contribute
    observations to that source's samples-per-batch distribution.
    """

    def __init__(self, every_n: int, save_s3: bool = False) -> None:
        super().__init__()
        self.every_n: int = every_n
        self.save_s3: bool = save_s3
        self._stats: dict[str, dict[str, _PackingStat]] = {}

    def on_training_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, Any],
        output_batch: dict[str, torch.Tensor],  # Each value has its model-defined shape.
        loss: torch.Tensor,  # []
        iteration: int = 0,
    ) -> None:
        source_metrics = data_batch.get("_source_packing_metrics")
        dataset_name = "mixed" if source_metrics is not None else _first_metadata_label(data_batch.get("dataset_name"))
        dataset_name = dataset_name or "default"
        pending: list[tuple[str, str, Any]] = []
        for batch_key, _, _ in _PackingMetrics.STATS_SPEC:
            if batch_key not in data_batch:
                continue
            # Batch-wide diagnostics stay under mixed; token/sample counts retain
            # their individual source attribution.
            self._stats.setdefault(dataset_name, {})
            if source_metrics is not None and batch_key in {"_num_tokens", "_num_samples"}:
                for source, stats in source_metrics.items():
                    pending.append((source, batch_key, stats[batch_key]))
            else:
                pending.append((dataset_name, batch_key, data_batch[batch_key]))
        # The values may be device scalars: read them back in one transfer, not one wait for the GPU each.
        values = [value for _, _, value in pending]
        if any(isinstance(value, torch.Tensor) for value in values):
            device_values = [value for value in values if isinstance(value, torch.Tensor)]
            host = iter(torch.stack([value.reshape(()) for value in device_values]).tolist())
            values = [next(host) if isinstance(value, torch.Tensor) else value for value in values]
        for (source, batch_key, _), value in zip(pending, values, strict=True):
            self._record(source, batch_key, int(value))

        if iteration == 0 or iteration % self.every_n != 0:
            return

        # Sources can differ across ranks and change across windows. Exchange names
        # before packing all numeric summaries into one tensor collective.
        all_names: list[list[str]] = [[] for _ in range(dist.get_world_size())]
        dist.all_gather_object(all_names, sorted(self._stats))
        names = sorted({name for rank_names in all_names for name in rank_names})
        if not names:
            return

        summaries = [
            [self._stats.get(name, {}).get(key, _PackingStat()).summary() for key, _, _ in _PackingMetrics.STATS_SPEC]
            for name in names
        ]
        local = torch.tensor(summaries, dtype=torch.float64).cuda()  # [num_datasets,num_stats,4]
        gathered = distributed.all_gather_tensor(local)  # list of [num_datasets,num_stats,4]
        self._stats = {}
        if not distributed.is_rank0():
            return

        # Transfer once, then compute global weighted mean/min/max on CPU.
        rows = torch.stack(gathered).cpu().tolist()  # [world_size,num_datasets,num_stats,4]
        metrics = self._merge_summaries(names, rows)
        if wandb.run:
            wandb.log(metrics, step=iteration)
        if self.save_s3:
            easy_io.dump(metrics, f"s3://rundir/{self.__class__.__name__}/iter_{iteration:09d}.yaml")

    def _record(self, source: str, key: str, value: int) -> None:
        stats = self._stats.setdefault(source, {})
        if key not in stats:
            stats[key] = _PackingStat()
        stats[key].record(value)

    @staticmethod
    def _merge_summaries(names: list[str], rows: list[list[list[list[float]]]]) -> dict[str, float | int]:
        metrics: dict[str, float | int] = {}
        for stat_index, (batch_key, suffix, _) in enumerate(_PackingMetrics.STATS_SPEC):
            totals = [sum(rank[index][stat_index][1] for rank in rows) for index in range(len(names))]
            total_tokens = sum(totals) if batch_key == "_num_tokens" else 0.0
            for index, name in enumerate(names):
                prefix = f"dl_packing_stats/{name}_{suffix}"
                if batch_key == "_num_tokens":
                    # Token fraction: each dataset's share of total tokens across ranks.
                    metrics[prefix] = totals[index] / total_tokens if total_tokens > 0 else 0.0
                    # Preserve counts so reports can combine windows with unequal
                    # token totals without averaging their fractions incorrectly.
                    metrics[f"dl_packing_stats/{name}_tokens_total"] = int(totals[index])
                elif batch_key == "_dropped_count":
                    # Dropped samples: report the global total per dataset.
                    metrics[f"{prefix}_total"] = int(totals[index])
                else:
                    # Per-batch distributions use count/sum/min/max summaries rather
                    # than a mean of rank means, including when sources are absent.
                    if batch_key == "_num_samples":
                        metrics[f"dl_packing_stats/{name}_samples_total"] = int(totals[index])
                    observed = [rank[index][stat_index] for rank in rows if rank[index][stat_index][0] > 0]
                    if observed:
                        metrics[f"{prefix}_mean"] = totals[index] / sum(stat[0] for stat in observed)
                        metrics[f"{prefix}_min"] = min(stat[2] for stat in observed)
                        metrics[f"{prefix}_max"] = max(stat[3] for stat in observed)
        return metrics

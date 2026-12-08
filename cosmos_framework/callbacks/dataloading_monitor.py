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

import time
from collections import defaultdict
from typing import Any

import psutil
import torch
import torch.distributed as dist
import wandb

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.io.stream import (
    ENABLE_STREAM_WANDB,
    WATCHDOG_ENABLED,
    collect_throughput_ipc_stats,
)
from cosmos_framework.trainer.pipelines.base import PipelineBase

_AGG_COUNT, _AGG_SUM, _AGG_MIN, _AGG_MAX = 0, 1, 2, 3
_AGG_COLS = 4


def _first_metadata_label(value: Any) -> str | None:
    """Return the first metadata label from scalar or collated batch values."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return None
        value = value.detach().cpu().reshape(-1)[0].item()  # [N]
    if value is None:
        return None
    return str(value)


def _metadata_labels(value: Any) -> list[str]:
    """Return metadata labels from scalar or collated batch values."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        labels: list[str] = []
        for item in value:
            labels.extend(_metadata_labels(item))
        return labels
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return []
        flat_values = value.detach().cpu().reshape(-1).tolist()  # [N]
        return [str(item) for item in flat_values]
    return [str(value)]


def _unique_metadata_labels(value: Any) -> tuple[str, ...]:
    """Return stable unique metadata labels from scalar or collated batch values."""
    return tuple(dict.fromkeys(_metadata_labels(value)))


def _gather_worker_times(values: list[float]) -> torch.Tensor:
    """Gather uneven timing lists; every rank participates, including empty ranks."""
    local = torch.tensor(values, dtype=torch.float32).cuda()  # [num_local]
    local_count = local.new_tensor([local.numel()], dtype=torch.int64)  # [1]
    gathered_counts = distributed.all_gather_tensor(local_count)  # list of [1]
    counts = [int(count.item()) for count in gathered_counts]
    max_count = max(counts)
    if max_count == 0:
        return local  # [0]

    # Exchange equally sized tensors, then discard padding before computing metrics.
    padded = local.new_zeros(max_count)  # [max_count]
    padded[: local.numel()] = local  # [num_local]
    gathered = distributed.all_gather_tensor(padded)  # list of [max_count]
    return torch.cat([values[:count] for values, count in zip(gathered, counts, strict=True)])  # [num_global]


class DetailedDataLoadingSpeedMonitor(Callback):
    def __init__(
        self,
        every_n: int,
        step_size: int = 1,
        save_s3: bool = False,
        action_family_names: list[str] | None = None,
    ) -> None:
        """Detailed dataloading + memory diagnostics callback.

        Args:
            every_n: How often (in training iterations) to flush detailed stats to W&B.
            step_size: Trainer step granularity (passed-through; usually 1).
            save_s3: If True, snapshot ``wandb_info`` to ``s3://rundir/...`` on each flush.
            action_family_names: Set of dataset names that are *action families*
                (e.g. ``["umi_20260501", "fractal_20260501", ...]``).  When
                supplied, every flush also emits per-rank labeled metrics
                ``action_dl_per_rank/{family}_rank_{NNN:03d}_{mean,max}`` for
                action families observed on that rank. For multi-family Lance
                rank groups, a packed batch's wait time is attributed to each
                family present in that batch.
                Useful to disambiguate per-rank stalls in VFM+action mixed
                runs without scrolling through 2048 ``dataloading_NNN``
                metrics whose rank ↔ family mapping is implicit.
                If ``None`` (default), the per-rank labeled metrics are
                skipped — the existing global ``dl_wait_time_per_dataset/{ds}_*``
                cross-rank aggregates remain available for back-compat.
        """
        self.every_n = every_n
        self.step_size = step_size
        self.should_run = False
        self.start_dataloading_time = None
        self.dataloading_time = None
        self.name = self.__class__.__name__
        self.save_s3 = save_s3
        self.time_delta_list = []
        # Parallel to ``time_delta_list``: action family names attached to the
        # batch consumed at iter N. A packed Lance batch can contain multiple
        # families when a rank group owns more than one family.
        self._iter_action_family_names: list[tuple[str, ...]] = []
        # Node-wide RAM stats (psutil.virtual_memory()): the same value for all
        # local ranks on the same host, so the per-rank suffix indexes nodes
        # not ranks.  Useful for tracking absolute host pressure / page-cache
        # headroom but cannot attribute memory to a specific action family.
        self.memory_consumption_list = []
        self.memory_consumption_percentage_list = []
        self._action_family_set: set[str] | None = set(action_family_names) if action_family_names else None
        # Deterministic sorted list of action family names — same on every
        # rank.  Used to encode each rank's family identity as an integer
        # index that travels alongside (mean, max) inside a single
        # all_gather_tensor call, avoiding the slower all_gather_object that
        # the per-rank label metric used to need.
        self._action_family_list: list[str] = sorted(self._action_family_set) if self._action_family_set else []
        self._action_family_index: dict[str, int] = {f: i for i, f in enumerate(self._action_family_list)}
        self._pending_time_delta = None
        self.dataloading_time_per_dataset = {}
        self._worker_batch_times = []
        self._worker_aug_times = []
        self._worker_io_times = []
        self._worker_aug_step_times: dict[str, list[float]] = defaultdict(list)
        self._worker_times_by_ds_wid: dict[tuple[str, int], list[float]] = defaultdict(list)

    def on_before_dataloading(self, iteration: int = 0) -> None:
        # We want to run it one iteration before on_training_step_start should_run is set to True.
        global_step = iteration // self.step_size
        self.should_run = (global_step + 1) % self.every_n == 0
        self.start_dataloading_time = time.time()

    def on_after_dataloading(self, iteration: int = 0) -> None:
        self._pending_time_delta = time.time() - self.start_dataloading_time
        self.time_delta_list.append(self._pending_time_delta)
        memory = psutil.virtual_memory()
        self.memory_consumption_list.append(memory.used / (1024**3))
        self.memory_consumption_percentage_list.append(memory.percent)

    def on_training_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        dataset_name = _first_metadata_label(data_batch.get("dataset_name")) or "default"
        source_metrics = data_batch.get("_source_packing_metrics")
        if source_metrics is not None:
            # Wall time belongs to the whole packed batch. Attribute exposure to
            # its actual sources, without duplicating totals under the first one.
            dataset_name = "mixed"
        # Lance action batches preserve ``action_sampler_family`` through
        # JointDataLoader packing; the legacy action iterable stamps
        # ``_action_family``.  ``dataset_name`` is the outer stream name
        # (e.g. "action_data"), so use the inner family label when available.
        action_family_names = _unique_metadata_labels(
            data_batch.get("action_sampler_family")
        ) or _unique_metadata_labels(data_batch.get("_action_family"))
        # Keep action-family metadata aligned with ``time_delta_list`` even
        # when _pending_time_delta is None due to a missed on_after_dataloading
        # call.
        if len(self._iter_action_family_names) < len(self.time_delta_list):
            self._iter_action_family_names.append(action_family_names)
        if self._pending_time_delta is not None:
            if dataset_name not in self.dataloading_time_per_dataset:
                self.dataloading_time_per_dataset[dataset_name] = []
            self.dataloading_time_per_dataset[dataset_name].append(self._pending_time_delta)
            self._pending_time_delta = None

        for worker_batch in data_batch.get("_source_worker_timings", []):
            source = worker_batch["dataset_name"]
            if "_worker_batch_time" in worker_batch:
                batch_time = float(worker_batch["_worker_batch_time"])
                worker_id = int(worker_batch.get("_worker_id", 0))
                self._worker_batch_times.append(batch_time)
                self._worker_times_by_ds_wid[(source, worker_id)].append(batch_time)
            for key, values in (
                ("_worker_aug_time", self._worker_aug_times),
                ("_worker_io_time", self._worker_io_times),
            ):
                if key in worker_batch:
                    values.append(float(worker_batch[key]))
            for step_name, elapsed in worker_batch.get("_worker_aug_step_times", {}).items():
                self._worker_aug_step_times[step_name].append(float(elapsed))

        if "_worker_batch_time" in data_batch:
            bt = float(data_batch["_worker_batch_time"])
            self._worker_batch_times.append(bt)
            wid = int(data_batch.get("_worker_id", 0))
            self._worker_times_by_ds_wid[(dataset_name, wid)].append(bt)
        if "_worker_aug_time" in data_batch:
            self._worker_aug_times.append(float(data_batch["_worker_aug_time"]))
        if "_worker_io_time" in data_batch:
            self._worker_io_times.append(float(data_batch["_worker_io_time"]))
        if "_worker_aug_step_times" in data_batch:
            for step_name, t in data_batch["_worker_aug_step_times"].items():
                self._worker_aug_step_times[step_name].append(float(t))

        if self.should_run:
            # Convert list to tensor on GPU for gathering
            local_times = torch.tensor(self.time_delta_list).cuda()  # [num_iters]
            local_memory_consumption = torch.tensor(self.memory_consumption_list).cuda()  # [num_iters]
            local_memory_consumption_percentage = torch.tensor(
                self.memory_consumption_percentage_list
            ).cuda()  # [num_iters]
            iteration_count = len(self.time_delta_list)
            iter_time_delta_local = list(self.time_delta_list[:iteration_count])
            # Capture action-family labels BEFORE clearing buffers; this is
            # paired with ``time_delta_list`` 1:1 for the per-rank labeled
            # metric below.
            iter_action_family_names_local = list(self._iter_action_family_names[:iteration_count])
            self.time_delta_list = []  # Reset the list
            self.memory_consumption_list = []
            self.memory_consumption_percentage_list = []
            self._iter_action_family_names = self._iter_action_family_names[iteration_count:]

            # Gather all times from all ranks
            # Each tensor in the list has shape (num_iterations,)
            gathered_times_list = distributed.all_gather_tensor(local_times)  # list of [num_iters], len=world_size

            # Stack to get shape (world_size, num_iterations)
            all_times = torch.stack(gathered_times_list)  # [world_size,num_iters]

            # Calculate per-rank statistics
            # dim=1 is across iterations
            rank_means = torch.mean(all_times, dim=1)  # [world_size]
            rank_maxes = torch.max(all_times, dim=1).values  # [world_size]

            wandb_info = {f"{self.name}_mean/dataloading_{k:03d}": v.item() for k, v in enumerate(rank_means)}
            wandb_info.update({f"{self.name}_max/dataloading_{k:03d}": v.item() for k, v in enumerate(rank_maxes)})

            # Per-rank action-family dataloading metric.  Unlike the generic
            # ``dataloading_NNN`` above, this is labeled by the action family
            # stamped on the packed batch.  Singleton rank groups contribute to
            # one family; multi-family rank groups contribute the same batch
            # wait time to each family present in that packed batch.
            if self._action_family_set is not None and iter_action_family_names_local:
                num_families = len(self._action_family_list)
                local_action_stats = torch.zeros(
                    (num_families, 3),
                    dtype=torch.float64,
                ).cuda()  # [num_families, count/sum/max]
                for wait_time, family_names in zip(
                    iter_time_delta_local,
                    iter_action_family_names_local,
                    strict=False,
                ):
                    for family_name in family_names:
                        family_index = self._action_family_index.get(family_name)
                        if family_index is None:
                            continue
                        local_action_stats[family_index, 0] += 1.0
                        local_action_stats[family_index, 1] += float(wait_time)
                        local_action_stats[family_index, 2] = max(
                            local_action_stats[family_index, 2].item(),
                            float(wait_time),
                        )
                all_action_stats = self._gather_list_stats(local_action_stats)  # [world_size, num_families, 3]
                for rank_id in range(all_action_stats.shape[0]):
                    for family_index, family_name in enumerate(self._action_family_list):
                        count = all_action_stats[rank_id, family_index, 0].item()
                        if count <= 0:
                            continue
                        total = all_action_stats[rank_id, family_index, 1].item()
                        max_value = all_action_stats[rank_id, family_index, 2].item()
                        wandb_info[f"action_dl_per_rank/{family_name}_rank_{rank_id:03d}_mean"] = total / count
                        wandb_info[f"action_dl_per_rank/{family_name}_rank_{rank_id:03d}_max"] = max_value

            gathered_memory_consumption = distributed.all_gather_tensor(
                local_memory_consumption
            )  # list of [num_iters], len=world_size
            gathered_memory_consumption_percentage = distributed.all_gather_tensor(
                local_memory_consumption_percentage
            )  # list of [num_iters], len=world_size

            wandb_info.update(
                {
                    f"{self.name}_mean/memory_consumption_gb_{k:03d}": v.mean().item()
                    for k, v in enumerate(gathered_memory_consumption)
                }
            )
            wandb_info.update(
                {
                    f"{self.name}_mean/memory_consumption_percentage_{k:03d}": v.mean().item()
                    for k, v in enumerate(gathered_memory_consumption_percentage)
                }
            )
            # Per-rank max over the window — surfaces transient peaks (heavy
            # families on lonely ranks can spike between mean-sampled steps).
            wandb_info.update(
                {
                    f"{self.name}_max/memory_consumption_gb_{k:03d}": v.max().item()
                    for k, v in enumerate(gathered_memory_consumption)
                }
            )
            wandb_info.update(
                {
                    f"{self.name}_max/memory_consumption_percentage_{k:03d}": v.max().item()
                    for k, v in enumerate(gathered_memory_consumption_percentage)
                }
            )

            wandb_info[f"{self.name}_mean/memory_consumption_gb_mean"] = (
                torch.stack(gathered_memory_consumption).mean().item()  # [world_size,num_iters]
            )
            wandb_info[f"{self.name}_mean/memory_consumption_percentage_mean"] = (
                torch.stack(gathered_memory_consumption_percentage).mean().item()  # [world_size,num_iters]
            )
            wandb_info[f"{self.name}_max/memory_consumption_gb_max"] = (
                torch.stack(gathered_memory_consumption).max().item()  # [world_size,num_iters]
            )
            wandb_info[f"{self.name}_max/memory_consumption_percentage_max"] = (
                torch.stack(gathered_memory_consumption_percentage).max().item()  # [world_size,num_iters]
            )

            # Identify slowest rank based on mean time
            slowest_dataloading_rank_id = torch.argmax(rank_means)  # []
            max_dataloading = torch.max(rank_means)  # []

            # Calculate sum of max times across all iterations (new metric)
            # Max across ranks for each iteration (dim=0)
            max_per_iter = torch.max(all_times, dim=0).values  # [num_iters]
            sum_of_max_times = torch.sum(max_per_iter).item() / iteration_count

            wandb_info.update(
                {
                    "slowest_rank/slowest_dataloading_rank": slowest_dataloading_rank_id.item(),
                    "slowest_rank/slowest_dataloading_time": max_dataloading.item(),
                    "slowest_rank/sum_of_max_dataloading_time_per_iteration": sum_of_max_times,
                }
            )

            # 1. Gather and log stream throughput and watchdog reconnect stats for `stream_throughput` metrics
            self._gather_and_log_stream_throughput(wandb_info)

            # Only all_gather_object to get name indices (dataset names, aug-step names, worker-balance keys) across all ranks
            # Later methods 2-3 use efficient all_gather_tensor to gather tensor data, then compute statistics and log metrics
            ds_index, aug_index, dswid_index = self._discover_name_indices()

            # 2.Gather and log per-dataset dataloading wait times for `dl_wait_time_per_dataset` metrics
            self._gather_and_log_per_dataset_time(wandb_info, ds_index)

            # 3. Gather and log worker timing metrics for `dl_worker_batch_time`, `dl_worker_balance_per_dataset`, `dl_worker_augmentation` metrics
            self._gather_and_log_worker_timing(wandb_info, dswid_index, aug_index)

            if wandb.run:
                wandb.log(wandb_info, step=iteration)

            if self.save_s3 and distributed.is_rank0():
                easy_io.dump(
                    wandb_info,
                    f"s3://rundir/{self.name}/iter_{iteration:09d}.yaml",
                )

    def _discover_name_indices(
        self,
    ) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
        """Discover the global union of dataset, aug-step, and worker-balance names.

        Performs a single ``all_gather_object`` call to exchange short string
        lists across all ranks and returns deterministic index mappings.

        Returns:
            ds_index: ``{dataset_name: col_idx}`` for per-dataset tensors.
            aug_index: ``{step_name: col_idx}`` for augmentation step tensors.
            dswid_index: ``{"ds|wid": col_idx}`` for worker-balance tensors.
        """
        local_ds_names: set[str] = set(self.dataloading_time_per_dataset.keys())

        local_names = {
            "datasets": sorted(local_ds_names),
            "aug_steps": sorted(self._worker_aug_step_times.keys()),
            "ds_wid": sorted(f"{ds}|{wid}" for ds, wid in self._worker_times_by_ds_wid.keys()),
        }
        all_names: list[dict] = [{} for _ in range(dist.get_world_size())]  # len=world_size
        dist.all_gather_object(all_names, local_names)

        union_ds = sorted({n for r in all_names for n in r.get("datasets", [])})
        ds_index = {name: i for i, name in enumerate(union_ds)}

        union_aug = sorted({n for r in all_names for n in r.get("aug_steps", [])})
        aug_index = {name: i for i, name in enumerate(union_aug)}

        union_dswid = sorted({n for r in all_names for n in r.get("ds_wid", [])})
        dswid_index = {name: i for i, name in enumerate(union_dswid)}

        return ds_index, aug_index, dswid_index

    def _gather_and_log_per_dataset_time(self, wandb_info: dict, ds_index: dict[str, int]) -> None:
        """Gather per-dataset dataloading wait times via ``all_gather_tensor``."""
        N = len(ds_index)
        if N == 0:
            self.dataloading_time_per_dataset = {}
            return

        local_ds_time = torch.full((N,), float("nan"), dtype=torch.float64).cuda()  # [num_datasets]
        for ds, times in self.dataloading_time_per_dataset.items():
            if ds in ds_index:
                local_ds_time[ds_index[ds]] = sum(times) / len(times)

        all_ds_time = self._gather_list_stats(local_ds_time)  # [world_size, num_datasets]
        for ds, i in ds_index.items():
            col = all_ds_time[:, i]  # [world_size]
            valid = col[~col.isnan()]  # [<=world_size]
            if len(valid) > 0:
                wandb_info[f"dl_wait_time_per_dataset/{ds}_mean"] = valid.mean().item()
                wandb_info[f"dl_wait_time_per_dataset/{ds}_max"] = valid.max().item()

        self.dataloading_time_per_dataset = {}

    def _gather_and_log_stream_throughput(self, wandb_info: dict) -> None:
        """Gather stream throughput and watchdog reconnect stats via IPC files."""
        if not ENABLE_STREAM_WANDB:
            return

        tp_keys = ["MBps"]
        if WATCHDOG_ENABLED:
            tp_keys.append("watchdog_reconnects")
        tp_stats = collect_throughput_ipc_stats()
        local_tp = torch.tensor([tp_stats.get(k, 0.0) for k in tp_keys]).cuda()  # [num_metrics]
        gathered_tp = distributed.all_gather_tensor(local_tp)  # list of [num_metrics], len=world_size
        all_tp = torch.stack(gathered_tp)  # [world_size, num_metrics]

        for ki, k in enumerate(tp_keys):
            col = all_tp[:, ki]  # [world_size]
            wandb_info[f"stream_throughput/{k}_mean"] = col.mean().item()
            wandb_info[f"stream_throughput/{k}_min"] = col.min().item()
            wandb_info[f"stream_throughput/{k}_max"] = col.max().item()
            if k == "watchdog_reconnects":
                wandb_info[f"stream_throughput/{k}_sum"] = col.sum().item()

        mbps_col = all_tp[:, 0]  # [world_size]
        slowest_throughput_rank = mbps_col.argmin().item()
        wandb_info["slowest_rank/slowest_stream_throughput_rank"] = slowest_throughput_rank

    @staticmethod
    def _gather_list_stats(local: torch.Tensor) -> torch.Tensor:
        """all_gather_tensor + stack, returning [world_size, *local.shape]."""
        return torch.stack(distributed.all_gather_tensor(local))

    @staticmethod
    def _reduce_agg_column(col: torch.Tensor) -> tuple[float, float, float] | None:
        """From a [world_size, _AGG_COLS] slice, return (mean, min, max) or None if empty.

        Each row is [count, sum, min, max] from one rank. Rows with NaN count
        are ranks that had no data for this key.

        Used for metrics where each rank accumulates a variable-length list of
        values (e.g. samples_per_batch, buffer_size, per-aug-step times) and we
        need a correct weighted global mean rather than a simple average of
        per-rank means. The sum/count columns make this possible.

        Caller: ``_gather_and_log_worker_timing`` (per-aug-step breakdown).
        """
        valid = col[~col[:, _AGG_COUNT].isnan()]
        if len(valid) == 0:
            return None
        total_count = valid[:, _AGG_COUNT].sum().item()
        total_sum = valid[:, _AGG_SUM].sum().item()
        if total_count == 0:
            return None
        return (
            total_sum / total_count,
            valid[:, _AGG_MIN].min().item(),
            valid[:, _AGG_MAX].max().item(),
        )

    def _gather_and_log_worker_timing(
        self, wandb_info: dict, dswid_index: dict[str, int], aug_index: dict[str, int]
    ) -> None:
        """Gather worker timing from all ranks and log percentile metrics.

        All metrics here are worker-side measurements — time spent inside
        DataLoader worker processes producing batches. This is different from
        DetailedDataLoadingSpeedMonitor or dl_wait_time_per_dataset/ metrics which measure main-process wall-clock time,
        This can help identify if the bottleneck is in the dataloader worker processes or in the main process,
        for example waiting for a packed output batch from the JointDataLoader

        Logged metrics:
        Section 1 – dl_worker_batch_time/
            Every individual batch time from every worker from every rank, all
            thrown into one pool. One data point = one batch produced by one
            worker at one step. Computes p50/p90/p99/max/mean of that pool.
            Answers: What is the tail latency to produce a batch?

        Section 2 – dl_worker_balance_per_dataset/
            First computes each worker's average batch time over the logging
            window. One data point = one worker's mean over several batches.
            Then gathers these per-worker averages across all ranks, grouped by
            dataset. Computes mean/std/min/max of those averages.
            Answers: Are some workers consistently slower than others within
            each sub-dataloader?

        Section 3 – dl_worker_augmentation/
            Unified augmentation profiling.  Contains:
            - total_aug_mean|min|max – total augmentation time per batch
            - total_io_mean|min|max – I/O time per batch (batch_time minus aug_time)
            - aug_fraction_mean, io_fraction_mean – what fraction of batch time is spent in augmentation vs I/O
            - aug_steps/{StepName}_mean|min|max – per-augmentor-step breakdown
              (e.g. VideoParsingWithFullFrames for video decode,
              TextTokenizerTransform for text tokenization).
            All use mean/min/max globally across all ranks.
            Answers: Is the bottleneck in augmentations or downloads, and
            which augmentor step dominates?

        Note: dl_packing_stats/ is logged by the separate PackingStatsMonitor callback.
        It reports token_fraction, samples_per_batch, from_buffer, from_workers, buffer_size, and dropped_total per dataset — useful for tuning num_workers/batch_size/prefetch per dataloader.
        """
        _PERCENTILES = [0.50, 0.90, 0.99]
        _PNAMES = ["p50", "p90", "p99"]

        # Gather raw batch times across all ranks
        all_bt = _gather_worker_times(self._worker_batch_times)  # [num_batches_all_ranks]

        # Section 1: global batch time percentiles
        _BATCH_PREFIX = "dl_worker_batch_time"
        if all_bt.numel() > 0:
            for pval, pname in zip(_PERCENTILES, _PNAMES):
                wandb_info[f"{_BATCH_PREFIX}/{pname}"] = all_bt.quantile(pval).item()
            wandb_info[f"{_BATCH_PREFIX}/max"] = all_bt.max().item()
            wandb_info[f"{_BATCH_PREFIX}/mean"] = all_bt.mean().item()

        # Section 2: per-dataloader worker balance
        # Each rank fills its (dataset, worker_id) slots with that worker's
        # mean batch time; NaN marks absent slots. After all_gather we group
        # by dataset and compute cross-rank statistics.

        _BALANCE_PREFIX = "dl_worker_balance_per_dataset"
        if dswid_index:
            N_dswid = len(dswid_index)
            local_pw = torch.full((N_dswid,), float("nan"), dtype=torch.float64).cuda()  # [num_ds_worker_pairs]
            for (ds_name, wid), ts in self._worker_times_by_ds_wid.items():
                key = f"{ds_name}|{wid}"
                if key in dswid_index:
                    local_pw[dswid_index[key]] = sum(ts) / len(ts)

            all_pw = self._gather_list_stats(local_pw)  # [world_size, num_ds_worker_pairs]

            # Pass 1: collect all valid per-worker means, grouped by dataset
            ds_worker_vals: dict[str, list[float]] = defaultdict(list)
            for key, idx in dswid_index.items():
                ds_name = key.rsplit("|", 1)[0]
                col = all_pw[:, idx]  # [world_size]
                valid = col[~col.isnan()]  # [<=world_size]
                ds_worker_vals[ds_name].extend(valid.tolist())

            # Pass 2: log per-dataset worker balance statistics
            for ds_name in sorted(ds_worker_vals):
                pw_means = ds_worker_vals[ds_name]
                if not pw_means:
                    continue
                pw_t = torch.tensor(pw_means, dtype=torch.float32).cuda()  # [num_workers_for_ds]
                wandb_info[f"{_BALANCE_PREFIX}/{ds_name}_mean"] = pw_t.mean().item()
                wandb_info[f"{_BALANCE_PREFIX}/{ds_name}_std"] = pw_t.std().item()
                wandb_info[f"{_BALANCE_PREFIX}/{ds_name}_min"] = pw_t.min().item()
                wandb_info[f"{_BALANCE_PREFIX}/{ds_name}_max"] = pw_t.max().item()

        # Section 3: augmentation profiling (total aug/io + per-step breakdown)
        _AUG_PREFIX = "dl_worker_augmentation"

        all_aug = _gather_worker_times(self._worker_aug_times)  # [num_batches_all_ranks]
        if all_aug.numel() > 0:
            wandb_info[f"{_AUG_PREFIX}/total_aug_mean"] = all_aug.mean().item()
            wandb_info[f"{_AUG_PREFIX}/total_aug_min"] = all_aug.min().item()
            wandb_info[f"{_AUG_PREFIX}/total_aug_max"] = all_aug.max().item()

        all_io = _gather_worker_times(self._worker_io_times)  # [num_batches_all_ranks]
        if all_io.numel() > 0:
            wandb_info[f"{_AUG_PREFIX}/total_io_mean"] = all_io.mean().item()
            wandb_info[f"{_AUG_PREFIX}/total_io_min"] = all_io.min().item()
            wandb_info[f"{_AUG_PREFIX}/total_io_max"] = all_io.max().item()

        aug_fracs = [
            a / b for a, b in zip(self._worker_aug_times, self._worker_batch_times) if b > 0
        ]  # [num_valid_batches_local]
        all_fracs = _gather_worker_times(aug_fracs)  # [num_valid_batches_all_ranks]
        if all_fracs.numel() > 0:
            wandb_info[f"{_AUG_PREFIX}/aug_fraction_mean"] = all_fracs.mean().item()
            wandb_info[f"{_AUG_PREFIX}/io_fraction_mean"] = 1.0 - all_fracs.mean().item()

        # Per-augmentor-step breakdown (converted to all_gather_tensor)
        if aug_index:
            N_aug = len(aug_index)
            local_aug_steps = torch.full(
                (N_aug, _AGG_COLS), float("nan"), dtype=torch.float64
            ).cuda()  # [num_aug_steps, _AGG_COLS]
            for step_name, ts in self._worker_aug_step_times.items():
                if step_name in aug_index and ts:
                    local_aug_steps[aug_index[step_name]] = torch.tensor(
                        [len(ts), sum(ts), min(ts), max(ts)], dtype=torch.float64
                    )

            all_aug_steps = self._gather_list_stats(local_aug_steps)  # [world_size, num_aug_steps, _AGG_COLS]
            for step_name, idx in aug_index.items():
                result = self._reduce_agg_column(all_aug_steps[:, idx, :])
                if result:
                    mean_val, min_val, max_val = result
                    wandb_info[f"{_AUG_PREFIX}/aug_steps/{step_name}_mean"] = mean_val
                    wandb_info[f"{_AUG_PREFIX}/aug_steps/{step_name}_min"] = min_val
                    wandb_info[f"{_AUG_PREFIX}/aug_steps/{step_name}_max"] = max_val

        self._worker_batch_times = []
        self._worker_aug_times = []
        self._worker_io_times = []
        self._worker_aug_step_times = defaultdict(list)
        self._worker_times_by_ds_wid = defaultdict(list)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Per-stream timing callback.

Logs ``forward``, ``backward`` and ``optimizer_step`` wall-clock time broken
down by dataset name or, for hybrid loaders, by the outer row that produced
the training payload.

Useful for verifying load-balance hypotheses such as "action_data_slow drives
the long ``optimizer_step`` time observed at large node counts".  Because
:class:`IterativeJointDataLoader` synchronises stream selection across all
ranks via ``seed + global_id``, every rank processes the same stream at the
same iteration, so logging on rank 0 is representative of the global cost.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

import torch

try:
    import wandb
except ImportError:
    wandb = None  # type: ignore[assignment]

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.parallelism import context as distributed

if TYPE_CHECKING:
    from cosmos_framework.trainer.pipelines.base import PipelineBase

_COMPUTE_TIMER_KEYS = ("forward", "backward", "optimizer_step")


class PerStreamTiming(Callback):
    """Aggregate ``training_timer`` results by data stream and log to wandb.

    Args:
        log_freq: Number of iterations between wandb logs.  Each log emits
            the per-stream mean time for each measured phase and
            the per-stream count, then resets the accumulators. The default mode
            counts optimizer updates under the final microbatch's dataset.
        use_outer_row: Count microbatches and group compute timings by the trained hybrid row.
    """

    def __init__(self, log_freq: int = 100, *, use_outer_row: bool = False) -> None:
        super().__init__()
        self.log_freq = log_freq
        self.use_outer_row = use_outer_row
        # A CP window fetches once for several rows, so only compute timings belong to the trained row.
        self._timer_keys = _COMPUTE_TIMER_KEYS if use_outer_row else (*_COMPUTE_TIMER_KEYS, "dataloader_train")
        self._phase_totals: dict[str, dict[str, tuple[float, int]]] = defaultdict(dict)
        self._phase_starts: dict[str, int] = {}
        self._counts: dict[str, int] = defaultdict(int)

    @staticmethod
    def _extract_stream_name(data_batch: dict) -> str | None:
        """Return the ``dataset_name`` carried by the packed batch.

        ``IterativeJointDataLoader`` attaches a per-sample ``dataset_name``
        and the collation produces a list of identical names for one stream.
        """
        ds = data_batch.get("dataset_name")
        if ds is None:
            return None
        if isinstance(ds, str):
            return ds
        if isinstance(ds, (list, tuple)) and ds:
            first = ds[0]
            return first if isinstance(first, str) else None
        return None

    def on_training_step_batch_start(self, model: PipelineBase, data_batch: dict[str, Any], iteration: int = 0) -> None:
        if not self.use_outer_row:
            return
        results = self.trainer.training_timer.results
        self._phase_starts = {key: len(results.get(key, ())) for key in _COMPUTE_TIMER_KEYS}

    def on_training_step_batch_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if self.use_outer_row:
            row = output_batch.get("_outer_dataloader_row")
            if row is not None:
                self._record_latest(row)

    def _record_latest(self, stream: str) -> None:
        # In outer-row mode only phases that finished during this microbatch count.
        # Default mode reads the latest timers at step end, including dataloading.
        results = self.trainer.training_timer.results
        for key in self._timer_keys:
            values = results.get(key, ())
            if len(values) <= self._phase_starts.get(key, 0):
                continue
            total, count = self._phase_totals[stream].get(key, (0.0, 0))
            self._phase_totals[stream][key] = (total + float(values[-1]), count + 1)
        self._counts[stream] += 1

    def on_training_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if not self.use_outer_row:
            stream = self._extract_stream_name(data_batch)
            if stream is None:
                return
            self._record_latest(stream)

        if iteration % self.log_freq != 0 or iteration == 0:
            return
        if not distributed.is_rank0() or wandb.run is None:
            self._reset()
            return

        log_dict: dict[str, float] = {}
        for stream_name, count in self._counts.items():
            if not self.use_outer_row and stream_name not in self._phase_totals:
                continue
            log_dict[f"per_stream_iters/{stream_name}"] = float(count)
            for key, (total, observations) in self._phase_totals[stream_name].items():
                log_dict[f"per_stream_timer/{stream_name}/{key}"] = total / (
                    observations if self.use_outer_row else count
                )

        if log_dict or not self.use_outer_row:
            wandb.log(log_dict, step=iteration)
        self._reset()

    def _reset(self) -> None:
        self._phase_totals.clear()
        self._counts.clear()

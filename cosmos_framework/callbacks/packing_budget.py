# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from dataclasses import dataclass
from typing import Any


@dataclass
class _ValueStats:
    count: int = 0
    total: float = 0.0
    minimum: float = float("inf")
    maximum: float = float("-inf")

    def add(self, value: float) -> None:
        self.count += 1
        self.total += value
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)

    def values(self) -> list[float]:
        return [float(self.count), self.total, self.minimum, self.maximum]


class PackingBudgetMetrics:
    """Fixed-size CPU statistics for consumed logical batches in one logging window.

    Top-level fractions use batches with the corresponding budgets enabled;
    scoped threshold fractions use their limiting category's batch count.
    Counts are global after merging, not per CP rank.

    Time-limited batches have an examined rejected candidate that still fits the
    final token cap and would be admitted by increasing the time target. Their
    top-level fraction uses batches with both budgets enabled. Below-95%, -90%,
    and -75% fractions are cumulative thresholds on token utilization among
    time-limited batches. This describes an observed packing constraint, not a
    recommendation for improving throughput.

    Token-limited batches symmetrically have a candidate that would fit the final
    time budget if the token cap increased. Their below-95%, -90%, and -75%
    thresholds refer to projected time utilization among token-limited batches.
    Both top-level limiting fractions use the joint-budget denominator and can
    overlap when different rejected candidates have different token/time
    tradeoffs. Scoped fractions are omitted when their category has no batches.

    Threshold names separate the limiting budget from the measured utilization:
    ``time_limited/token_below_95pct`` and ``token_limited/time_below_95pct``.

    Batches from a length-bucketed mixed packer also report ``length_bucket/*``:
    the fraction of those batches packed from the long bucket, the producing
    rank's queued samples per bucket, its long-queue depth in tokens and summed
    per-sample projected seconds, samples rerouted to the long queue while
    packing, tokens and projected seconds per bucket, and the long payloads topped
    up beyond their long queue because a peer's long queue went over its cap
    (``long_top_up``), with the queued short and fresh samples each packed. Their fractions use
    length-bucketed batches as the denominator.

    ``record_step`` adds the measured duration of a training microstep (a step
    without gradient accumulation) that consumed one length-bucketed batch:
    ``length_bucket/{bucket}_step_sec`` and its ratio to that batch's projected
    seconds, ``length_bucket/{bucket}_actual_over_projected``.
    Every data-parallel replica consumes a batch of the same bucket in a step,
    so the replica's own projection is compared with a step whose duration is
    set by the slowest replica; a ratio above one can therefore come from the
    cost model or from imbalance across replicas.
    """

    _COUNT_KEYS: tuple[str, ...] = (
        "window_batches",
        "token_budget_batches",
        "time_budget_batches",
        "joint_budget_batches",
        "time_limited_batches",
        "time_limited/token_below_95pct_batches",
        "time_limited/token_below_90pct_batches",
        "time_limited/token_below_75pct_batches",
        "token_limited_batches",
        "token_limited/time_below_95pct_batches",
        "token_limited/time_below_90pct_batches",
        "token_limited/time_below_75pct_batches",
        "length_bucket_batches",
        "length_bucket/long_batches",
        "length_bucket/long_top_up_batches",
    )
    _STAT_KEYS: tuple[str, ...] = (
        "tokens",
        "token_utilization",
        "projected_sec",
        "time_utilization",
        "time_limited/token_utilization",
        "token_limited/time_utilization",
        "length_bucket/short_pending_samples",
        "length_bucket/long_pending_samples",
        "length_bucket/long_queued_tokens",
        "length_bucket/long_queued_sec",
        "length_bucket/rerouted_samples",
        "length_bucket/long_top_up_samples",
        "length_bucket/short_tokens",
        "length_bucket/long_tokens",
        "length_bucket/short_projected_sec",
        "length_bucket/long_projected_sec",
        "length_bucket/short_step_sec",
        "length_bucket/long_step_sec",
        "length_bucket/short_actual_over_projected",
        "length_bucket/long_actual_over_projected",
    )

    def __init__(self) -> None:
        self._counts: dict[str, int] = dict.fromkeys(self._COUNT_KEYS, 0)
        self._stats: dict[str, _ValueStats] = {key: _ValueStats() for key in self._STAT_KEYS}

    def record_batch(
        self, model: Any, data_batch: dict[str, Any], *, cp_window_slot: int | None = None
    ) -> tuple[str, float] | None:
        """Called after every training microstep with the post-fetch CP window slot.

        The callback batch remains rank-local across the CP window. Only its owner
        records it at the slot in which that batch was actually consumed. This also
        handles logging windows that end partway through a CP rotation.
        The trainer slot advances even when model updates are skipped; direct
        callers may omit it when the model advances normally.

        Returns the bucket and projected seconds of a recorded length-bucketed
        batch that has a projection, so the caller can time its step; otherwise None.
        """
        budget = data_batch.get("_packing_budget")
        if budget is None:
            return None
        parallel_dims = getattr(model, "parallel_dims", None)
        if parallel_dims is not None and parallel_dims.cp_enabled:
            if cp_window_slot is None:
                cp_window_slot = model._cp_window_slot
            owner = (cp_window_slot - 1) % parallel_dims.cp_mesh.size()
            if parallel_dims.cp_rank != owner:
                return None

        self._counts["window_batches"] += 1
        tokens = int(data_batch["_num_tokens"])
        self._stats["tokens"].add(tokens)
        token_limit = budget["token_limit"]
        if token_limit is not None:
            self._counts["token_budget_batches"] += 1
            utilization = tokens / token_limit
            self._stats["token_utilization"].add(utilization)

        target = budget["time_target_sec"]
        projected = budget["projected_sec"]
        length_bucket = budget.get("length_bucket")
        consumed: tuple[str, float] | None = None
        if length_bucket is not None:
            name = length_bucket["bucket"]
            self._counts["length_bucket_batches"] += 1
            if name == "long":
                self._counts["length_bucket/long_batches"] += 1
            self._stats["length_bucket/short_pending_samples"].add(float(length_bucket["short_pending_samples"]))
            self._stats["length_bucket/long_pending_samples"].add(float(length_bucket["long_pending_samples"]))
            self._stats["length_bucket/long_queued_tokens"].add(float(length_bucket["long_queued_tokens"]))
            self._stats["length_bucket/long_queued_sec"].add(float(length_bucket["long_queued_sec"]))
            self._stats["length_bucket/rerouted_samples"].add(float(length_bucket["rerouted_samples"]))
            if length_bucket.get("topped_up", False):
                self._counts["length_bucket/long_top_up_batches"] += 1
                self._stats["length_bucket/long_top_up_samples"].add(float(length_bucket["top_up_samples"]))
            self._stats[f"length_bucket/{name}_tokens"].add(tokens)
            if projected is not None:
                self._stats[f"length_bucket/{name}_projected_sec"].add(projected)
                consumed = (name, float(projected))
        if target is not None and projected is not None:
            self._counts["time_budget_batches"] += 1
            utilization = projected / target
            self._stats["projected_sec"].add(projected)
            self._stats["time_utilization"].add(utilization)

            if token_limit is not None:
                self._counts["joint_budget_batches"] += 1
                if budget.get("time_limited", False):
                    self._counts["time_limited_batches"] += 1
                    token_utilization = tokens / token_limit
                    if token_utilization < 0.95:
                        self._counts["time_limited/token_below_95pct_batches"] += 1
                    if token_utilization < 0.90:
                        self._counts["time_limited/token_below_90pct_batches"] += 1
                    if token_utilization < 0.75:
                        self._counts["time_limited/token_below_75pct_batches"] += 1
                    self._stats["time_limited/token_utilization"].add(token_utilization)
                if budget.get("token_limited", False):
                    self._counts["token_limited_batches"] += 1
                    if utilization < 0.95:
                        self._counts["token_limited/time_below_95pct_batches"] += 1
                    if utilization < 0.90:
                        self._counts["token_limited/time_below_90pct_batches"] += 1
                    if utilization < 0.75:
                        self._counts["token_limited/time_below_75pct_batches"] += 1
                    self._stats["token_limited/time_utilization"].add(utilization)
        return consumed

    def record_step(self, bucket: str, step_sec: float, projected_sec: float) -> None:
        """Record the measured duration of a microstep that consumed one batch of ``bucket``."""
        self._stats[f"length_bucket/{bucket}_step_sec"].add(step_sec)
        if projected_sec > 0:
            self._stats[f"length_bucket/{bucket}_actual_over_projected"].add(step_sec / projected_sec)

    def summary(self) -> list[float]:
        """Return a fixed-size payload; no per-batch objects or tensors are retained."""
        return [float(self._counts[key]) for key in self._COUNT_KEYS] + [
            value for key in self._STAT_KEYS for value in self._stats[key].values()
        ]

    @classmethod
    def merge_summaries(cls, rows: list[list[float]]) -> dict[str, float]:
        """Merge rank summaries into W&B metrics, weighting by eligible batch counts."""
        counts = {key: sum(row[index] for row in rows) for index, key in enumerate(cls._COUNT_KEYS)}
        if counts["window_batches"] == 0:
            return {}
        metrics: dict[str, float] = {}
        for key, count in counts.items():
            # Keep denominator counts internal rather than publishing them.
            if key in {
                "window_batches",
                "token_budget_batches",
                "time_budget_batches",
                "joint_budget_batches",
                "length_bucket_batches",
            }:
                continue
            metrics[key] = count
            if key.startswith("length_bucket/"):
                denominator_key = "length_bucket_batches"
            elif key.startswith("time_limited/"):
                denominator_key = "time_limited_batches"
            elif key.startswith("token_limited/"):
                denominator_key = "token_limited_batches"
            elif key.startswith(("time_limited_", "token_limited_")):
                denominator_key = "joint_budget_batches"
            elif key.startswith("token_"):
                denominator_key = "token_budget_batches"
            elif key.startswith("time_"):
                denominator_key = "time_budget_batches"
            else:
                denominator_key = "window_batches"
            denominator = counts[denominator_key]
            if denominator:
                metrics[f"{key.removesuffix('_batches')}_fraction"] = count / denominator

        for index, key in enumerate(cls._STAT_KEYS):
            offset = len(cls._COUNT_KEYS) + index * 4
            valid = [row[offset : offset + 4] for row in rows if row[offset] > 0]
            if valid:
                metrics[f"{key}_mean"] = sum(row[1] for row in valid) / sum(row[0] for row in valid)
                metrics[f"{key}_min"] = min(row[2] for row in valid)
                metrics[f"{key}_max"] = max(row[3] for row in valid)
        return {f"dl_packing_budget/{key}": value for key, value in metrics.items()}

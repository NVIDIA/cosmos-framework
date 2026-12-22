# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.callbacks.packing_budget import PackingBudgetMetrics

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _batch(
    tokens: int,
    projected: float | None = 10.0,
    stop_reason: str = "lookahead",
    samples: int = 2,
) -> dict[str, Any]:
    return {
        "_num_tokens": tokens,
        "_num_samples": samples,
        "_packing_budget": {
            "token_limit": 500_000,
            "time_target_sec": 20.0 if projected is not None else None,
            "projected_sec": projected,
            "stop_reason": stop_reason,
        },
    }


def _metrics(*ranks: PackingBudgetMetrics) -> dict[str, float]:
    result = PackingBudgetMetrics.merge_summaries([rank.summary() for rank in ranks])
    return {key.removeprefix("dl_packing_budget/"): value for key, value in result.items()}


def test_budget_metrics_weight_rank_summaries_and_omit_removed_metrics() -> None:
    first, second, empty = (PackingBudgetMetrics() for _ in range(3))
    first.record_batch(None, _batch(475_000, 19.0))
    first.record_batch(None, _batch(500_000, 20.0))
    second.record_batch(None, _batch(100_000, 4.0))

    metrics = _metrics(first, second, empty)

    removed_metrics = {
        f"{name}_{suffix}"
        for name in (
            "token_near_full",
            "token_below_95pct",
            "token_at_limit",
            "token_below_limit",
            "time_near_full",
            "time_below_95pct",
            "time_at_target",
            "time_below_target",
            "candidate_blocked_token_only",
            "candidate_blocked_time_only",
            "candidate_blocked_both",
            "candidate_blocked_neither",
            "stop_source_exhausted",
            "stop_sample_limit",
            "stop_lookahead",
        )
        for suffix in ("batches", "fraction")
    }
    removed_metrics.update({"window_batches", "token_budget_batches", "time_budget_batches", "joint_budget_batches"})
    removed_metrics.update({"token_slack_mean", "token_slack_min", "token_slack_max"})
    removed_metrics.update({"time_slack_sec_mean", "time_slack_sec_min", "time_slack_sec_max"})
    assert removed_metrics.isdisjoint(metrics)
    assert metrics["tokens_mean"] == pytest.approx(1_075_000 / 3)
    assert metrics["token_utilization_mean"] == pytest.approx(2.15 / 3)
    assert metrics["token_utilization_min"] == pytest.approx(0.2)
    assert metrics["token_utilization_max"] == 1.0
    assert metrics["time_utilization_mean"] == pytest.approx(2.15 / 3)
    assert metrics["time_utilization_min"] == pytest.approx(0.2)
    assert metrics["time_limited_fraction"] == metrics["token_limited_fraction"] == 0.0
    for scope in ("time_limited/token", "token_limited/time"):
        for threshold in (95, 90, 75):
            assert f"{scope}_below_{threshold}pct_fraction" not in metrics


def test_budget_metrics_only_use_enabled_budgets_for_denominators() -> None:
    stats = PackingBudgetMetrics()
    stats.record_batch(None, _batch(100_000, None, stop_reason="source_exhausted"))
    stats.record_batch(None, _batch(100_000, 21.0, stop_reason="sample_limit", samples=1))
    stats.record_batch(None, {})

    metrics = _metrics(stats)

    assert "time_over_target_singleton_fraction" not in metrics
    assert "time_over_target_singleton_batches" not in metrics
    assert metrics["time_utilization_mean"] == pytest.approx(1.05)
    assert metrics["projected_sec_mean"] == 21.0


def test_budget_metrics_omit_unconfigured_distributions_and_empty_windows() -> None:
    stats = PackingBudgetMetrics()
    assert _metrics(stats) == {}
    batch = _batch(100_000, None)
    batch["_packing_budget"]["token_limit"] = None
    stats.record_batch(None, batch)

    metrics = _metrics(stats)

    assert metrics["tokens_mean"] == 100_000
    assert "token_utilization_mean" not in metrics
    assert "time_utilization_mean" not in metrics


def test_budget_metrics_count_cp_owner_once_across_partial_logging_windows() -> None:
    models = [
        SimpleNamespace(
            parallel_dims=SimpleNamespace(cp_enabled=True, cp_rank=rank, cp_mesh=SimpleNamespace(size=lambda: 2)),
            _cp_window_slot=1,
        )
        for rank in range(2)
    ]
    # These remain rank-local and are reused while owner payloads rotate.
    batches = [_batch(100_000), _batch(475_000)]
    batches[0]["_packing_budget"]["token_limited"] = True
    batches[1]["_packing_budget"]["time_limited"] = True
    ranks = [PackingBudgetMetrics(), PackingBudgetMetrics()]
    for rank, model, batch in zip(ranks, models, batches, strict=True):
        rank.record_batch(model, batch)
    metrics = _metrics(*ranks)
    assert metrics["tokens_mean"] == 100_000
    assert metrics["token_limited_batches"] == 1
    assert metrics["time_limited_batches"] == 0

    # A flush can split the CP window. The second slot must count rank 1's
    # batch once, despite the post-step slot having wrapped back to zero.
    ranks = [PackingBudgetMetrics(), PackingBudgetMetrics()]
    for rank, model, batch in zip(ranks, models, batches, strict=True):
        model._cp_window_slot = 0
        rank.record_batch(model, batch)
    metrics = _metrics(*ranks)
    assert metrics["tokens_mean"] == 475_000
    assert metrics["token_limited_batches"] == 0
    assert metrics["time_limited_batches"] == 1


def test_budget_metrics_count_every_non_cp_microstep() -> None:
    stats = PackingBudgetMetrics()
    model = SimpleNamespace(parallel_dims=SimpleNamespace(cp_enabled=False))
    for tokens in (100_000, 300_000):
        batch = _batch(tokens)
        batch["_packing_budget"]["time_limited"] = True
        stats.record_batch(model, batch)
    metrics = _metrics(stats)
    assert metrics["time_limited_batches"] == 2
    assert metrics["tokens_mean"] == 200_000


def test_time_limited_metrics_require_a_candidate_fitting_the_final_token_cap() -> None:
    stats = PackingBudgetMetrics()
    underfilled = _batch(300_000)
    underfilled["_packing_budget"]["time_limited"] = True
    near_full = _batch(475_000)
    near_full["_packing_budget"]["time_limited"] = True
    at_90pct = _batch(450_000)
    at_90pct["_packing_budget"]["time_limited"] = True
    at_75pct = _batch(375_000)
    at_75pct["_packing_budget"]["time_limited"] = True
    # When no rejected sample fits the token space remaining in the final packed
    # batch, the loader marks the batch as not time-limited.
    no_feasible_candidate = _batch(490_000)
    no_feasible_candidate["_packing_budget"]["time_limited"] = False
    for batch in (underfilled, near_full, at_90pct, at_75pct, no_feasible_candidate):
        stats.record_batch(None, batch)

    metrics = _metrics(stats)

    assert metrics["time_limited_batches"] == 4
    assert metrics["time_limited/token_below_95pct_batches"] == 3
    assert metrics["time_limited/token_below_90pct_batches"] == 2
    assert metrics["time_limited/token_below_75pct_batches"] == 1
    assert metrics["time_limited_fraction"] == pytest.approx(4 / 5)
    assert metrics["time_limited/token_below_95pct_fraction"] == pytest.approx(3 / 4)
    assert metrics["time_limited/token_below_90pct_fraction"] == pytest.approx(2 / 4)
    assert metrics["time_limited/token_below_75pct_fraction"] == pytest.approx(1 / 4)
    assert metrics["time_limited/token_utilization_mean"] == pytest.approx((0.6 + 0.95 + 0.9 + 0.75) / 4)


def test_limiting_fractions_use_global_joint_and_category_counts() -> None:
    first, second = PackingBudgetMetrics(), PackingBudgetMetrics()
    limited = _batch(100_000)
    limited["_packing_budget"]["time_limited"] = True
    limited["_packing_budget"]["token_limited"] = True
    first.record_batch(None, limited)
    first.record_batch(None, _batch(100_000, projected=None))
    time_only = _batch(100_000)
    time_only["_packing_budget"]["token_limit"] = None
    first.record_batch(None, time_only)
    for tokens, projected, time_limited, token_limited in (
        (475_000, 15.0, True, False),
        (450_000, 18.0, True, True),
        (100_000, 19.0, False, True),
        (100_000, 12.0, False, True),
    ):
        batch = _batch(tokens, projected)
        batch["_packing_budget"]["time_limited"] = time_limited
        batch["_packing_budget"]["token_limited"] = token_limited
        second.record_batch(None, batch)

    metrics = _metrics(first, second)

    # Five batches have both budgets. Category populations overlap and differ
    # between ranks, so their global fractions cannot average rank fractions.
    assert metrics["time_limited_fraction"] == pytest.approx(3 / 5)
    assert metrics["time_limited/token_below_95pct_fraction"] == pytest.approx(2 / 3)
    assert metrics["time_limited/token_below_90pct_fraction"] == pytest.approx(1 / 3)
    assert metrics["time_limited/token_below_75pct_fraction"] == pytest.approx(1 / 3)
    assert metrics["token_limited_fraction"] == pytest.approx(4 / 5)
    assert metrics["token_limited/time_below_95pct_fraction"] == pytest.approx(3 / 4)
    assert metrics["token_limited/time_below_90pct_fraction"] == pytest.approx(2 / 4)
    assert metrics["token_limited/time_below_75pct_fraction"] == pytest.approx(2 / 4)
    assert "joint_budget_fraction" not in metrics


def test_token_limited_thresholds_measure_time_utilization() -> None:
    stats = PackingBudgetMetrics()
    # Keep token utilization above every threshold so using the wrong budget
    # for token-limited underfill would fail all three boundary assertions.
    for projected in (12.0, 15.0, 18.0, 19.0):
        batch = _batch(490_000, projected=projected)
        batch["_packing_budget"]["token_limited"] = True
        stats.record_batch(None, batch)
    # A rejected candidate that also exceeds the time budget does not establish
    # token limitation, regardless of the emitted batch's time utilization.
    no_feasible_candidate = _batch(490_000)
    no_feasible_candidate["_packing_budget"]["token_limited"] = False
    stats.record_batch(None, no_feasible_candidate)

    metrics = _metrics(stats)

    assert metrics["token_limited_batches"] == 4
    assert metrics["token_limited/time_below_95pct_batches"] == 3
    assert metrics["token_limited/time_below_90pct_batches"] == 2
    assert metrics["token_limited/time_below_75pct_batches"] == 1
    assert metrics["token_limited_fraction"] == pytest.approx(4 / 5)
    assert metrics["token_limited/time_below_95pct_fraction"] == pytest.approx(3 / 4)
    assert metrics["token_limited/time_below_90pct_fraction"] == pytest.approx(2 / 4)
    assert metrics["token_limited/time_below_75pct_fraction"] == pytest.approx(1 / 4)
    assert metrics["token_limited/time_utilization_mean"] == pytest.approx((0.6 + 0.75 + 0.9 + 0.95) / 4)
    assert metrics["token_limited/time_utilization_min"] == 0.6
    assert metrics["token_limited/time_utilization_max"] == 0.95


def test_length_bucket_metrics_use_bucketed_batches_as_denominator() -> None:
    first, second = PackingBudgetMetrics(), PackingBudgetMetrics()

    def bucketed(tokens: int, projected: float, bucket: str, long_queued_tokens: int) -> dict[str, Any]:
        batch = _batch(tokens, projected)
        batch["_packing_budget"]["length_bucket"] = {
            "bucket": bucket,
            "rerouted_samples": 3 if bucket == "short" else 1,
            "short_pending_samples": 2,
            "long_pending_samples": 6,
            "long_queued_tokens": long_queued_tokens,
            "long_queued_sec": long_queued_tokens / 50_000,
            # The long payload topped up with two fresh draws because a peer's queue was over its cap.
            "topped_up": bucket == "long",
            "top_up_samples": 2 if bucket == "long" else 0,
        }
        return batch

    first.record_batch(None, bucketed(400_000, 18.0, "short", 900_000))
    first.record_batch(None, bucketed(300_000, 12.0, "long", 300_000))
    second.record_batch(None, bucketed(200_000, 10.0, "short", 1_500_000))
    # A payload of an unbucketed child does not enter the bucket denominator.
    second.record_batch(None, _batch(100_000, 4.0))

    metrics = _metrics(first, second)

    assert metrics["length_bucket/long_batches"] == 1
    assert metrics["length_bucket/long_fraction"] == pytest.approx(1 / 3)
    assert metrics["length_bucket/short_tokens_mean"] == pytest.approx(300_000)
    assert metrics["length_bucket/long_tokens_mean"] == pytest.approx(300_000)
    assert metrics["length_bucket/short_projected_sec_max"] == pytest.approx(18.0)
    assert metrics["length_bucket/long_projected_sec_mean"] == pytest.approx(12.0)
    assert metrics["length_bucket/rerouted_samples_mean"] == pytest.approx(7 / 3)
    assert metrics["length_bucket/long_pending_samples_max"] == pytest.approx(6)
    assert metrics["length_bucket/long_queued_tokens_mean"] == pytest.approx(900_000)
    assert metrics["length_bucket/long_queued_sec_max"] == pytest.approx(30.0)
    assert metrics["length_bucket/long_top_up_fraction"] == pytest.approx(1 / 3)
    assert metrics["length_bucket/long_top_up_samples_mean"] == pytest.approx(2)
    assert "length_bucket_batches" not in metrics


def test_length_bucket_step_times_are_split_by_bucket_and_compared_with_projection() -> None:
    first, second = PackingBudgetMetrics(), PackingBudgetMetrics()

    def bucketed(bucket: str, projected: float | None) -> dict[str, Any]:
        batch = _batch(100_000, projected)
        batch["_packing_budget"]["length_bucket"] = {
            "bucket": bucket,
            "rerouted_samples": 0,
            "short_pending_samples": 0,
            "long_pending_samples": 0,
            "long_queued_tokens": 0,
            "long_queued_sec": 0.0,
        }
        return batch

    # Only a recorded, projected, length-bucketed batch is returned for step timing.
    assert first.record_batch(None, bucketed("long", 32.0)) == ("long", 32.0)
    assert first.record_batch(None, bucketed("short", None)) is None
    assert first.record_batch(None, _batch(100_000, 8.0)) is None
    assert first.record_batch(None, {}) is None

    first.record_step("short", 10.0, 8.0)
    first.record_step("long", 40.0, 32.0)
    second.record_step("short", 6.0, 8.0)
    second.record_step("long", 28.0, 32.0)

    metrics = _metrics(first, second)

    assert metrics["length_bucket/short_step_sec_mean"] == pytest.approx(8.0)
    assert metrics["length_bucket/short_step_sec_min"] == pytest.approx(6.0)
    assert metrics["length_bucket/short_step_sec_max"] == pytest.approx(10.0)
    assert metrics["length_bucket/long_step_sec_mean"] == pytest.approx(34.0)
    assert metrics["length_bucket/short_actual_over_projected_mean"] == pytest.approx(1.0)
    assert metrics["length_bucket/short_actual_over_projected_max"] == pytest.approx(1.25)
    assert metrics["length_bucket/long_actual_over_projected_min"] == pytest.approx(0.875)
    assert metrics["length_bucket/long_actual_over_projected_max"] == pytest.approx(1.25)

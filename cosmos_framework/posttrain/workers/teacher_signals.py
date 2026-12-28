# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Data-plane commit of provisional teacher signals against reward or episode admission."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import replace
from typing import Any

import ray

from cosmos_framework.posttrain.algorithm.mopd.routing import TeacherRouter
from cosmos_framework.posttrain.comm.codec import collect_bulk_refs
from cosmos_framework.posttrain.roles.teacher.base import TeacherContractError, TeacherRankStatus
from cosmos_framework.posttrain.roles.teacher.pool import SignalReceipt
from cosmos_framework.posttrain.schema import Trajectory
from cosmos_framework.posttrain.workers.dispatch import concat_batches
from cosmos_framework.posttrain.workers.teacher_scoring import checked_results, discard_refs, plan_rows

Report = dict[str, float | int]
_ROWS = "train/mopd_teacher_rows"
_SEQUENCES = "train/opd_teacher_scored_sequences"
_TOKENS = "train/opd_teacher_scored_tokens"
_MEANS = ("train/opd_topk_support_mass_mean", "train/opd_teacher_sampled_logprob_mean")


def _receipt(row: Trajectory) -> SignalReceipt:
    return row.transitions[0].algo_extra["teacher_receipt"]


@ray.remote(num_cpus=0)
def check_microbatch(teacher: str, ids: list[str], reports: list[ray.ObjectRef], *lanes: Any) -> Report:
    """A completion depends on every rank's score and on its one-shot report."""
    width = len(lanes)
    counts, rows = checked_results(dict.fromkeys(ids, teacher), {teacher: width}, lanes)
    # Only the scores are direct dependencies. A failed score must surface before the
    # follow-up batch_stats RPC's secondary "no completed report" error.
    values: list[Report] = ray.get(reports)
    report = values[0]
    if any(other != report for other in values[1:]):
        raise TeacherContractError(f"teacher {teacher!r} batch_stats returned inconsistent values across ranks")
    tokens = 0
    for row in rows:
        receipt = _receipt(row)
        if receipt.teacher != teacher or (row.transitions[0].targets is not None) != (receipt.tokens > 0):
            raise TeacherContractError(f"teacher {teacher!r} returned an invalid signal for {row.id!r}")
        tokens += receipt.tokens
    if (report[_ROWS], report[_SEQUENCES], report[_TOKENS]) != (*counts[teacher], tokens):
        raise TeacherContractError(f"teacher {teacher!r} report disagrees with microbatch coverage")
    for status in lanes[1:]:
        if not isinstance(status, TeacherRankStatus) or (
            status.scored_tokens != tokens or status.attempts != report["train/opd_teacher_score_request_count"]
        ):
            raise TeacherContractError(f"teacher {teacher!r} has an inconsistent TP report")
    return report


def _aggregate(
    names: tuple[str, ...], reports: list[tuple[str, Report]], batches: list[list[Trajectory]], selected: set[str]
) -> dict[str, Report]:
    """Request counters measure real work. Row/token counts and means describe admitted data only."""
    totals: dict[str, Report] = {name: {_ROWS: 0} for name in names}
    sums: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (teacher, report), rows in zip(reports, batches, strict=True):
        stats = totals[teacher]
        kept = [_receipt(row) for row in rows if row.id in selected]
        tokens = sum(item.tokens for item in kept)
        for key, value in report.items():
            if key in _MEANS:
                if len(kept) == len(rows):
                    sums[teacher, key].append(value * tokens)
                else:
                    # An early-scored episode may lose a sibling. Subtracting a row count
                    # from the microbatch mean cannot remove that episode's token mass.
                    for item in kept:
                        if item.recorded_means is None:
                            raise TeacherContractError("partial admission requires recorded episode signals")
                        sums[teacher, key].append(item.recorded_means[key] * item.tokens)
                continue
            if key == _ROWS:
                value = len(kept)
            elif key == _SEQUENCES:
                value = sum(item.tokens > 0 for item in kept)
            elif key == _TOKENS:
                value = tokens
            stats[key] = stats.get(key, 0) + value
    for (teacher, key), values in sums.items():
        total = totals[teacher][_TOKENS]
        totals[teacher][key] = math.fsum(values) / total if total else 0.0
    return totals


@ray.remote(num_cpus=0, num_returns=2)
def commit_signals(
    router: TeacherRouter,
    version: int,
    owners: dict[str, Any],
    names: tuple[str, ...],
    reports: list[tuple[str, Report]],
    consumed: set[tuple[str, int]],
    allow_discard: bool,
    shards: int,
    *inputs: list[Trajectory],
) -> tuple[dict[str, Report], list[Trajectory]]:
    """Join by immutable identity, never readiness order. Forward only selected rows' new targets."""
    rows = concat_batches(list(inputs[:shards]))
    plan = plan_rows(rows, router, version)
    if consumed.intersection(plan.keys):
        raise TeacherContractError("teacher and reward/admission inputs alias a consumable BulkRef")
    batches = list(inputs[shards:])
    credits = concat_batches(batches)
    by_id = {row.id: row for row in credits}
    if not rows or len(by_id) != len(credits) or plan.order.keys() - by_id.keys():
        raise TeacherContractError("empty batch, duplicate or missing teacher results at step commit")
    if not allow_discard and len(by_id) != len(rows):
        raise TeacherContractError("unexpected teacher results at step commit")
    result: list[Trajectory] = []
    for row in rows:
        credit = by_id.pop(row.id)
        source, signed = row.transitions[0], credit.transitions[0]
        receipt = _receipt(credit)
        if (
            plan.order[row.id] != receipt.teacher
            or row.session != credit.session
            or row.group_id != credit.group_id
            or source.obs.id != signed.obs.id
            or source.recorded != signed.recorded
            or signed.policy_info["weight_version"] != version
        ):
            raise TeacherContractError(f"teacher result identity mismatch for trajectory {row.id!r}")
        if source.recorded is not None:
            expected = source.recorded.trained_tokens
        else:
            expected = source.policy_info.get("completion_token_count")
            if expected is not None:
                expected -= int(source.algo_extra.get("n_ignore_prefix_tokens", 0))
        if expected is not None and receipt.tokens != expected:
            raise TeacherContractError(f"teacher scored {receipt.tokens} tokens for {row.id!r}, expected {expected}")
        result.append(
            replace(
                row,
                transitions=[replace(source, targets=signed.targets)],
                pool_leases=row.pool_leases + credit.pool_leases,
            )
        )
    stats = _aggregate(names, reports, batches, set(plan.order))
    if by_id:
        discard_refs(owners, set(collect_bulk_refs(list(by_id.values()))))
    return stats, result

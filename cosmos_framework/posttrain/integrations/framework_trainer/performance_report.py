# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Summarize completed update RPCs once on the controller, outside the timed trainer window."""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any

from cosmos_framework.posttrain.checkpoint.io import atomic_write_json
from cosmos_framework.posttrain.utils.log import logger


def distribution(values: dict[int, float]) -> dict[str, float | int] | None:
    if not values:
        return None
    ordered = sorted(values.values())
    return {
        "ranks": len(ordered),
        "p50": statistics.median(ordered),
        "p95": ordered[math.ceil(len(ordered) * 0.95) - 1],
        "max": ordered[-1],
        "slowest_rank": max(values, key=lambda r: values[r]),
    }


def _caches(entries: list[dict]) -> dict[str, Any]:
    result = {}
    for kind in ("fxgraph", "aotautograd", "triton"):
        observed = [e[kind] for e in entries if e.get(kind) is not None]
        totals = {key: sum(v[key] for v in observed) for key in observed[0]} if observed else {}
        requests = totals.get("hit", 0) + totals.get("miss", 0)
        result[kind] = {
            "ranks": len(observed),
            "counts": totals or None,
            "hit_rate": totals["hit"] / requests if requests else None,
        }
    return result


def summarize(
    records: list[dict], cp: int, trainer_s: float, policy_s: float, controller: dict[str, float]
) -> dict[str, Any]:
    """Each CP participant observes every logical row in its group. Count those rows once."""
    world = len(records)
    if not world or cp < 1 or world % cp or sorted(r["rank"] for r in records) != list(range(world)):
        raise ValueError("Expected a complete trainer process group")
    if len({r["step"] for r in records}) != 1 or not 0 < policy_s <= trainer_s:
        raise ValueError("Inconsistent trainer step or timing")
    names = {name for r in records for name in r["phases_s"]}
    phases = {
        k: distribution({r["rank"]: r["phases_s"][k] for r in records if k in r["phases_s"]}) for k in sorted(names)
    }
    for k in ("node_s", "init_s", "restore_s"):
        phases["cache_" + k.removesuffix("_s")] = distribution(
            {r["rank"]: r["cache_setup"][k] for r in records if r["cache_setup"].get(k) is not None}
        )

    def peak(key: str) -> int | None:
        return max(r[key] for r in records) if all(r[key] is not None for r in records) else None

    def total(key: str) -> int | None:
        return sum(r[key] for r in records) if all(r[key] is not None for r in records) else None

    optimizer = peak("optimizer_s")
    kept = deduction = None
    if optimizer is not None and all(r["optimizer_compile_inner_s"] is not None for r in records):
        # The slowest rank may change once compilation is removed.
        retained = {r["rank"]: r["optimizer_s"] - r["optimizer_compile_inner_s"] for r in records}
        phases["optimizer_keep"] = distribution(retained)
        kept = max(retained.values())
        deduction = optimizer - kept
        if not 0 <= deduction < policy_s or min(retained.values()) < 0:
            raise ValueError("Inconsistent optimizer timings")
    for key in ("optimizer_compile_inner_s", "optimizer_compile_calls"):
        phases[key] = distribution({r["rank"]: r[key] for r in records if r.get(key) is not None})
    work = total("forward_flops")
    forward = work // cp if work else None
    peak_flops = world * 2.5e15 if all("GB300" in r["device"] for r in records) else None
    tokens = sum(r["input_tokens"] for r in records) // cp
    scored = sum(r["scored_tokens"] for r in records) // cp
    result: dict[str, Any] = {
        "step": records[0]["step"],
        "world": world,
        "cp": cp,
        "tokens": tokens,
        "scored": scored,
        "forward_flops": forward,
        "controller_s": controller,
        "rank_phases": phases,
        "optimizer_s": optimizer,
        "optimizer_compile_deduct_s": deduction,
        "optimizer_keep_s": kept,
        "reference_handoff_s": trainer_s - policy_s,
        "peak_allocated_bytes": peak("peak_allocated_bytes"),
        "peak_reserved_bytes": peak("peak_reserved_bytes"),
        "oom_count": total("oom_count"),
        "alloc_retries": total("alloc_retries"),
        "cache": _caches([r["cache"] for r in records]),
        "cache_by_phase": {
            phase: _caches([r["cache_by_phase"].get(phase, {}) for r in records])
            for phase in ("reference", "policy", "optimizer")
        },
    }
    for prefix, subtract in (("raw_", 0.0), ("", deduction)):
        for name, seconds, factor in (("policy", policy_s, 3), ("train", trainer_s, 4)):
            elapsed = seconds - subtract if subtract is not None else None
            result[prefix + name + "_s"] = elapsed
            result[prefix + name + "_mfu"] = (
                100 * factor * forward / (peak_flops * elapsed) if elapsed and peak_flops and forward else None
            )
            if name == "train":
                result[prefix + "input_per_s"] = tokens / elapsed if elapsed else None
                result[prefix + "scored_per_s"] = scored / elapsed if elapsed else None
    return result


def publish(
    root: str,
    records: list[dict],
    world: int,
    cp: int,
    trainer_s: float,
    policy_s: float,
    controller: dict[str, float],
    metrics: dict,
) -> dict:
    if len(records) != world:
        raise ValueError("Missing rank performance observations")
    summary = summarize(records, cp, trainer_s, policy_s, controller)
    if (summary["tokens"], summary["scored"]) != (metrics["tokens"], metrics["trained_tokens"]):
        raise ValueError("Profiling token counts disagree with the recorded update")
    folder = Path(root) / f"step-{summary['step']:06d}"
    try:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        for r in records:
            atomic_write_json(str(folder / f"rank-{r['rank']:05d}.json"), r)
        atomic_write_json(str(folder / "summary.json"), summary)
    except OSError as error:
        # The update has already happened. Keep controller metrics and flag incomplete artifacts.
        logger.warning(f"Could not persist trainer performance records in {folder}: {error}")
        summary["incomplete_files"] = True
    return summary

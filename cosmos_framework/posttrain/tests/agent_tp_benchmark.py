# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Compare exported synchronous Agent GRPO runs offline. One launch per directory.

benchmark.json: job_id, cluster, restored and a flat config. Include normalized identities
of runtime (hardware/software), workload (run, input order and sampling), recipe and model
(checkpoint). Lift varying keys out of those identities: the TP toggle and, for scale-out,
replicas and rollout_nodes. For grid.gpu_placement=colocated, also lift policy_ranks
out of trainer. Same-size A/B accepts any complete TP pool. Both roles scale together;
the workload and trainer recipe must stay fixed.
Older dedicated-pool manifests omit grid.gpu_placement. resources.json covers exactly the
post-warmup training window. wire_bytes measures accepted payload, not hardware link traffic.
Export POSTTRAIN_PROFILE_WEIGHT_SYNC=1 logs once to driver.log and optionally reload*.log.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Collection, Iterator
from pathlib import Path
from statistics import median
from typing import Any

Row = dict[str, Any]
TOGGLE = "rl.weight_sync_tp_shards"
PLACEMENT = "grid.gpu_placement"
BEFORE_TRAIN = ("sleep_rollout", "onload_trainer")
BEFORE_SYNC = ("prepare_trainer", "wake_weights")
AFTER_SYNC = ("offload_trainer", "wake_rollout")
HBM_PHASES = ("rollout", "train", "weight_sync")


def _count(value: Any, name: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _seconds(value: Any, name: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and not value):
        raise ValueError(f"invalid {name}: {value!r}")
    return value


def _manifest(root: Path, sharded: bool) -> Row:
    manifest = json.loads((root / "benchmark.json").read_text())
    cfg = manifest["config"]
    if not manifest["job_id"] or not manifest["cluster"] or type(manifest["restored"]) is not bool:
        raise ValueError(f"{root}: expected job_id, cluster and boolean restored")
    for key in ("code", "image", "runtime", "workload", "recipe", "model", "trainer", "network", "batch"):
        if not cfg.get(key):
            raise ValueError(f"{root}: missing config.{key}")
    for key in ("run_dir", "proxy.output_dir", "rl.run_ts"):
        cfg.pop(key, None)
    _count(cfg["seed"], "seed", 0)
    _count(cfg["rl.weight_sync_bucket_bytes"], "rl.weight_sync_bucket_bytes")
    replicas = _count(cfg["replicas"], "replicas")
    tp = _count(cfg["tensor_parallel_size"], "tensor_parallel_size", 2)
    placement = cfg.setdefault(PLACEMENT, "disaggregated")
    if placement not in ("colocated", "disaggregated"):
        raise ValueError(f"{root}: invalid {PLACEMENT}={placement!r}")
    if placement == "colocated" and _count(cfg.get("policy_ranks"), "policy_ranks") != replicas * tp:
        raise ValueError(f"{root}: colocated benchmarks require policy_ranks to equal replicas × tensor_parallel_size")
    nodes, remainder = divmod(_count(cfg["rollout_nodes"], "rollout_nodes"), replicas)
    if remainder:
        raise ValueError("rollout_nodes must be a multiple of replicas")
    if tp % nodes:
        raise ValueError("nodes per replica must divide tensor_parallel_size")
    if cfg[TOGGLE] is not sharded or _count(cfg["max_weight_staleness"], "max_weight_staleness", 0):
        raise ValueError(f"{root}: expected synchronous Agent training with {TOGGLE}={sharded}")
    return manifest


def benchmark_events(root: Path, names: Collection[str]) -> Iterator[tuple[str, Row]]:
    for path in (root / "driver.log", *sorted(root.glob("reload*.log"))):
        with path.open() as stream:
            for line in stream:
                name, _, payload = line.partition("benchmark ")[2].partition(" ")
                if name in names:
                    data = json.loads(payload)
                    _count(data["version"], "version", 0)
                    yield name, data


def publication_intervals(window: Row, timing: Row | None, *, colocated: bool) -> list[tuple[float, float, str]]:
    """Validate Session.publish markers before joining controller and NVML wall clocks."""
    version = window["version"]
    if not colocated and not {"colocated", "started_at", "phase_finished_at"}.intersection(window):
        return []  # Older dedicated-pool logs have no UTC boundaries.
    if window.get("colocated") is not colocated:
        raise ValueError(f"v{version}: publication placement marker disagrees with GPU placement")
    phases = window.get("phases_s", {})
    finished = window.get("phase_finished_at", {})
    staged = window.get("precompute_reference", False)
    if type(staged) is not bool:
        raise ValueError(f"v{version}: invalid reference precomputation marker")
    # A cold or restored push has no training step. Older profiles timed a no-op train callback.
    order = ["train"] if timing is not None or "train" in phases else []
    if "checkpoint" in phases:
        order.append("checkpoint")
    if colocated:
        # In a staged update the trainer restores the policy after scoring, inside train_window.
        before = ("sleep_rollout",) if staged and timing is not None else BEFORE_TRAIN
        order = ["suspend", *before, *order, *BEFORE_SYNC, "weight_sync", *AFTER_SYNC, "resume"]
    else:
        order.extend(("suspend", "weight_sync", "resume"))
    if set(order) != set(phases) or set(order) != set(finished):
        raise ValueError(f"v{version}: incomplete publication phases or handoff markers")
    begin = _seconds(window.get("started_at"), "started_at", positive=True)
    intervals = []
    for name in order:
        _seconds(phases[name], name)
        end = _seconds(finished[name], f"phase_finished_at.{name}", positive=True)
        if end < begin:
            raise ValueError(f"v{version}: out-of-order phase_finished_at.{name}")
        intervals.append((begin, end, name))
        begin = end
    # Disaggregated train and checkpoint precede suspend; shared-card pause includes both.
    pause = _seconds(window["pause_to_resume_s"], "pause_to_resume_s", positive=True)
    suspended = sum(phases[name] for name in order[order.index("suspend") :])
    if pause < suspended and not math.isclose(pause, suspended):
        raise ValueError(f"v{version}: pause-to-resume window shorter than suspended phases")
    if timing is not None and (
        timing["step"] != version
        or timing["update_phases_seconds"] != phases
        or not timing["started_at"] <= intervals[0][0] <= intervals[-1][1] <= timing["finished_at"]
    ):
        raise ValueError(f"v{version}: publication markers disagree with step timing")
    return intervals


def _logs(root: Path) -> dict[str, dict[int, list[Row]]]:
    events: dict[str, dict[int, list[Row]]] = {
        name: defaultdict(list)
        for name in ("weight_sync_detail", "weight_sync_window", "weight_sync_reload", "tp_coverage")
    }
    for name, data in benchmark_events(root, events):
        events[name][data["version"]].append(data)
    detail = events["weight_sync_detail"]
    if not detail or any(len(rows) != 1 for rows in detail.values()):
        raise ValueError(f"{root}: missing or duplicate controller version")
    if any(group.keys() != detail.keys() for group in events.values()):
        raise ValueError(f"{root}: incomplete reload/TP coverage versions")
    if any(len(rows) != 1 for rows in events["weight_sync_window"].values()):
        raise ValueError(f"{root}: duplicate pause-to-resume window")
    return events


def _publication(detail: Row, reloads: list[Row], coverage: list[Row], cfg: Row) -> Row:
    version, buckets = detail["version"], _count(detail["buckets"], "buckets")
    replicas, tp, sharded = cfg["replicas"], cfg["tensor_parallel_size"], cfg[TOGGLE]
    cells = [(r, t) for r in range(replicas) for t in range(tp)]
    receiver = detail["receiver"]
    transport = detail.get("transport")
    # Pre-marker logs measured only NIXL and identified it by the RDT fetch distribution.
    if "transport" not in detail and "transport" not in receiver and "nixl_fetch_total" in receiver:
        transport = "nixl"
    elif receiver.get("transport") != transport:
        raise ValueError(f"v{version}: inconsistent producer and receiver transport markers")
    if transport != ("ipc" if cfg[PLACEMENT] == "colocated" else "nixl"):
        raise ValueError(f"v{version}: inconsistent transport or GPU placement")
    if receiver["version"] != version or receiver["lanes"] != len(cells):
        raise ValueError(f"v{version}: stale or incomplete receiver")
    lanes = receiver["lane"]
    for rows in (lanes, coverage):
        rows.sort(key=lambda row: (row["replica"], row["rank"]))
        if [(row["replica"], row["rank"]) for row in rows] != cells:
            raise ValueError(f"v{version}: incomplete or duplicate TP rank coverage")
    by_replica = [0] * replicas
    for lane, row in zip(lanes, coverage, strict=True):
        expert, sliced, eligible = (
            _count(row[key], key, 0) for key in ("expert_sharded_bytes", "sharded_bytes", "eligible_bytes")
        )
        if (
            not eligible
            or row["mode"] != ("tp_shards" if sharded else "full")
            or not expert <= sliced <= eligible
            or bool(expert) != sharded
            or bool(sliced) != sharded
            or (sharded and sliced < eligible and not row["fallback_reasons"])
        ):
            raise ValueError(f"v{version}: invalid expert coverage at {(row['replica'], row['rank'])}")
        if len(lane["received_bytes"]) != buckets:
            raise ValueError(f"v{version}: incomplete received_bytes")
        row["wire_bytes"] = sum(_count(size, "received_bytes", 0) for size in lane["received_bytes"])
        by_replica[row["replica"]] += _count(row["wire_bytes"], "lane bytes")
    # wire_bytes exists only after controller-side route reconciliation, including fan-out.
    if sum(by_replica) != detail.get("wire_bytes"):
        raise ValueError(f"v{version}: wire_bytes disagree with receiver totals")
    producers = sorted(detail["producer"], key=lambda p: p["rank"])
    active = [p for p in producers if p["active"]]
    if (
        not active
        or [(p["replica"], p["rank"]) for p in producers] != [(0, i) for i in range(detail["cells"])]
        or any(p["sharded"] is not sharded for p in active)
    ):
        raise ValueError(f"v{version}: incomplete or unexpected producer sharding")
    published = sum(_count(n, "published_bytes", 0) for p in active for n in p["published_bytes"])
    if published != detail.get("published_bytes") or any(len(p["published_bytes"]) != buckets for p in active):
        raise ValueError(f"v{version}: incomplete or inconsistent published_bytes")

    def peak(stats: Row, n: int, name: str) -> float:
        if stats.get("n") != n:
            raise ValueError(f"v{version}: incomplete {name} timings")
        return _seconds(stats["max_s"], name)

    if transport == "ipc":
        if (
            "nixl_fetch_total" in receiver
            or len(active) != len(cells)
            or any(
                p["fanout"] != 1 or p["published_bytes"] != lane["received_bytes"]
                for p, lane in zip(active, lanes, strict=True)
            )
        ):
            raise ValueError(f"v{version}: invalid IPC transport or shared-rank byte receipts")
        transfer = {"ipc_pack_s": peak(detail.get("ipc_pack_total", {}), len(active), "IPC pack")}
    else:
        if "ipc_pack_total" in detail:
            raise ValueError(f"v{version}: IPC timings on a NIXL transport")
        transfer = {"nixl_fetch_s": peak(receiver.get("nixl_fetch_total", {}), len(cells), "NIXL")}

    reload_s: list[float] = []
    engines = {r["engine"] for r in reloads}
    if len(reloads) != replicas or len(engines) != replicas or not all(engines):
        raise ValueError(f"v{version}: missing or duplicate engine reload")
    for engine in reloads:
        loads = [_seconds(t, "bucket_load_s") for t in engine["bucket_load_s"]]
        if engine["tp_size"] != tp or len(loads) != buckets or not math.isclose(sum(loads), engine["load_s"]):
            raise ValueError(f"v{version}: incomplete engine reload")
        reload_s.append(sum(_seconds(engine[k], k) for k in ("start_s", "load_s", "finish_s")))
    # Each phase is the slowest complete rank/engine total; overlapping phases are NOT additive.
    return {
        "version": version,
        "controller_wall_s": _seconds(detail["controller_wall_s"], "controller_wall_s", positive=True),
        "transport": transport,
        "published_bytes": published,
        "wire_bytes": detail["wire_bytes"],
        "wire_bytes_by_replica": by_replica,
        "coverage": coverage,
        "coverage_fraction": sum(r["sharded_bytes"] for r in coverage) / sum(r["eligible_bytes"] for r in coverage)
        if sharded
        else None,
        "fsdp_gather_gpu_s": peak(detail["fsdp_gather_gpu_total"], detail["cells"], "gather"),
        "tp_projection_gpu_s": peak(detail["tp_projection_gpu_total"], len(active), "projection") if sharded else None,
        **transfer,
        "receiver_fetch_s": peak(receiver["fetch_total"], len(cells), "receiver fetch"),
        "receiver_sink_s": peak(receiver["sink_total"], len(cells), "receiver sink"),
        "vllm_reload_s": max(reload_s),
        "tp_negotiation_s": peak(detail["tp_negotiation"], detail["cells"], "TP negotiation")
        if "tp_negotiation" in detail
        else None,
        **{f"{key}_s": peak(detail[key], detail["cells"], key) for key in ("plan", "coverage", "ready")},
    }


def _resource_stats(root: Path, resources: Row, cfg: Row, cells: int) -> dict[str, float]:
    layout, trainer = resources["rollout_devices"], resources["trainer_devices"]
    rollout = [uid for replica in layout for uid in replica]
    colocated = cfg[PLACEMENT] == "colocated"
    devices = rollout if colocated else [*trainer, *rollout]
    if (
        resources.get("gpu_placement", "disaggregated") != cfg[PLACEMENT]
        or len(layout) != cfg["replicas"]
        or any(len(replica) != cfg["tensor_parallel_size"] for replica in layout)
        or len(trainer) != cells
        or cfg.get("policy_ranks", cells) != cells
        or not all(devices)
        or len(set(devices)) != len(devices)
        or (colocated and trainer != rollout)
        or ((colocated or "device_peaks" in resources) and set(resources.get("device_peaks", {})) != set(devices))
    ):
        raise ValueError(f"{root}: invalid physical GPU membership")
    replicas = resources["replicas"]
    if len(replicas) != cfg["replicas"]:
        raise ValueError(f"{root}: missing replica resources")
    for key in ("requests", "generated_tokens"):
        counts = [_count(r[key], key) for r in replicas]
        mean = sum(counts) / len(counts)
        resources[f"{key}_imbalance_pct"] = 100 * max(abs(c / mean - 1) for c in counts)
    stats: dict[str, float] = {}
    if colocated:
        stats["shared_peak_bytes"] = _count(resources["shared_peak_bytes"], "shared_peak_bytes")
        for phase in HBM_PHASES:
            peak = _count(resources["phase_peak_bytes"].get(phase), f"{phase} peak")
            if peak > stats["shared_peak_bytes"]:
                raise ValueError(f"{root}: {phase} HBM exceeds the whole shared GPU peak")
            stats[f"shared_{phase}_peak_bytes"] = peak
    else:
        for key in ("trainer_peak_bytes", "rollout_peak_bytes"):
            stats[key] = _count(resources[key], key)
    stats["rollout_tokens_per_s"] = sum(r["generated_tokens"] for r in replicas) / _seconds(
        resources["rollout_seconds"], "rollout_seconds", positive=True
    )
    return stats


def _arm(root: Path, sharded: bool, warmup: int) -> Row:
    arm = _manifest(root, sharded)
    cfg = arm["config"]
    colocated = cfg[PLACEMENT] == "colocated"
    logs = _logs(root)
    details = logs["weight_sync_detail"]
    states = root / "grpo/states"
    progress = json.loads((states / "latest-progress.json").read_text())
    start = next(iter(details)) if arm["restored"] else 0
    steps = list(range(start + 1, _count(progress["step"], "step", 0) + 1))
    if list(details) != [start, *steps] or len(steps) <= warmup:
        raise ValueError(f"{root}: nonconsecutive publications or empty steady training window")
    # Restored progress and timing files can include the entire pre-checkpoint history.
    history = [row for row in progress["history"] if row["counted"] and row["step"] > start]
    timings = [json.loads(path.read_text()) for path in sorted((states / "timing").glob("*.json"))]
    timings = [row for row in timings if row["step"] > start]
    if any([row["step"] for row in rows] != steps for rows in (history, timings)):
        raise ValueError(f"{root}: missing, duplicate or stale progress/timing steps")
    samples: list[Row] = []
    for version, (detail,) in details.items():
        reloads = logs["weight_sync_reload"][version]
        sample = _publication(detail, reloads, logs["tp_coverage"][version], cfg)
        profile = {key: detail[key] for key in ("overlap", "slots", "cells", "buckets")}
        (window,) = logs["weight_sync_window"][version]
        profile.update(
            transport=sample["transport"],
            phase_markers="started_at" in window,
            precompute_reference=window.get("precompute_reference", False),
        )
        meta = [bucket["meta"] for bucket in detail["bucket"]]
        profile["bucket_meta_sha256"] = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
        if (
            type(profile["overlap"]) is not bool
            or profile != arm.setdefault("measured", profile)
            or len(meta) != profile["buckets"]
        ):
            raise ValueError(f"{root}: inconsistent measured profile at v{version}")
        engines = sorted(row["engine"] for row in reloads)
        if engines != arm.setdefault("engines", engines):
            raise ValueError(f"{root}: inconsistent reload engines at v{version}")
        pause = _seconds(window["pause_to_resume_s"], "pause_to_resume_s", positive=True)
        if pause < sample["controller_wall_s"]:
            raise ValueError(f"{root}: pause-to-resume window shorter than sync at v{version}")
        sample["pause_to_resume_s"] = pause
        if version == start:
            timing = None
            sample["phase"] = "restored_first" if arm["restored"] else "startup_v0"
        else:
            index = version - start - 1
            record, timing = history[index], timings[index]
            if record["weight_version"] != version - 1:
                raise ValueError(f"{root}: nonsynchronous training at v{version}")
            if not record["collections"]:
                raise ValueError(f"{root}: empty collection at v{version}")
            phases = timing["update_phases_seconds"]
            sample.update(
                phase="warmup" if index < warmup else "steady",
                step_seconds=_seconds(timing["step_seconds"], "step_seconds", positive=True),
                trained_tokens=_count(record["publication"]["train"]["trained_tokens"], "trained_tokens"),
                train_s=_seconds(phases["train"], "train"),
                checkpoint_s=_seconds(phases.get("checkpoint", 0), "checkpoint"),
                collection_s=(
                    _seconds(record["collection_wall_seconds"], "collection_wall_seconds")
                    if "collection_wall_seconds" in record
                    else sum(_seconds(item["seconds"], "collection") for item in record["collections"])
                ),
            )
        if publication_intervals(window, timing, colocated=colocated):
            phases = window["phases_s"]
            if phases["weight_sync"] < sample["controller_wall_s"]:
                raise ValueError(f"{root}: weight_sync phase shorter than controller time at v{version}")
            sample.update(started_at=window["started_at"], phase_finished_at=window["phase_finished_at"])
            sample.update({f"{name}_s": duration for name, duration in phases.items()})
            if colocated:
                sample["handoff_s"] = sum(
                    phases[name] for name in (*BEFORE_TRAIN, *BEFORE_SYNC, *AFTER_SYNC) if name in phases
                )
        samples.append(sample)
    steady = samples[1 + warmup :]
    stats: dict[str, float] = {}
    for key, value in steady[0].items():
        if value is not None and (key.endswith("_s") or key in ("step_seconds", "published_bytes", "wire_bytes")):
            values = sorted(sample[key] for sample in steady)
            stats[f"{key}_p50"] = median(values)
            stats[f"{key}_p95"] = values[math.ceil(0.95 * len(values)) - 1]
    trained = sum(sample["trained_tokens"] for sample in steady)
    seconds = sum(sample["step_seconds"] for sample in steady)
    stats["trained_tokens_per_s"] = trained / seconds
    resources = json.loads((root / "resources.json").read_text())
    if (resources["first_step"], resources["last_step"]) != (steps[warmup], steps[-1]):
        raise ValueError(f"{root}: resource samples and steady window differ")
    stats.update(_resource_stats(root, resources, cfg, arm["measured"]["cells"]))
    phase_counts = Counter(sample["phase"] for sample in samples)
    return {
        **arm,
        "path": str(root),
        "publications": samples,
        "pause_includes_train": colocated,
        "resources": resources,
        "summary": stats,
        "smoke_only": len(steady) <= 2,
        "sample_counts": {key: phase_counts[key] for key in ("startup_v0", "restored_first", "warmup", "steady")},
        "uncounted": [
            {"attempt": r["attempt"], "reason": r["reason"]}
            for r in progress["history"]
            if not r["counted"] and r["weight_version"] >= start
        ],
        "trained_tokens": trained,
        "step_seconds": seconds,
    }


def _compare(a: Row, b: Row, *, scaling: bool = False) -> Row:
    expected, actual = dict(a["config"]), b["config"]
    measured = dict(a["measured"])
    colocated = expected[PLACEMENT] == "colocated"
    if scaling:
        if expected["replicas"] != 1:
            raise ValueError("scaling requires one to two replicas")
        expected.update(replicas=2, rollout_nodes=2 * expected["rollout_nodes"])
        if colocated:
            expected["policy_ranks"] *= 2
            measured["cells"] *= 2
    else:
        expected[TOGGLE] = True
    changed = [
        key
        for key in expected.keys() | actual.keys()
        if key not in expected
        or key not in actual
        or json.dumps(expected[key], sort_keys=True) != json.dumps(actual[key], sort_keys=True)
    ]
    changed.extend(key for key in ("cluster", "restored", "sample_counts") if a[key] != b[key])
    if measured != b["measured"]:
        changed.append("measured")
    if not scaling:
        for key in ("trainer_devices", "rollout_devices"):
            if a["resources"][key] != b["resources"][key]:
                changed.append(key)
    if changed or a["publications"][0]["version"] != b["publications"][0]["version"]:
        raise ValueError(f"incomparable runs: {sorted(changed) or ['initial version']}")
    result: Row = {
        "job_ids": [a["job_id"], b["job_id"]],
        "gpu_placement": expected[PLACEMENT],
        "transport": measured["transport"],
        "policy_ranks": [a["measured"]["cells"], b["measured"]["cells"]],
        "change_pct": {},
        "speedup": {},
        "regressions": [],
    }
    for key, old in a["summary"].items():
        new = b["summary"][key]
        result["change_pct"][key] = 100 * (new / old - 1) if old else None
        throughput = key.endswith("_per_s")
        if "bytes" not in key and old and new:
            result["speedup"][key] = new / old if throughput else old / new
        regressed = new < old if throughput else new > old
        if regressed and not (scaling and key.startswith(("wire_bytes", "published_bytes"))):
            result["regressions"].append(key)
    if scaling and colocated:
        speedup = result["speedup"]["trained_tokens_per_s"]
        rollout_ratio = result["speedup"]["rollout_tokens_per_s"]
        result.update(
            scope="trainer_and_rollout",
            end_to_end_speedup=speedup,
            end_to_end_efficiency=speedup / 2,
            rollout_throughput_ratio=rollout_ratio,
            rollout_throughput_efficiency=rollout_ratio / 2,
        )
    elif scaling:
        speedup = result["speedup"]["rollout_tokens_per_s"]
        result.update(scope="rollout_only", rollout_speedup=speedup, rollout_efficiency=speedup / 2)
    else:
        result["publications"] = []
        for x, y in zip(a["publications"], b["publications"], strict=True):
            if any(
                u["eligible_bytes"] != v["eligible_bytes"] for u, v in zip(x["coverage"], y["coverage"], strict=True)
            ):
                raise ValueError(f"v{x['version']}: TP eligibility changed across experiments")
            if any(v["wire_bytes"] >= u["wire_bytes"] for u, v in zip(x["coverage"], y["coverage"], strict=True)):
                raise ValueError(f"v{x['version']}: no wire reduction on every TP rank")
            result["publications"].append(
                {
                    "version": x["version"],
                    "phase": x["phase"],
                    "wire_reduction_pct": 100 * (1 - y["wire_bytes"] / x["wire_bytes"]),
                    "sync_speedup": x["controller_wall_s"] / y["controller_wall_s"],
                    "sync_reduction_pct": 100 * (1 - y["controller_wall_s"] / x["controller_wall_s"]),
                }
            )
    return result


def report(
    baseline: Path,
    sharded: Path,
    *,
    warmup: int = 1,
    baseline_scaled: Path | None = None,
    sharded_scaled: Path | None = None,
) -> Row:
    _count(warmup, "warmup", 0)
    if (baseline_scaled is None) != (sharded_scaled is None):
        raise ValueError("--baseline-scaled and --sharded-scaled must be provided together")
    a, b = _arm(baseline, False, warmup), _arm(sharded, True, warmup)
    result = {"baseline": a, "sharded": b, "ab": _compare(a, b)}
    if baseline_scaled is not None and sharded_scaled is not None:
        c, d = _arm(baseline_scaled, False, warmup), _arm(sharded_scaled, True, warmup)
        result.update(
            baseline_scaled=c,
            sharded_scaled=d,
            ab_scaled=_compare(c, d),
            scaling={"baseline": _compare(a, c, scaling=True), "sharded": _compare(b, d, scaling=True)},
        )
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "sharded"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-scaled", type=Path)
    parser.add_argument("--warmup", type=int, default=1, help="training updates excluded after initial publication")
    try:
        print(json.dumps(report(**vars(parser.parse_args(argv))), indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Offline report contracts against the real controller's profile format and IPC/NIXL route reconciliation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cosmos_framework.posttrain.comm.weight_pairing import full_tensor_actor_targets
from cosmos_framework.posttrain.control.loop.weight_sync import (
    _reconcile_wire_bytes,
    summarize_weight_apply_timings,
    summarize_weight_push_timings,
)
from cosmos_framework.posttrain.tests.agent_tp_benchmark import main, report

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _detail(
    version: int, replicas: int, sharded: bool, wall: float, full_rank: bool, colocated: bool, tp: int
) -> dict[str, Any]:
    transport = "ipc" if colocated else "nixl"
    routes = full_tensor_actor_targets((1, replicas * tp if colocated else tp), (replicas, tp))
    pushes, receives = [], []
    for (_, rank), targets in routes.items():
        # Fan-out reuses one publication. The slowest gather bucket changes rank.
        sizes = (32 if sharded and not (full_rank and rank == tp - 1) else 80, 16)
        gathers = (0.1, 0.3) if rank % 2 else (0.3, 0.1)
        pushes.append(
            dict(
                version=version,
                replica=0,
                rank=rank,
                host="host",
                active=True,
                sharded=sharded,
                overlap=not colocated,
                slots=1 if colocated else 2,
                transport=transport,
                ipc_pack_s=(0.02, 0.01 * (rank + 1)) if colocated else (None, None),
                published_bytes=sizes,
                bucket_meta=[{"staged_bytes": n} for n in (80, 16)],
                ready_s=0.1,
                plan_s=0.1,
                coverage_s=0.1,
                total_s=wall - 0.1,
                gather_gpu_s=gathers,
                materialize_s=gathers,
                deliver_s=gathers,
                delivery_wait_s=gathers,
                stage_s=gathers,
                fsdp_gather_gpu_s=gathers,
                tp_projection_gpu_s=(0.01, 0.02) if sharded else (None, None),
            )
        )
        for replica, lane in targets:
            receives.append(
                [
                    dict(
                        version=version,
                        replica=replica,
                        rank=lane,
                        bucket=i,
                        received_bytes=size,
                        fetch_s=0.5,
                        sink_s=0.4,
                        transport=transport,
                        nixl_fetch_s=None if colocated else 0.2,
                    )
                    for i, size in enumerate(sizes)
                ]
            )
    detail = summarize_weight_push_timings(pushes)
    detail.update(controller_wall_s=wall, receiver=summarize_weight_apply_timings(receives))
    _reconcile_wire_bytes(detail, routes)
    return detail


def _write(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data))


def _window(
    version: int, wall: float, *, colocated: bool, train: bool, checkpoint: bool, staged: bool
) -> dict[str, Any]:
    phases = {}
    if colocated:
        phases.update(suspend=0.5, sleep_rollout=0.25)
        if not staged or not train:
            phases["onload_trainer"] = 0.75
    if train or not staged:
        phases["train"] = 4 if train else 0
    if checkpoint:
        phases["checkpoint"] = 1.25
    if colocated:
        phases.update(prepare_trainer=0.5, wake_weights=0.5)
    else:
        phases["suspend"] = 0.5
    phases["weight_sync"] = wall
    if colocated:
        phases.update(offload_trainer=0.75, wake_rollout=0.25)
    phases["resume"] = 0.5
    started = now = 1000 * version + 100
    finished = {}
    for key, seconds in phases.items():
        now += seconds
        finished[key] = now
    return dict(
        version=version,
        colocated=colocated,
        precompute_reference=staged,
        phases_s=phases,
        started_at=started,
        phase_finished_at=finished,
        pause_to_resume_s=(sum(phases.values()) if colocated else wall + 1) + 0.123456,
    )


def _run(
    root: Path,
    sharded: bool,
    replicas: int = 1,
    *,
    start: int = 0,
    full_rank: bool = False,
    warmup: int = 1,
    colocated: bool = False,
    legacy: bool = False,
    staged: bool = False,
    tp: int = 8,
) -> Path:
    states = root / "grpo/states"
    (states / "timing").mkdir(parents=True)
    cfg = {
        "model": "checkpoint",
        "code": "revision",
        "image": "image",
        "runtime": "service",
        "trainer": "fsdp8",
        "workload": "input-order",
        "network": "nixl-path",
        "recipe": "gspo",
        "batch": 4,
        "seed": 0,
        "run_dir": str(root),
        "max_weight_staleness": 0,
        "replicas": replicas,
        "rollout_nodes": replicas * (tp // 4),
        "tensor_parallel_size": tp,
        "rl.weight_sync_bucket_bytes": 80,
        "rl.weight_sync_tp_shards": sharded,
    }
    if colocated:
        cfg.update(
            {"grid.gpu_placement": "colocated", "policy_ranks": tp * replicas, "trainer": "fsdp", "network": "fabric"}
        )
    _write(root / "benchmark.json", {"job_id": root.name, "cluster": "cluster", "restored": bool(start), "config": cfg})
    load = [(3, 240), (1, 160)] if replicas == 2 else [(4 // replicas, 400 // replicas)] * replicas
    layout = [[f"engine-{r}-{i}" for i in range(tp)] for r in range(replicas)]
    resources = {
        "first_step": start + warmup + 1,
        "last_step": start + 4,
        "rollout_devices": layout,
        "replicas": [dict(requests=n, generated_tokens=tokens) for n, tokens in load],
        "rollout_seconds": 20 if replicas == 1 else (10 if sharded else 12.5),
    }
    peak = 200 if sharded else 100
    if colocated:
        devices = [gpu for replica in layout for gpu in replica]
        resources.update(
            gpu_placement="colocated",
            trainer_devices=devices,
            device_peaks={gpu: {"used": peak} for gpu in devices},
            shared_peak_bytes=peak,
            phase_peak_bytes={"rollout": 80, "train": peak, "weight_sync": 90},
        )
    else:
        resources.update(
            trainer_devices=[f"policy-{i}" for i in range(tp)], trainer_peak_bytes=peak, rollout_peak_bytes=80
        )
    _write(root / "resources.json", resources)
    history = []
    if start:
        history.append({"counted": True, "step": start})
        _write(states / "timing" / f"{start:06d}.json", {"step": start})
    history.append({"counted": False, "attempt": 1, "weight_version": start, "reason": "every group tied"})
    with (root / "driver.log").open("w") as driver, (root / "reload-workers.log").open("w") as worker:
        for i, wall in enumerate((250, 90, 4, 10, 6)):
            version = start + i
            detail = _detail(version, replicas, sharded, wall / 2 if sharded else wall, full_rank, colocated, tp)
            window = _window(
                version,
                detail["controller_wall_s"],
                colocated=colocated,
                train=bool(i),
                checkpoint=i == 4,
                staged=staged,
            )
            if legacy:
                del detail["transport"], detail["receiver"]["transport"]
                del window["started_at"], window["phase_finished_at"], window["colocated"]
            print("[posttrain|I|r0] benchmark weight_sync_detail", json.dumps(detail), file=driver)
            print("benchmark weight_sync_window", json.dumps(window, sort_keys=True), file=driver)
            for replica in range(replicas):
                loads = [0.1, 0.2 + replica / 10]
                reload = dict(
                    version=version,
                    engine=f"engine-{replica}",
                    tp_size=tp,
                    start_s=0.05,
                    bucket_load_s=loads,
                    load_s=sum(loads),
                    finish_s=0.15,
                )
                print("benchmark weight_sync_reload", json.dumps(reload), file=worker)
                for rank in reversed(range(tp)):
                    coverage = dict(
                        version=version,
                        replica=replica,
                        rank=rank,
                        mode="tp_shards" if sharded else "full",
                        eligible_bytes=80,
                        sharded_bytes=64 if sharded else 0,
                        expert_sharded_bytes=48 if sharded else 0,
                        fallback_reasons=["untraced"],
                    )
                    print("[actor] benchmark tp_coverage", json.dumps(coverage), file=driver)
            if i:
                train = {"trained_tokens": (0, 10000, 300, 100, 100)[i]}
                history.append(
                    dict(
                        step=version,
                        counted=True,
                        weight_version=version - 1,
                        publication={"train": train},
                        collections=[{"seconds": 1, "trained_tokens": 123456}],
                    )
                )
                if i == 4:
                    history[-1]["collection_wall_seconds"] = 1.5
                    history[-1]["collections"].append({"seconds": 1, "trained_tokens": 456})
                started = 1000 * version + 99
                step_seconds = (0, 400, 20, 50, 30)[i] * (1.5 if sharded else 1)
                _write(
                    states / "timing" / f"{version:06d}.json",
                    {
                        "step": version,
                        "started_at": started,
                        "finished_at": started + step_seconds,
                        "step_seconds": step_seconds,
                        "update_phases_seconds": window["phases_s"],
                    },
                )
    _write(states / "latest-progress.json", {"step": start + 4, "history": history})
    return root


def test_cli_full_shard_and_scaling(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--warmup", "1"]
    for arm in ("baseline", "sharded"):
        for suffix, replicas in (("", 1), ("-scaled", 2)):
            root = _run(tmp_path / (arm + suffix), arm == "sharded", replicas)
            args.extend(["--" + root.name, str(root)])
    main(args)
    result = json.loads(capsys.readouterr().out)
    a, b = result["baseline"], result["sharded_scaled"]
    assert a["sample_counts"] == {"startup_v0": 1, "restored_first": 0, "warmup": 1, "steady": 3}
    assert [row["controller_wall_s"] for row in a["publications"][:2]] == [250, 90]
    assert [row["collection_s"] for row in a["publications"][-2:]] == [1, 1.5]
    assert a["uncounted"] == [{"attempt": 1, "reason": "every group tied"}]
    assert a["summary"]["controller_wall_s_p50"] == 6 and a["summary"]["controller_wall_s_p95"] == 10
    assert a["summary"]["pause_to_resume_s_p50"] == 7.123456
    assert a["publications"][0]["pause_to_resume_s"] == 251.123456
    assert a["summary"]["step_seconds_p50"] == 30 and a["summary"]["trained_tokens_per_s"] == 500 / 100
    assert b["summary"]["trained_tokens_per_s"] == 500 / 150
    assert b["summary"]["fsdp_gather_gpu_s_p50"] == pytest.approx(0.4)
    assert b["summary"]["tp_projection_gpu_s_p50"] == pytest.approx(0.03)
    assert not a["pause_includes_train"] and b["measured"]["transport"] == "nixl"
    assert b["summary"]["nixl_fetch_s_p50"] == pytest.approx(0.4)
    assert "ipc_pack_s_p50" not in b["summary"]
    assert b["summary"]["published_bytes_p50"] == 8 * 48  # One NIXL publication feeds both engines.
    assert b["summary"]["vllm_reload_s_p50"] == pytest.approx(0.6)
    assert b["summary"]["wire_bytes_p50"] == 2 * 8 * 48
    assert b["publications"][0]["wire_bytes_by_replica"] == [8 * 48] * 2
    assert b["publications"][0]["coverage_fraction"] == pytest.approx(0.8)
    assert b["resources"]["requests_imbalance_pct"] == 50
    assert result["ab"]["job_ids"] == ["baseline", "sharded"]
    assert result["ab"]["speedup"]["controller_wall_s_p95"] == 2
    assert result["ab"]["change_pct"]["trained_tokens_per_s"] == pytest.approx(-100 / 3)
    assert {"trained_tokens_per_s", "step_seconds_p95", "trainer_peak_bytes"} <= set(result["ab"]["regressions"])
    assert all(
        row["wire_reduction_pct"] == 50 and row["sync_speedup"] == 2 for row in result["ab_scaled"]["publications"]
    )
    assert result["scaling"]["baseline"]["scope"] == "rollout_only"
    assert result["scaling"]["baseline"]["rollout_speedup"] == 1.6
    assert result["scaling"]["baseline"]["rollout_efficiency"] == 0.8
    assert result["scaling"]["sharded"]["rollout_efficiency"] == 1


def test_colocated_cli_compares_both_gpu_cohorts_and_labels_joint_scaling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = []
    for arm in ("baseline", "sharded"):
        for suffix, replicas in (("", 1), ("-scaled", 2)):
            root = _run(tmp_path / (arm + suffix), arm == "sharded", replicas, colocated=True)
            args.extend(["--" + root.name, str(root)])
    main(args)
    result = json.loads(capsys.readouterr().out)
    assert result["ab"]["policy_ranks"] == [8, 8] and result["ab_scaled"]["policy_ranks"] == [16, 16]
    assert result["ab"]["gpu_placement"] == "colocated" and result["ab_scaled"]["transport"] == "ipc"
    assert all(row["wire_reduction_pct"] == 50 for row in result["ab_scaled"]["publications"])
    arm = result["sharded_scaled"]
    assert arm["pause_includes_train"] and arm["measured"]["cells"] == 16
    assert arm["publications"][0]["wire_bytes_by_replica"] == [8 * 48] * 2
    assert "nixl_fetch_s" not in arm["publications"][0]
    stats = arm["summary"]
    assert stats["published_bytes_p50"] == stats["wire_bytes_p50"] == 16 * 48
    assert stats["ipc_pack_s_p50"] == pytest.approx(0.18) and "nixl_fetch_s_p50" not in stats
    assert stats["receiver_sink_s_p50"] == pytest.approx(0.8)
    assert stats["sleep_rollout_s_p50"] == 0.25 and stats["offload_trainer_s_p95"] == 0.75
    assert stats["handoff_s_p50"] == 3 and stats["checkpoint_s_p95"] == 1.25
    assert stats["pause_to_resume_s_p95"] == pytest.approx(5 + 4 + 3 + 1 + 0.123456)
    assert stats["shared_train_peak_bytes"] == stats["shared_peak_bytes"] == 200
    assert stats["shared_rollout_peak_bytes"] == 80 and "trainer_peak_bytes" not in stats
    assert "shared_peak_bytes" in result["ab_scaled"]["regressions"]
    scaling = result["scaling"]["sharded"]
    assert scaling["scope"] == "trainer_and_rollout" and scaling["policy_ranks"] == [8, 16]
    assert scaling["rollout_throughput_ratio"] == 2 and scaling["rollout_throughput_efficiency"] == 1
    assert scaling["end_to_end_speedup"] == 1 and scaling["end_to_end_efficiency"] == 0.5
    assert "rollout_speedup" not in scaling and "rollout_efficiency" not in scaling


@pytest.mark.parametrize("replicas,tp", [(4, 8), (2, 16), (2, 12)])
def test_larger_shared_pools_can_compare_transfers_without_claiming_two_replica_scaling(
    tmp_path: Path, replicas: int, tp: int
) -> None:
    a = _run(tmp_path / "baseline", False, replicas, colocated=True, tp=tp)
    b = _run(tmp_path / "sharded", True, replicas, colocated=True, tp=tp)
    result = report(a, b)
    assert result["ab"]["policy_ranks"] == [replicas * tp] * 2
    for step in result["sharded"]["publications"]:
        assert step["wire_bytes_by_replica"] == [tp * 48] * replicas
    assert "scaling" not in result
    with pytest.raises(ValueError, match="one to two replicas"):
        report(a, b, baseline_scaled=a, sharded_scaled=b)


@pytest.mark.parametrize("colocated", [False, True])
def test_restore_ignores_old_training_records(tmp_path: Path, colocated: bool) -> None:
    a, b = (
        _run(tmp_path / name, sharded, start=8, warmup=0, colocated=colocated, legacy=not colocated)
        for name, sharded in (("a", False), ("b", True))
    )
    arm = report(a, b, warmup=0)["baseline"]
    assert arm["sample_counts"] == {"startup_v0": 0, "restored_first": 1, "warmup": 0, "steady": 4}
    assert arm["publications"][0]["version"] == 8 and arm["trained_tokens"] == 10500


@pytest.mark.parametrize("start", [0, 8])
def test_staged_reference_onloads_policy_only_for_initial_or_restored_publish(tmp_path: Path, start: int) -> None:
    a = _run(tmp_path / "baseline", False, colocated=True, start=start, staged=True)
    b = _run(tmp_path / "sharded", True, colocated=True, start=start, staged=True)
    run = report(a, b)["sharded"]
    first, *updates = run["publications"]
    assert first["version"] == start and first["onload_trainer_s"] > 0 and "train_s" not in first
    assert all(step["train_s"] > 0 and "onload_trainer_s" not in step for step in updates)
    assert run["summary"]["handoff_s_p50"] == first["handoff_s"] - first["onload_trainer_s"]
    with pytest.raises(ValueError, match="measured"):
        report(a, _run(tmp_path / "inline", True, colocated=True, start=start))

    a = _run(tmp_path / "split-baseline", False, start=start, staged=True)
    b = _run(tmp_path / "split-sharded", True, start=start, staged=True)
    split = report(a, b)["sharded"]
    assert split["measured"]["precompute_reference"] and not split["pause_includes_train"]
    for step in split["publications"][1:]:
        finished = step["phase_finished_at"]
        assert finished["train"] < finished["suspend"] < finished["weight_sync"]


def test_scaling_keeps_the_trainer_and_global_workload_fixed(tmp_path: Path) -> None:
    a, b = _run(tmp_path / "a", False), _run(tmp_path / "b", True)
    c, d = _run(tmp_path / "c", False, 2), _run(tmp_path / "d", True, 2)
    for path in (c / "benchmark.json", d / "benchmark.json"):
        manifest = json.loads(path.read_text())
        manifest["config"]["trainer"] = "fsdp16"
        _write(path, manifest)
    with pytest.raises(ValueError, match="trainer"):
        report(a, b, baseline_scaled=c, sharded_scaled=d)


@pytest.mark.parametrize("key", ["model", "seed", "network", "workload", "recipe", "extra_knob"])
def test_refuse_config_drift(tmp_path: Path, key: str) -> None:
    a, b = _run(tmp_path / "a", False), _run(tmp_path / "b", True)
    path = b / "benchmark.json"
    manifest = json.loads(path.read_text())
    manifest["config"][key] = 1 if key == "seed" else "changed"
    _write(path, manifest)
    with pytest.raises(ValueError, match=key):
        report(a, b)


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("duplicate", "duplicate controller"),
        ("rank", "TP rank"),
        ("window_duplicate", "duplicate pause"),
        ("eligibility", "TP eligibility"),
        ("memory_window", "resource samples"),
        ("rank_drift", "rollout_devices"),
        ("expert", "expert coverage"),
        ("full", "wire reduction"),
        ("wire", "wire_bytes"),
        ("overlap", "measured"),
        ("reload", "reload"),
        ("empty", "generated_tokens"),
        ("timing", "timing steps"),
        ("window", "empty steady"),
        ("partial", "provided together"),
    ],
)
def test_refuse_incomplete_measurements(tmp_path: Path, case: str, reason: str) -> None:
    a, b = _run(tmp_path / "a", False, 2), _run(tmp_path / "b", True, 2, full_rank=case == "full")
    path = b / "driver.log"
    lines = path.read_text().splitlines()
    if case == "duplicate":
        lines.append(lines[0])
    elif case == "window_duplicate":
        lines.append(lines[1])
    elif case == "rank_drift":
        resources = json.loads((b / "resources.json").read_text())
        resources["rollout_devices"][-1].reverse()
        _write(b / "resources.json", resources)
    elif case == "memory_window":
        resources = json.loads((b / "resources.json").read_text())
        resources["first_step"] = 1
        _write(b / "resources.json", resources)
    elif case == "rank":
        lines.pop()
    elif case in ("wire", "overlap", "expert", "eligibility"):
        index, key, value = {
            "wire": (0, "wire_bytes", 1),
            "overlap": (0, "overlap", False),
            "expert": (-1, "expert_sharded_bytes", 0),
            "eligibility": (-1, "eligible_bytes", 500),
        }[case]
        prefix, payload = lines[index].split("{", 1)
        lines[index] = prefix + json.dumps({**json.loads("{" + payload), key: value})
    elif case == "reload":
        path = b / "reload-workers.log"
        lines = path.read_text().splitlines()[:-1]
    elif case == "empty":
        resources = json.loads((b / "resources.json").read_text())
        resources["replicas"][1]["generated_tokens"] = 0
        _write(b / "resources.json", resources)
    elif case == "timing":
        (b / "grpo/states/timing/000002.json").unlink()
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match=reason):
        report(a, b, warmup=4 if case == "window" else 1, baseline_scaled=a if case == "partial" else None)


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("trainer_rank", "physical GPU membership"),
        ("both_ranks", "rollout_devices"),
        ("membership", "physical GPU membership"),
        ("policy_ranks", "policy_ranks"),
        ("tp", "tensor_parallel_size"),
        ("pack", "IPC pack"),
        ("transport", "transport"),
        ("receiver", "transport"),
        ("missing_receiver_marker", "transport"),
        ("receipts", "shared-rank byte receipts"),
        ("published", "published_bytes"),
        ("placement", "placement marker"),
        ("handoff", "handoff markers"),
        ("pause", "shorter than suspended phases"),
        ("nixl", "NIXL"),
    ],
)
def test_reject_inconsistent_placement_or_transport_evidence(tmp_path: Path, case: str, reason: str) -> None:
    a = _run(tmp_path / "a", False, colocated=case != "nixl")
    b = _run(tmp_path / "b", True, colocated=case != "nixl")
    if case in ("trainer_rank", "both_ranks", "membership"):
        path = b / "resources.json"
        resources = json.loads(path.read_text())
        if case == "membership":
            resources["device_peaks"].popitem()
        else:
            resources["trainer_devices"].reverse()
            if case == "both_ranks":
                resources["rollout_devices"][0].reverse()
        _write(path, resources)
    elif case in ("policy_ranks", "tp"):
        path = b / "benchmark.json"
        manifest = json.loads(path.read_text())
        manifest["config"]["policy_ranks" if case == "policy_ranks" else "tensor_parallel_size"] = 16
        _write(path, manifest)
    else:
        path = b / "driver.log"
        lines = path.read_text().splitlines()
        index = int(case in ("placement", "handoff", "pause"))
        prefix, payload = lines[index].split("{", 1)
        row = json.loads("{" + payload)
        if case == "pack":
            row["ipc_pack_total"]["n"] -= 1
        elif case == "transport":
            row["transport"] = "nixl"
        elif case == "receiver":
            row["receiver"]["transport"] = "nixl"
        elif case == "missing_receiver_marker":
            del row["receiver"]["transport"]
        elif case == "receipts":
            row["receiver"]["lane"][0]["received_bytes"].reverse()  # Same total, wrong bucket.
        elif case == "published":
            row["published_bytes"] += 1
        elif case == "placement":
            row["colocated"] = False
        elif case == "handoff":
            del row["phase_finished_at"]["wake_weights"]
        elif case == "pause":
            row["pause_to_resume_s"] = row["phases_s"]["weight_sync"] + 1
        else:
            del row["receiver"]["nixl_fetch_total"]
        lines[index] = prefix + json.dumps(row)
        path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match=reason):
        report(a, b)


def test_colocated_scaling_allows_only_cohort_size_to_change(tmp_path: Path) -> None:
    a, b = _run(tmp_path / "a", False, colocated=True), _run(tmp_path / "b", True, colocated=True)
    c, d = _run(tmp_path / "c", False, 2, colocated=True), _run(tmp_path / "d", True, 2, colocated=True)
    for path in (c / "benchmark.json", d / "benchmark.json"):
        manifest = json.loads(path.read_text())
        manifest["config"]["batch"] *= 2
        _write(path, manifest)
    with pytest.raises(ValueError, match="batch"):
        report(a, b, baseline_scaled=c, sharded_scaled=d)

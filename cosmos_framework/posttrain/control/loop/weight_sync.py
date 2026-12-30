# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""THE weight-sync entry point (producer-driven weight channel).

``weight_sync(rollout, policy)`` is the ONE call every training loop makes, whatever the topology.
It drives the role edge's PRODUCER form — ``policy.push_weights(rollout)`` — where the transport
discipline is picked from the bound mover (comm/weight_transfer.py::push_stream_to_peer): STAGED
(Copy/IPC/NIXL) per-bucket push through flat actor-level targets; SharedMover/no-backend stay
byte-free no-ops. The plan is the producer's single source of truth — shipped to
the rollout at the start of each stream — so there is no consumer plan pull and no per-transport
helper to choose.

History: this module once held driver-coordinated helpers and, before the producer-driven flip, drove
the CONSUMER form (``rollout.apply_weights(policy)`` → pull_stream_from_peer). Two load-bearing
invariants carry across every rewrite: every load is drained before a two-phase rollout-wide version
publication, and DRAIN EVERY CELL is ``_drain`` below, owned by ``weight_sync`` itself."""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from cosmos_framework.posttrain.comm.weight_transfer import WEIGHT_SYNC_TIMING_ENV
from cosmos_framework.posttrain.utils.entry import resolve_all, resolve_identical
from cosmos_framework.posttrain.utils.log import logger

if TYPE_CHECKING:
    from cosmos_framework.posttrain.comm.weight_pairing import Cell
    from cosmos_framework.posttrain.roles.rollout.base import Rollout
    from cosmos_framework.posttrain.roles.trainer.base import TrainerProtocol
    from cosmos_framework.posttrain.workers.worker_group import WorkerGroup


def _distribution(values: list[float]) -> dict[str, float | int]:
    """Return latency statistics for one sample: ``p50_s`` is the median (the mean of the two middle
    values of an even-sized sample); ``p90_s``, ``p95_s`` and ``p99_s`` are nearest-rank sample values."""
    if not values:
        return {"n": 0}
    ordered = sorted(float(value) for value in values)
    non_finite = sum(not math.isfinite(value) for value in ordered)
    if non_finite:
        raise ValueError(f"weight-push timing has {non_finite} non-finite duration(s)")

    def percentile(fraction: float) -> float:
        return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]

    return {
        "n": len(ordered),
        "min_s": ordered[0],
        "p50_s": statistics.median(ordered),
        "p90_s": percentile(0.90),
        "p95_s": percentile(0.95),
        "p99_s": percentile(0.99),
        "max_s": ordered[-1],
    }


def _bucket_phase(summary: dict[str, Any], rows: list[dict[str, Any]], phase: str) -> None:
    """Aggregate complete rank totals, never sums of per-bucket percentiles or partial CUDA spans."""
    samples = [row[f"{phase}_s"] for row in rows]
    summary[f"{phase}_total"] = _distribution([sum(values) for values in samples if None not in values])
    for index, bucket in enumerate(summary["bucket"]):
        bucket[phase] = _distribution([values[index] for values in samples if values[index] is not None])


def summarize_weight_push_timings(records: Sequence[dict[str, Any] | None]) -> dict[str, Any]:
    """Aggregate actor-local ``WeightPushTiming`` values without hiding the slowest rank."""
    materialized = [record for record in records if record is not None]
    if not materialized:
        raise ValueError("weight-push timing probe returned no records")
    if len(materialized) != len(records):
        # Every policy cell runs the whole push, idle cells included, so either all record a stream or none does.
        raise ValueError(
            f"{len(records) - len(materialized)} of {len(records)} policy cells recorded no weight-push timing"
        )
    versions = {int(record["version"]) for record in materialized}
    if len(versions) != 1:
        raise ValueError(f"weight-push timing records disagree on version: {sorted(versions)}")
    bucket_counts = (
        {len(record["materialize_s"]) for record in materialized}
        | {len(record["gather_gpu_s"]) for record in materialized}
        | {len(record["deliver_s"]) for record in materialized}
        | {len(record["bucket_meta"]) for record in materialized}
    )
    transports = {record.get("transport") for record in materialized if record.get("active", True)}
    if len(transports) > 1:
        raise ValueError("weight-push timing records disagree on transport")
    transport = next(iter(transports), None)
    measurements: tuple[str, ...] = ("fsdp_gather_gpu_s", "tp_projection_gpu_s", "published_bytes")
    if transport == "ipc":
        measurements += ("ipc_pack_s",)
    detail = any(record.get("published_bytes") for record in materialized)
    if detail:
        bucket_counts.update(len(record.get(key, ())) for record in materialized for key in measurements)
    if len(bucket_counts) != 1:
        raise ValueError(f"weight-push timing records disagree on bucket count: {sorted(bucket_counts)}")
    bucket_count = bucket_counts.pop()
    modes = {bool(record.get("overlap", False)) for record in materialized}
    if len(modes) != 1:
        raise ValueError("weight-push timing records disagree on overlap mode")
    overlap = modes.pop()
    depths = {int(record.get("slots", 1)) for record in materialized}
    if len(depths) != 1:
        raise ValueError(f"weight-push timing records disagree on slot depth: {sorted(depths)}")
    if overlap and any(
        len(record.get(key, ())) != bucket_count for record in materialized for key in ("stage_s", "delivery_wait_s")
    ):
        raise ValueError("overlapped weight-push timing records have incomplete stage/wait timings")
    bucket_meta = list(materialized[0]["bucket_meta"])
    if any(list(record["bucket_meta"]) != bucket_meta for record in materialized[1:]):
        raise ValueError("weight-push timing records disagree on bucket metadata")
    slowest = max(materialized, key=lambda record: float(record["total_s"]))
    summary: dict[str, Any] = {
        "version": versions.pop(),
        "overlap": overlap,
        "slots": depths.pop(),
        "phases_additive": not overlap,
        "cells": len(materialized),
        "buckets": bucket_count,
        "plan": _distribution([record["plan_s"] for record in materialized]),
        "coverage": _distribution([record["coverage_s"] for record in materialized]),
        "ready": _distribution([record["ready_s"] for record in materialized]),
        "total": _distribution([record["total_s"] for record in materialized]),
        "slowest": {
            "rank": int(slowest["rank"]),
            "host": str(slowest["host"]),
            "total_s": float(slowest["total_s"]),
        },
        "bucket": [],
    }
    if any(record.get("tp_negotiation_s") is not None for record in materialized):
        if any(record.get("tp_negotiation_s") is None for record in materialized):
            raise ValueError("incomplete TP shard negotiation timings")
        summary["tp_negotiation"] = _distribution([record["tp_negotiation_s"] for record in materialized])
    for index in range(bucket_count):
        gather = [
            float(record["gather_gpu_s"][index]) for record in materialized if record["gather_gpu_s"][index] is not None
        ]
        summary["bucket"].append(
            {
                "index": index,
                "meta": bucket_meta[index],
                "materialize": _distribution([record["materialize_s"][index] for record in materialized]),
                "gather_gpu": _distribution(gather),
                "deliver": _distribution([record["deliver_s"][index] for record in materialized]),
            }
        )
    if overlap:
        for index, bucket in enumerate(summary["bucket"]):
            bucket["stage"] = _distribution([record["stage_s"][index] for record in materialized])
            bucket["delivery_wait"] = _distribution([record["delivery_wait_s"][index] for record in materialized])
    if detail:
        # Compact arrays indexed by bucket; the full plan metadata remains shared across all ranks.
        fields = ("replica", "rank", "host", "active", "sharded", *measurements)
        summary["producer"] = [{key: record[key] for key in fields} for record in materialized]
        _bucket_phase(summary, materialized, "fsdp_gather_gpu")
        _bucket_phase(summary, materialized, "tp_projection_gpu")
        active = [record for record in materialized if record["active"]]
        if transport is not None:
            summary["transport"] = transport
        if transport == "ipc":
            _bucket_phase(summary, active, "ipc_pack")
        if any(size is not None for record in active for size in record["published_bytes"]):
            for index, bucket in enumerate(summary["bucket"]):
                sizes = [record["published_bytes"][index] for record in active]
                if None in sizes:
                    raise ValueError(f"weight bucket {index} has incomplete publication byte measurements")
                bucket["published_bytes"] = sum(sizes)
            summary["published_bytes"] = sum(bucket["published_bytes"] for bucket in summary["bucket"])
    return summary


def summarize_weight_apply_timings(records: list[list[dict[str, Any]] | None]) -> dict[str, Any] | None:
    """Aggregate receiver-local ``BucketApplyTiming`` lists per bucket; lanes that loaded nothing are skipped."""
    lanes = [record for record in records if record]
    if not lanes:
        return None
    bucket_count = len(lanes[0])
    if any([int(bucket["bucket"]) for bucket in lane] != list(range(bucket_count)) for lane in lanes):
        raise ValueError("weight-apply timing records disagree on bucket order or count")
    summary: dict[str, Any] = {"lanes": len(lanes), "bucket": [{"index": index} for index in range(bucket_count)]}
    for phase in ("fetch", "sink"):
        key = f"{phase}_s"
        _bucket_phase(summary, [{key: [row[key] for row in lane]} for lane in lanes], phase)
    if any(row.get("received_bytes") is not None for lane in lanes for row in lane):
        versions = {row["version"] for lane in lanes for row in lane}
        if len(versions) != 1 or None in versions:
            raise ValueError("weight-apply timing records disagree on version")
        summary["version"] = versions.pop()
        transports = {
            row.get("transport", "nixl" if row.get("nixl_fetch_s") is not None else None)
            for lane in lanes
            for row in lane
        }
        if transports not in ({"ipc"}, {"nixl"}):
            raise ValueError("weight-apply timing records disagree on transport")
        transport = summary["transport"] = transports.pop()
        fields = ("received_bytes", "nixl_fetch_s") if transport == "nixl" else ("received_bytes", "fetch_s", "sink_s")
        summary["lane"] = []
        for lane in lanes:
            cells = {(row["replica"], row["rank"]) for row in lane}
            if len(cells) != 1 or any(
                row.get("received_bytes") is None or (row.get("nixl_fetch_s") is not None) != (transport == "nixl")
                for row in lane
            ):
                raise ValueError(f"inconsistent or incomplete {transport} measurements for rollout cells {cells}")
            replica, rank = cells.pop()
            summary["lane"].append(
                {
                    "replica": replica,
                    "rank": rank,
                    **{key: tuple(row[key] for row in lane) for key in fields},
                }
            )
        if transport == "nixl":
            _bucket_phase(summary, summary["lane"], "nixl_fetch")
    return summary


def _reconcile_wire_bytes(summary: dict[str, Any], routes: dict[Cell, tuple[Cell, ...]] | None) -> None:
    """Match each accepted payload to its publication using bind's actual route, not a TP estimate."""
    receiver = summary.get("receiver", {})
    lanes = receiver.get("lane", [])
    if "published_bytes" not in summary and not lanes:
        return
    if receiver.get("version") != summary["version"] or "published_bytes" not in summary:
        raise ValueError("missing or stale weight byte measurements")
    transport = receiver["transport"]
    if summary.get("transport", transport) != transport:
        raise ValueError("weight producer and receiver disagree on transport")
    summary["transport"] = transport
    senders = {(row["replica"], row["rank"]): row for row in summary["producer"]}
    pending = {(row["replica"], row["rank"]): row for row in lanes}
    if len(senders) != summary["cells"] or len(pending) != len(lanes):
        raise ValueError("duplicate weight timing coordinates")
    if routes is not None and routes.keys() != senders.keys():
        raise ValueError("weight timing coordinates disagree with policy routes")
    for cell, sender in senders.items():
        targets = routes[cell] if routes is not None else (cell,)
        if bool(targets) != sender["active"] or (not targets and any(sender["published_bytes"])):
            raise ValueError(f"{transport} activity disagrees with policy cell {cell} targets {targets}")
        for target in targets:
            lane = pending.pop(target, None)
            if lane is None:
                raise ValueError(f"missing or duplicate {transport} receipt for rollout cell {target}")
            for index, (sent, received) in enumerate(
                zip(sender["published_bytes"], lane["received_bytes"], strict=True)
            ):
                if sent != received:
                    raise ValueError(
                        f"{transport} {cell} -> {target} bucket {index}: published {sent}, received {received} bytes"
                    )
    if pending:
        raise ValueError(f"unexpected {transport} receipts for rollout cells {sorted(pending)}")
    for cell, sender in senders.items():
        sender["fanout"] = len(routes[cell]) if routes is not None else 1
    # A NIXL ObjectRef can fan out. Count accepted payloads once per lane; IPC shares a mapping,
    # so wire_bytes is a logical payload size, not measured NIC or GPU-link traffic.
    for index, bucket in enumerate(summary["bucket"]):
        bucket["wire_bytes"] = sum(lane["received_bytes"][index] for lane in lanes)
        bucket["planned_bytes"] = bucket["meta"]["staged_bytes"] * len(lanes)
    for key in ("wire_bytes", "planned_bytes"):
        summary[key] = sum(bucket[key] for bucket in summary["bucket"])


def _emit_weight_push_timings(
    policy: Any, rollout: Any = None, *, controller_wall_s: float | None = None, expected_version: int | None = None
) -> None:
    if os.environ.get(WEIGHT_SYNC_TIMING_ENV) != "1":
        return
    try:
        weight_push_timing = getattr(policy, "weight_push_timing", None)
        if not callable(weight_push_timing):
            raise TypeError(f"{type(policy).__name__} exposes no weight_push_timing()")
        records = resolve_all(weight_push_timing())
        # Shared-model and no-backend publication moves no bytes, so no producer records a stream.
        if all(record is None for record in records):
            return
        summary = summarize_weight_push_timings(records)
        if expected_version is not None and summary["version"] != expected_version:
            raise ValueError(
                f"weight-push timing version {summary['version']} differs from committed {expected_version}"
            )
        if controller_wall_s is not None:
            summary["controller_wall_s"] = controller_wall_s
    except Exception as error:  # noqa: BLE001 -- opt-in diagnostics run after publication; never end the step
        logger.warning("%s=1, but the weight-sync timing summary was skipped: %r", WEIGHT_SYNC_TIMING_ENV, error)
        return
    weight_apply_timing = getattr(rollout, "weight_apply_timing", None)
    if callable(weight_apply_timing):
        try:
            receiver = summarize_weight_apply_timings(resolve_all(weight_apply_timing()))
            if receiver is not None:
                summary["receiver"] = receiver
            routes = getattr(_instance_attribute(policy, "_backend"), "weight_routes", None)
            _reconcile_wire_bytes(summary, routes)
        except Exception as error:  # noqa: BLE001 -- a receiver-side gap must not drop the producer summary
            logger.warning("%s=1, but receiver timing or byte reconciliation failed: %r", WEIGHT_SYNC_TIMING_ENV, error)
    logger.info("benchmark weight_sync_detail %s", json.dumps(summary, sort_keys=True, separators=(",", ":")))


def weight_sync(
    rollout: "WorkerGroup | Rollout",
    policy: "WorkerGroup | TrainerProtocol",
    *,
    validation_step: int | None = None,
    verify_replica_values: bool = False,
) -> None:
    """THE weight-sync entry point — use this in every training loop, whatever the topology.

        weight_sync(rollout, policy)   # producer-driven: policy.push_weights(rollout)

    Arguments are the ROLES, not payloads: normally the two bound WorkerGroups (every example), or
    the plain role bodies for in-process use (CPU tests / no grid) — anything satisfying the
    Rollout/Trainer protocols. WeightPayload never appears at this surface; it is the per-bucket
    internal wire format between stage_bucket and apply_bucket.

    One call, transport- and backend-agnostic: it drives the role edge's PRODUCER form
    (``policy.push_weights(rollout)`` → comm/weight_transfer.py::push_stream_to_peer), which already
    dispatches on the bound mover — STAGED (Copy/IPC/NIXL) per-bucket push plus unequal-pool routing,
    SharedMover/no-backend byte-free confirmation — and works for plain bodies (returns None), the
    local backend (Handles, unwrapped), and the Ray grid (CollectiveHandle). The drain lives HERE, not
    in user code: it is REQUIRED on the grid (_Host.invoke blocks the actor while
    resolving nested-ref args, so an undrained follow-up task at the policy WG can deadlock the push)
    and a no-op elsewhere.

    Shape/transport safety belongs to bind. Equal-product placement uses the flat-index route;
    unequal products require a disaggregated NIXL WEIGHT edge whose total flat actor route explicitly
    marks active and idle policy cells. The blocking full_tensor on every policy actor keeps the FSDP
    collective aligned; each rollout actor receives one direct full-tensor stream before this
    function's global prepare/commit publication.

    Args:
        rollout: the weight CONSUMER — the bound rollout WorkerGroup (normal) or a plain `Rollout`
            body (in-process); the policy pushes each bucket into it and this controller publishes
            ``_weight_version`` after the global barrier.
        policy: the weight PRODUCER — the bound trainer WorkerGroup or a plain ``TrainerProtocol``
            body whose
            current weights are pushed; ``policy.push_weights(rollout)`` drives the per-bucket stream.
        verify_replica_values: when R2R is enabled, require an exact-byte digest match between the
            source and every rollout replica after broadcast. Intended for the initial sync only;
            the default keeps steady-state sync free of the extra device-to-host digest pass.
    """
    started = time.perf_counter() if os.environ.get(WEIGHT_SYNC_TIMING_ENV) == "1" else None
    if not isinstance(verify_replica_values, bool):
        raise TypeError(f"verify_replica_values must be bool, got {verify_replica_values!r}")
    uses_replica_broadcast = _uses_replica_broadcast(rollout)
    if verify_replica_values and not uses_replica_broadcast:
        raise ValueError("verify_replica_values requires rollout replica broadcast to be enabled")
    iteration = getattr(policy, "iteration", None)
    producer_version = (
        int(resolve_identical(iteration(), operation="policy weight-sync iteration"))
        if callable(iteration)
        else (int(validation_step) if validation_step is not None else None)
    )
    if producer_version is not None:
        from cosmos_framework.posttrain.utils.dist import rank_identical

        producer_version = int(rank_identical(producer_version, "policy weight-sync iteration"))
    if validation_step is not None and producer_version != int(validation_step):
        raise RuntimeError(
            f"weight sync expected validation step {validation_step}, but policy reports {producer_version}"
        )

    if producer_version is None and uses_replica_broadcast:
        raise RuntimeError("P2R+R2R weight sync requires the policy to expose a concrete weight version")
    _drain(policy.push_weights(rollout))
    if producer_version is None:
        return
    if uses_replica_broadcast:
        if verify_replica_values:
            _drain(rollout.broadcast_live_weights(producer_version, verify_values=True))
        else:
            _drain(rollout.broadcast_live_weights(producer_version))
    from cosmos_framework.posttrain.utils.dist import raise_if_any_rank_failed

    confirmation_error: BaseException | None = None
    try:
        confirm_weight_version(rollout, policy, producer_version)
    except BaseException as error:  # noqa: BLE001 -- local ranks must advance together
        confirmation_error = error
    raise_if_any_rank_failed(confirmation_error, "rollout weight-version publication")
    if started is not None:
        # End after prepare + commit, before diagnostic RPCs, aggregation and logging.
        _emit_weight_push_timings(
            policy, rollout, controller_wall_s=time.perf_counter() - started, expected_version=producer_version
        )


def suspend_generation(rollout: "WorkerGroup | Rollout") -> None:
    """Close generation before a weight stream (on a shared card, before ``sleep_rollout``).

    A rollout whose service runs outside its actor's RPC thread (agent serving) must fence its active sessions or generation requests
    before the first weight bucket; in-process rollouts treat this as a no-op. Two phases: admission
    closes and the configured drain completes on every lane before any engine pauses, so a refused
    suspend leaves every engine serving the sessions still running, under closed admission.
    """
    resolve_all(rollout.close_admission())
    resolve_all(rollout.pause_engines())


def resume_generation(rollout: "WorkerGroup | Rollout") -> int | None:
    """Serve the committed weights on every lane, then reopen admission (after ``wake_rollout`` on a
    shared card). Returns the one version every lane serves; ``None`` for in-process rollouts."""
    versions = set(resolve_all(rollout.resume_engines()))
    if len(versions) != 1:
        raise RuntimeError(f"rollout lanes resumed different weight versions: {sorted(versions, key=str)}")
    resolve_all(rollout.open_admission())
    return versions.pop()


def confirm_weight_version(rollout: Any, policy: Any, model_step: int) -> None:
    """Prepare every rollout lane, then publish one version only after the prepare barrier."""
    producer_identity_fn = getattr(policy, "shared_weight_identity", None)
    if not callable(producer_identity_fn):
        raise RuntimeError("weight publication requires policy weight-identity verification")

    producer_identity = producer_identity_fn()
    identities = resolve_all(producer_identity)
    if not identities:
        raise RuntimeError("policy weight-identity verification returned no rank values")
    if all(identity is None for identity in identities):
        routed_identity: Any = None
    elif any(identity is None for identity in identities):
        raise RuntimeError("policy ranks disagree on whether validation uses a shared weight edge")
    elif hasattr(producer_identity, "shape"):
        producer_shape = tuple(producer_identity.shape)
        consumer_shape = (int(getattr(rollout, "replicas", 1)), int(getattr(rollout, "ranks", 1)))
        if producer_shape != consumer_shape:
            raise RuntimeError(
                "shared validation weight identity requires matching policy/rollout meshes; "
                f"got policy={producer_shape}, rollout={consumer_shape}"
            )
        routed_identity = producer_identity
    else:
        if len(identities) != 1:
            raise RuntimeError("non-mesh policy weight identity returned multiple rank values")
        routed_identity = identities[0]
    publish_weight_version(rollout, model_step, producer_identity=routed_identity)


def r2r_weight_sync(rollout: Any, *, model_step: int, verify_replica_values: bool = False) -> None:
    """Independently broadcast one loaded rollout replica and publish the resulting version.

    This is the eval/bootstrap surface: load the source replica by any engine-supported mechanism,
    then call the same live-tensor R2R operation used by optional online P2R+R2R weight sync.
    """
    if not _uses_replica_broadcast(rollout):
        raise RuntimeError("rollout replica broadcast is not enabled by placement")
    if not isinstance(verify_replica_values, bool):
        raise TypeError(f"verify_replica_values must be bool, got {verify_replica_values!r}")
    if verify_replica_values:
        _drain(rollout.broadcast_live_weights(int(model_step), verify_values=True))
    else:
        _drain(rollout.broadcast_live_weights(int(model_step)))
    publish_weight_version(rollout, int(model_step), producer_identity=None)


def publish_weight_version(rollout: Any, model_step: int, *, producer_identity: Any) -> None:
    """Prepare every rollout lane, then publish one version only after the prepare barrier."""
    prepare = getattr(rollout, "prepare_weight_version", None)
    commit = getattr(rollout, "commit_weight_version", None)
    if not callable(prepare) or not callable(commit):
        raise RuntimeError("rollout does not expose two-phase weight-version publication")
    # Phase 1 is read-only. If any lane is missing its complete-stream readiness marker, resolve_all
    # drains every already-submitted check and raises before a single lane advertises the version.
    from cosmos_framework.posttrain.utils.dist import raise_if_any_rank_failed

    preparation_error: BaseException | None = None
    try:
        resolve_all(prepare(model_step, producer_identity))
    except BaseException as error:  # noqa: BLE001 -- torchrun ranks must decide before commit
        preparation_error = error
    raise_if_any_rank_failed(preparation_error, "rollout weight-version prepare")

    commit_error: BaseException | None = None
    try:
        resolve_all(commit(model_step))
    except BaseException as error:  # noqa: BLE001 -- converge a contract violation
        commit_error = error
    raise_if_any_rank_failed(commit_error, "rollout weight-version commit")


def _instance_attribute(obj: Any, name: str) -> Any:
    """Read an instance attribute without letting a proxy fabricate one.

    `WorkerGroup.__getattr__` turns ANY unknown name into a body-method lambda, so plain
    `getattr(wg, "_weight_broadcast_spec", None)` returns a function rather than None on every
    WorkerGroup. Probing with `getattr` therefore reports "replica broadcast is bound" for every
    unbound (local/torchrun) rollout, which sends `weight_sync` down the R2R branch and fails the
    first sync with "rollout replica broadcast is not bound". Reading `__dict__` is the only probe
    a proxy cannot answer.
    """
    return getattr(obj, "__dict__", {}).get(name)


def _uses_replica_broadcast(rollout: Any) -> bool:
    """Read the bind-owned mode flag without issuing a fabricated WorkerGroup method call.

    The local backend never binds R2R — `bind_device_groups` rejects `weight_sync_r2r_broadcast`
    unless the backend is Ray — so an unbound rollout is correctly reported as not broadcasting.
    """
    backend = _instance_attribute(rollout, "_backend")
    if backend is not None:
        return bool(getattr(backend, "weight_broadcast_enabled", False))
    return _instance_attribute(rollout, "_weight_broadcast_spec") is not None


def _drain(handle: object) -> None:
    """Block until EVERY cell of a role call finishes. A GridBackend WorkerGroup submit returns a
    CollectiveHandle spanning all (replica, rank) cells; its ``.result()`` resolves only
    rank-0/replica-0, so a multi-rank sync could return while other ranks are still pushing/loading
    weights — the next generate/train would then race partially-loaded weights (or hide a non-root
    failure). The shared all-settled resolver consumes ``as_completed()`` when available, so an
    early failed lane cannot return while a later already-submitted weight mutation is still running.
    It falls back to ``.all()`` only for legacy/fake handles and to ``.result()`` for a single-cell
    future; a plain-body call returns None (nothing to drain)."""
    resolve_all(handle)

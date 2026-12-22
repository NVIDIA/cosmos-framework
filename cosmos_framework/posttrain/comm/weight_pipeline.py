# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Lookahead pipelines for producer-driven, staged weight publication."""

from __future__ import annotations

import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from cosmos_framework.posttrain.utils.dist import collective_device, rank_max_count, run_rank_converged
from cosmos_framework.posttrain.utils.profile import GpuSpan


@dataclass
class BucketTiming:
    """Keep scalar publication sizes and CUDA events only, never payloads or RDT leases."""

    gather: GpuSpan = field(default_factory=GpuSpan)
    fsdp_gather: GpuSpan | None = None  # Only projected slots need a narrower span than gather.
    projections: list[GpuSpan] = field(default_factory=list)
    published_bytes: int | None = 0  # Idle producer; None means the mover does not measure bytes.
    transport: str | None = None
    ipc_pack_s: float | None = None

    def projection(self) -> GpuSpan:
        span = GpuSpan()
        self.projections.append(span)
        return span

    def projection_seconds(self) -> float | None:
        # Manual serial peers project once per target. Never report a partial sum of pending events.
        if not self.projections:
            return None
        total = 0.0
        for span in self.projections:
            duration = span.seconds()
            if duration is None:
                return None
            total += duration
        return total

    def record_publish(self, mover: Any, payload: Any) -> None:
        size = getattr(mover, "last_published_bytes", None)
        if size is not None:
            self.transport = payload.transport
            # Native IPC has exactly one colocated target and one pack per bucket.
            self.ipc_pack_s = getattr(mover, "last_ipc_pack_s", None)
        self.published_bytes = None if size is None or self.published_bytes is None else self.published_bytes + size


@dataclass
class PipelineTiming:
    materialize_s: list[float] = field(default_factory=list)
    buckets: list[BucketTiming] = field(default_factory=list)
    deliver_s: list[float] = field(default_factory=list)
    stage_s: list[float] = field(default_factory=list)
    wait_s: list[float] = field(default_factory=list)


def _stage(backend: Any, state: dict | None, version: int, timing: BucketTiming) -> Any:
    if state is None:
        raise RuntimeError("weight bucket source released before staging")
    if backend.shard_plan is not None:
        payload = backend.stage_bucket_state(state, version=version, projection_span=timing.projection())
    else:
        payload = backend.stage_bucket_state(state, version=version)
    timing.record_publish(backend.mover, payload)
    return payload


def push_pipelined_buckets(model: Any, backend: Any, peers: tuple[Any, ...], version: int) -> PipelineTiming:
    """Gather i+1 while receivers consume i; never reuse staging before their ACK.

    All collectives stay on the calling thread. Legacy movers combine previous delivery and
    next submission in one converged step; transactional receivers also converge staging
    before submission because their loads may enter TP collectives. The final delivery
    has its own check, and the pending call is drained even if a gather fails.
    Keep both the source dictionary and payload alive through the drain: staged movers
    may retain source storage, and NIXL payload references themselves own a read lease.
    At most two materialized buckets and one staged payload are live per producer.
    """
    timing = PipelineTiming()

    def materialize(index: int, bucket: BucketTiming) -> dict:  # returns values: [*wire_shape]
        def gather() -> dict:  # returns values: [*wire_shape]
            with bucket.gather:
                return backend.materialize_bucket(model, index)  # values: [*wire_shape]

        started = time.perf_counter()
        result = run_rank_converged(
            gather, f"weight bucket {index} full-tensor materialization"
        )  # values: [*wire_shape]
        timing.materialize_s.append(time.perf_counter() - started)
        timing.buckets.append(bucket)
        return result

    state: dict | None = None  # values: [*wire_shape], retained while delivery is pending
    payload: Any = None
    pending: Any = None
    pending_index: int | None = None
    submitted_at = 0.0

    def drain() -> None:
        nonlocal state, payload, pending, pending_index
        if pending_index is None:
            return
        pending_index = None
        wait_started = time.perf_counter()
        try:
            if pending is not None:
                pending.result()
        finally:
            # Release the read lease before the next stage reuses the transfer buffer.
            pending, payload, state = None, None, None
            drained_at = time.perf_counter()
            timing.wait_s.append(drained_at - wait_started)
            # This is submission-to-drain wall time, NOT an additive phase or exact
            # receiver duration: the remote call may finish before the gather does.
            timing.deliver_s.append(drained_at - submitted_at)

    try:
        for index in range(backend.bucket_count()):
            bucket = BucketTiming()
            next_state = materialize(index, bucket)  # values: [*wire_shape]

            def stage() -> None:
                nonlocal state, payload, submitted_at
                state = next_state  # values: [*wire_shape]
                submitted_at = time.perf_counter()
                if peers:
                    payload = _stage(backend, state, version, bucket)
                if not getattr(backend.mover, "retains_source", True):
                    state = None

            def submit() -> None:
                nonlocal pending, pending_index
                # An idle cell still records one delivery per bucket, so every cell reports the same shape.
                pending_index = index
                if peers:
                    pending = peers[0].call_async("apply_bucket", payload, index)

            if hasattr(backend.mover, "publication_session"):
                # Native loads may enter TP collectives. All ranks must finish packing before
                # any receiver starts; preserve the existing combined check for legacy movers.
                run_rank_converged(drain, f"weight bucket {index} previous delivery")
                run_rank_converged(stage, f"weight bucket {index} staging")
                next_state = None  # Native staging owns a copy; release the source before RPC.
                run_rank_converged(submit, f"weight bucket {index} submission")
            else:

                def advance() -> None:
                    drain()
                    stage()
                    submit()

                run_rank_converged(advance, f"weight bucket {index} previous delivery/submission")
                next_state = None
            # Previous delivery wait is measured separately; stage includes shared error checks.
            timing.stage_s.append(time.perf_counter() - submitted_at)
        run_rank_converged(drain, "weight final bucket delivery")
    finally:
        # A failed gather or shared check may leave another rank's next delivery in flight.
        try:
            drain()
        finally:
            # A retained stage closure can otherwise pin a view after a failed projection.
            next_state = state = None
    return timing


def push_slotted_buckets(model: Any, backend: Any, peers: tuple[Any, ...], version: int) -> PipelineTiming:
    """Gather each bucket straight into a ring slot while earlier slots are being loaded.

    Bucket i is all-gathered into slot ``i % slots`` of the mover's exported buffer and submitted;
    that slot is gathered into again only after the receiver ACKs bucket ``i - slots + 1``. One slot
    is serial publication, two overlap the next gather with the previous load, and deeper rings let
    the receiver queue further behind the producer. All collectives stay on the calling thread, and
    the producer waits for every submitted delivery before it returns or raises, because the
    receivers read memory the producer owns.
    """
    from cosmos_framework.posttrain.comm.gather_into import SendScratch

    slots = backend.slots
    timing = PipelineTiming()
    scratch = SendScratch()
    inflight: deque[tuple[Any, float]] = deque()  # (receiver future or None, submitted_at), in bucket order

    def drain_oldest() -> None:
        future, submitted_at = inflight.popleft()
        wait_started = time.perf_counter()
        try:
            if future is not None:
                future.result()
        finally:
            drained_at = time.perf_counter()
            timing.wait_s.append(drained_at - wait_started)
            # Submission-to-drain wall time, NOT an additive phase or exact receiver duration.
            timing.deliver_s.append(drained_at - submitted_at)

    def drain_to(limit: int) -> None:
        while len(inflight) > limit:
            drain_oldest()

    views: dict | None = None  # values: [*wire_shape], the next bucket's destination

    def acquire(index: int) -> None:
        nonlocal views
        views = backend.stage_bucket_target(model, index, index % slots, bool(peers))

    try:
        bucket_count = backend.bucket_count()
        # Target setup can fail on one rank alone; it converges before any rank enters a collective.
        run_rank_converged(lambda: acquire(0), "weight bucket 0 slot setup")
        for index in range(bucket_count):
            slot = index % slots
            bucket = BucketTiming()

            def gather() -> None:
                nonlocal views
                with bucket.gather:
                    backend.gather_bucket_into(model, index, views, scratch, timing=bucket)
                views = None

            started = time.perf_counter()
            run_rank_converged(gather, f"weight bucket {index} gather into slot {slot}")
            timing.materialize_s.append(time.perf_counter() - started)
            timing.buckets.append(bucket)

            def submit() -> None:
                submitted_at = time.perf_counter()
                future = None
                if peers:
                    payload = backend.publish_bucket_slot(slot, version)
                    bucket.record_publish(backend.mover, payload)
                    future = peers[0].call_async("apply_bucket", payload, index)
                inflight.append((future, submitted_at))
                timing.stage_s.append(time.perf_counter() - submitted_at)

            def settle() -> None:
                # Free the slot the next bucket gathers into, then set it up, before its collective starts.
                drain_to(slots - 1)
                if index + 1 < bucket_count:
                    acquire(index + 1)

            if slots > 1:
                # Every delivery drained here was submitted in an earlier converged step.
                def advance() -> None:
                    submit()
                    settle()

                run_rank_converged(advance, f"weight bucket {index} submission")
            else:
                # A single slot would drain the bucket just submitted, whose receiver may be waiting
                # on a rank that failed to submit: converge the submission first.
                run_rank_converged(submit, f"weight bucket {index} submission")
                run_rank_converged(settle, f"weight bucket {index} delivery")
        run_rank_converged(lambda: drain_to(0), "weight final bucket delivery")
    finally:
        # A failed gather or shared check may leave deliveries in flight on this rank.
        while inflight:
            with suppress(Exception):
                drain_oldest()
    return timing


def push_serial_buckets(model: Any, backend: Any, peers: tuple[Any, ...], version: int) -> PipelineTiming:
    """Publish serially, dropping each full bucket before gathering the next one."""
    import torch
    import torch.distributed as dist

    from cosmos_framework.posttrain.comm.weight_transfer import _resolved

    timing = PipelineTiming()
    device = collective_device() if dist.is_initialized() else torch.device("cpu")
    target_count = rank_max_count(len(peers), device)
    for index in range(backend.bucket_count()):
        bucket = BucketTiming()

        def gather() -> dict:  # values: [*wire_shape]
            # The all-gather only makes the current stream wait; the host returns as soon as
            # work is launched. The span measures device time; convergence absorbs that work.
            with bucket.gather:
                return backend.materialize_bucket(model, index)  # values: [*wire_shape]

        started = time.perf_counter()
        state = run_rank_converged(
            gather, f"weight bucket {index} full-tensor materialization"
        )  # values: [*wire_shape]
        materialized_at = time.perf_counter()

        # Every producer, including idle ranks, converges packing before receiver TP collectives.
        for target_index in range(target_count):
            target = peers[target_index] if target_index < len(peers) else None
            try:
                payload = run_rank_converged(
                    lambda: _stage(backend, state, version, bucket) if target is not None else None,
                    f"weight bucket {index} target {target_index} staging",
                )
            finally:
                # A single-target mover that owns its payload needs no full gather during delivery.
                if target_count == 1 and not getattr(backend.mover, "retains_source", True):
                    state = None
            try:
                run_rank_converged(
                    lambda: _resolved(target.apply_bucket(payload, index)) if target is not None else None,
                    f"weight bucket {index} target {target_index} delivery",
                )
            finally:
                # Release the RDT read lease before another stage reuses the fabric buffer.
                payload = None
        timing.materialize_s.append(materialized_at - started)
        timing.deliver_s.append(time.perf_counter() - materialized_at)
        timing.buckets.append(bucket)
        # Assignment evaluates its RHS before rebinding: explicitly drop bucket i before
        # materializing i+1 to avoid two full buckets of peak memory in serial publication.
        state = None
    return timing

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The training proxy's weight publication transaction. Only CUDA-IPC descriptors cross HTTP."""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response

from cosmos_framework.posttrain.comm.weight_transfer import WEIGHT_SYNC_TIMING_ENV
from cosmos_framework.posttrain.roles.rollout.serving.auth import authorize
from cosmos_framework.posttrain.roles.rollout.serving.weight_coverage import tp_coverage
from cosmos_framework.posttrain.roles.rollout.serving.weights import (
    EngineControl,
    PackedBucket,
    validate_source_plan,
    weight_names_digest,
)
from cosmos_framework.posttrain.utils.log import logger

if TYPE_CHECKING:
    from cosmos_framework.posttrain.roles.rollout.serving.proxy import AgentProxy

_T = TypeVar("_T")


def _accepts_gzip(header: str) -> bool:
    """Return True when an HTTP Accept-Encoding header permits gzip (RFC 9110)."""
    for item in header.split(","):
        parts = [part.strip().lower() for part in item.split(";")]
        if parts[0] != "gzip":
            continue
        q = 1.0
        for param in parts[1:]:
            if param.startswith("q="):
                try:
                    q = float(param[2:])
                except ValueError:
                    q = 0.0
        return q > 0.0
    return False


@dataclass
class _NegotiatedShardCache:
    """Canonical TP shard plan validated once on proxy-0 and reused across homogeneous replicas."""

    digests: tuple[str, ...]
    wire_plans: list[list[Any]]
    coverage: list[dict[str, Any]] | None
    plans: list[dict[str, Any]] | None
    response_bytes: bytes | None = None
    gzip_bytes: bytes | None = None
    encode_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    def release_payload(self) -> None:
        self.plans = None
        self.response_bytes = None
        self.gzip_bytes = None


def _encode_shard_response(plans: list[dict[str, Any]], *, compress: bool) -> tuple[bytes, bytes | None]:
    raw = json.dumps(plans, separators=(",", ":")).encode()
    compressed = gzip.compress(raw, compresslevel=1) if compress else None
    return raw, compressed


def _build_negotiated_shard_cache(
    plans: list[Any],
    full_plan: list[Any],
    tp_size: int,
    layout: Any,
    *,
    encode_response: bool,
    compress: bool,
) -> _NegotiatedShardCache | None:
    """Validate one replica's TP shard replies off the event loop and pre-build reusable metadata."""
    from cosmos_framework.posttrain.comm.weight_shards import WeightShardPlan, shard_plan_canonical_bytes

    if len(plans) != tp_size:
        raise ValueError("missing TP shard planning receipt")
    # None is an explicit capability decline. An incomplete/malformed RPC is not.
    wire_plans = [WeightShardPlan(plan).wire_plan(full_plan) for plan in plans if plan is not None]
    if len(wire_plans) != len(plans):
        return None
    # Serialize each rank canonically once: feeds both the per-rank SHA-256 digest and the cached HTTP JSON payload.
    canonical_ranks = [shard_plan_canonical_bytes(plan) for plan in plans]
    digests = tuple(hashlib.sha256(raw).hexdigest() for raw in canonical_ranks)
    coverage = (
        [
            tp_coverage(
                full_plan,
                layout,
                wire,
                reasons_by_source={
                    name: entry["fallback_reason"] for name, entry in plan.items() if "fallback_reason" in entry
                },
            )
            for plan, wire in zip(plans, wire_plans, strict=True)
        ]
        if layout is not None
        else None
    )
    response_bytes: bytes | None = None
    gzip_bytes: bytes | None = None
    if encode_response:
        response_bytes = b"[" + b",".join(canonical_ranks) + b"]"
        if compress:
            gzip_bytes = gzip.compress(response_bytes, compresslevel=1)
    return _NegotiatedShardCache(
        digests=digests,
        wire_plans=wire_plans,
        coverage=coverage,
        plans=plans,
        response_bytes=response_bytes,
        gzip_bytes=gzip_bytes,
    )


def _verify_follower_shard_plans(
    replies: list[Any],
    full_plan: list[Any],
    tp_size: int,
    expected_digests: tuple[str, ...] | None,
) -> bool:
    """Verify a follower replica's planning reply against the canonical plan off the event loop.

    Returns True when the replica agreed with the canonical sharded plan, or False on an explicit
    capability decline (``None`` from at least one worker, with all other replies valid).
    Raises ValueError on malformed replies or any divergence from ``expected_digests``.
    """
    from cosmos_framework.posttrain.comm.weight_shards import (
        WeightShardPlan,
        shard_plan_digest,
        shard_plan_receipt_digest,
    )

    if len(replies) != tp_size:
        raise ValueError("missing TP shard planning receipt")
    # Even if the leader or a worker declined, validate the remaining receipts before falling back.
    agreed = expected_digests is not None
    for rank, reply in enumerate(replies):
        if reply is None:
            agreed = False
            continue
        digest = shard_plan_receipt_digest(reply)
        if digest is not None:
            if expected_digests is not None and digest != expected_digests[rank]:
                raise ValueError(f"TP shard plan digest mismatch on rank {rank}")
            continue
        if not isinstance(reply, dict):
            raise ValueError(f"invalid TP shard reply for rank {rank}")
        if expected_digests is None or shard_plan_digest(reply) != expected_digests[rank]:
            # Validate before rejecting so corrupt replies report their exact schema error too.
            WeightShardPlan(reply).wire_plan(full_plan)
            if expected_digests is not None:
                raise ValueError(f"TP shard plan differs across rollout replicas on rank {rank}")
    return agreed


def _shard_http_response(
    cache: _NegotiatedShardCache, *, accepts_gzip: bool, fallback_plans: list[dict[str, Any]] | None
) -> Response:
    if accepts_gzip and cache.gzip_bytes is not None:
        return Response(content=cache.gzip_bytes, media_type="application/json", headers={"Content-Encoding": "gzip"})
    if cache.response_bytes is not None:
        return Response(content=cache.response_bytes, media_type="application/json")
    raw, compressed = _encode_shard_response(fallback_plans or [], compress=accepts_gzip)
    if accepts_gzip and compressed is not None:
        return Response(content=compressed, media_type="application/json", headers={"Content-Encoding": "gzip"})
    return Response(content=raw, media_type="application/json")


@dataclass
class Replica:
    engine: EngineControl
    phase: str = "idle"
    expected: int = 0
    applied: int = 0
    version: int | None = None
    plan: list | None = None
    initialized: bool = False
    busy: bool = False
    witness: dict | None = None
    # Wire metadata only: native loader programs stay on the engine and sender.
    shard_buckets: list | None = None
    negotiated: bool = False
    coverage: list[dict[str, Any]] | None = None


class WeightPublication:
    def __init__(self, proxy: AgentProxy, token: str | None) -> None:
        if not token or token == proxy.admin_token:
            raise ValueError(
                "weight publication requires a private backend credential different from the session admin"
            )
        self.token = token
        self.model_path = proxy.config.tokenizer_path or proxy.config.model
        self.plan: list | None = None
        self.source_buckets: list[str] = []
        self.proxy = proxy
        config = proxy.config
        self.mode = config.weight_update_mode
        self.replicas = [
            Replica(
                EngineControl(
                    url,
                    config.tensor_parallel_size,
                    token,
                    control_timeout=config.control_timeout,
                    update_timeout=config.update_timeout,
                    reloads_draft=config.speculative_draft,
                    draft_unloaded=config.speculative_draft_unloaded,
                )
            )
            for url in proxy.pool.urls
        ]
        # Global residency barriers must reach every engine without queuing behind the default pool's cap.
        self._control_executor: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=max(1, len(self.replicas)), thread_name_prefix="engine-control"
        )
        self.lock = asyncio.Lock()
        self.phase = "idle"
        self.fence: str | None = None
        self.previous_fence: str | None = None
        self.target: int | None = None
        self.needs_reload = False
        self._sharded: bool | None = None
        self._shard_leader_done: asyncio.Event | None = None
        self._shard_cache: _NegotiatedShardCache | None = None
        self._shard_declined: bool = False
        self._shard_negotiated_count: int = 0

    def _run_control(self, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> asyncio.Future[_T]:
        """Run one engine control call on the replica-sized pool instead of the 32-worker default pool."""
        loop = asyncio.get_running_loop()
        return loop.run_in_executor(self._control_executor, copy_context().run, lambda: fn(*args, **kwargs))

    def close(self) -> None:
        self._control_executor.shutdown(wait=True)
        for replica in self.replicas:
            replica.engine.close()

    def _raise_if_failed(self) -> None:
        """Retract: a publication that failed or passed its deadline while the engines paused or loaded never resumes
        an engine nor reopens admission; every worker already ends its calls."""
        if self.mode == "retract" and (
            self.phase == "failed" or self.proxy.publication_failure_of(self.proxy.admission) is not None
        ):
            self.fail()
            raise RuntimeError("the weight publication failed or passed serving.publication_timeout")

    def fail(self) -> None:
        """The transaction can never resume an engine; serving must relaunch. Under ``retract`` every worker then ends
        its calls and training sessions (``AgentProxy.watch_publications``)."""
        self.phase = "failed"
        if self.mode == "retract" and not self.proxy.admission["failed"]:
            self.proxy.fail_session_gate()

    def status(self) -> dict[str, Any]:
        return {
            **self.proxy.admission,
            "phase": self.phase,
            "fence": self.fence,
            "target_version": self.target,
            "replicas": [
                {"phase": r.phase, "weight_version": r.version, "buckets": r.applied, "expected_buckets": r.expected}
                for r in self.replicas
            ],
        }

    async def suspend(self, previous: str | None) -> None:
        async with self.lock:
            # All replica leaders join this barrier. A repeat for this transition reuses its fence.
            if self.phase == "suspended" and previous == self.previous_fence:
                return
            if self.phase not in {"idle", "serving", "blocked"} or previous != self.fence:
                raise HTTPException(409, "weight suspend conflicts with the current publication")
            self.phase = "draining"
            try:
                blocking = await self.proxy.close_session_gate()
            except BaseException:
                self.fail()
                raise
            if blocking:
                # Keep serving the old model so an exact-version session can finish and seal.
                # Admission remains closed to new sessions until the trainer retries the fence.
                self.phase = "blocked"
                raise HTTPException(
                    409, f"weight update refused: {len(blocking)} session(s) can still generate: {blocking[:5]}"
                )
            if self.mode == "retract" and self.proxy.admission["weight_version"] is not None:
                # Training sessions live through the update: their calls wait at admission from here, for up to
                # serving.publication_timeout, and vLLM retracts the requests already running.
                # Initial v0 publication has no prior committed version or live sessions to bound and runs
                # one-shot TP shard negotiation plus initial transfer setup.
                self.proxy.hold_session_gate()
            self.phase = "pausing"
            await self.all_engines("pause", self.mode)
            self._raise_if_failed()
            self.previous_fence, self.fence = self.fence, uuid4().hex
            self.target = None
            self._sharded = None
            for replica in self.replicas:
                replica.phase, replica.applied, replica.expected = "idle", 0, 0
                replica.witness = None
            self.phase = "suspended"

    def require_suspended(self, fence: object) -> None:
        if self.phase != "suspended" or fence != self.fence:
            raise HTTPException(409, "weight control needs the current suspended publication fence")

    async def all_engines(self, method: str, *args: Any) -> None:
        # Wait for *every* started mutation, including siblings of a failing engine.
        loop = asyncio.get_running_loop()
        pending: list[asyncio.Future[Any]] = []
        try:
            for replica in self.replicas:
                pending.append(
                    loop.run_in_executor(
                        self._control_executor, copy_context().run, getattr(replica.engine, method), *args
                    )
                )
        except Exception as error:
            self.fail()
            # submit can enqueue work before thread startup raises, without returning its Future.
            # Join the whole pool, including that command. Do not require another thread to drain
            # a pool that just failed to create one; this publication must be relaunched anyway.
            self._control_executor.shutdown(wait=True)
            await asyncio.gather(*pending, return_exceptions=True)
            raise RuntimeError(f"engine {method} submission failed; relaunch serving") from error
        replies = await asyncio.gather(*pending, return_exceptions=True)
        for reply in replies:
            if isinstance(reply, BaseException):
                self.fail()
                raise RuntimeError(f"engine {method} failed; relaunch serving") from reply

    async def residency(self, action: str, body: dict[str, Any]) -> None:
        async with self.lock:
            self.require_suspended(body.get("fence"))
            if any(r.busy or r.phase not in {"idle", "ready"} for r in self.replicas):
                raise HTTPException(409, "GPU handoff conflicts with an active weight stream")
            if action == "sleep":
                level = body.get("level")
                if type(level) is not int or level not in {1, 2} or self.target is not None:
                    raise HTTPException(409, "sleep requires a fresh suspended transaction and sleep level 1 or 2")
                self.needs_reload = self.needs_reload or level == 2
                self.phase = "sleeping"
                await self.all_engines("sleep", level)
            else:
                tags = body.get("tags")
                if tags not in (None, ["weights"], ["kv_cache"]):
                    raise HTTPException(400, "invalid GPU wake tags")
                self.phase = "waking"
                await self.all_engines("wake_up", tuple(tags) if tags else None)
            self.phase = "suspended"

    async def publish(self, body: dict[str, Any]) -> None:
        async with self.lock:
            version = body.get("weight_version")
            if type(version) is not int or version < 0 or body.get("fence") != self.fence:
                raise HTTPException(409, "publish needs a valid version and the current fence")
            if self.phase == "serving" and version == self.proxy.admission["weight_version"]:
                return
            self.require_suspended(body.get("fence"))
            if self.target is None:
                # Level-1 sleep kept a host backup; a checkpoint can restore the same verified weights.
                ready = not self.needs_reload and all(r.version == version and r.phase == "idle" for r in self.replicas)
            else:
                ready = self.target == version and all(r.phase == "ready" for r in self.replicas)
            if not ready or any(r.busy for r in self.replicas):
                raise HTTPException(409, "every replica must finish and confirm the requested weight version")
            self._raise_if_failed()
            self.phase = "publishing"
            await self.all_engines("resume", version)
            try:
                assert self.proxy.router_control is not None
                response = await self.proxy.router_control.get("/workers")
                response.raise_for_status()
                workers = response.json()
                healthy = {w["url"].rstrip("/") for w in workers["workers"] if w.get("is_healthy")}
                if workers["total"] != len(self.replicas) or healthy != set(self.proxy.pool.urls):
                    raise RuntimeError(f"router healthy membership {sorted(healthy)} differs from the rollout engines")
                if self.mode != "retract":
                    self.proxy.open_session_gate(version)
                # Retract: past its deadline every worker has already failed the publication's calls; never reopen.
                elif self.phase == "failed" or not self.proxy.reopen_session_gate(version):
                    raise RuntimeError("the weight publication failed or passed serving.publication_timeout")
            except BaseException:
                self.fail()
                raise
            for replica in self.replicas:
                replica.phase, replica.version = "published", version
            self.needs_reload = False
            self.phase = "serving"
            if self.target is not None:
                for index, replica in enumerate(self.replicas):
                    for rank, coverage in enumerate(replica.coverage or ()):
                        row = dict(version=version, replica=index, rank=rank, **coverage)
                        logger.info("benchmark tp_coverage %s", json.dumps(row, sort_keys=True, separators=(",", ":")))

    async def validate_plan(self, plan: list) -> None:
        """Called under the publication lock before negotiation or opening a version."""
        if self.plan != plan:
            try:
                await self._run_control(
                    validate_source_plan,
                    self.model_path,
                    plan,
                    self.proxy.family.unserved_checkpoint_prefixes,
                    fp32_buffer_suffixes=self.proxy.family.fp32_buffer_suffixes,
                )
            except (TypeError, ValueError, KeyError) as error:
                raise HTTPException(400, str(error)) from error
            self.plan = plan
            self.source_buckets = [weight_names_digest(name for name, _, _ in bucket) for bucket in plan]

    async def bind_plan(self, r: Replica, body: dict[str, Any]) -> None:
        async with self.lock:
            self.require_suspended(body.get("fence"))
            plan, version = body.get("plan", r.plan), body.get("weight_version")
            if (
                r.phase != "idle"
                or type(version) is not int
                or version < 0
                or (r.version is not None and version < r.version)
                or not isinstance(plan, list)
                or not plan
                or (self.target is not None and (self.target != version or self.plan != plan))
            ):
                raise HTTPException(409, "replica weight plan conflicts with this publication")
            if r.negotiated and r.plan != plan:
                raise HTTPException(409, "TP shard source plan is fixed for this engine lifetime")
            await self.validate_plan(plan)
            if plan != r.plan:
                r.coverage = None
            r.plan, r.phase, r.expected, self.target = self.plan, "planned", len(plan), version

    def _profile_layout(self) -> Any:
        if os.environ.get(WEIGHT_SYNC_TIMING_ENV) == "1":
            return self.proxy.family.tp_weight_layout
        return None

    def _negotiate_leader_sync(
        self,
        r: Replica,
        full_plan: list[Any],
        gpu_uuids: list[str],
        full_sources: tuple[str, ...],
        layout: Any,
        *,
        encode_response: bool,
        compress: bool,
    ) -> _NegotiatedShardCache | None:
        plans = r.engine.rpc(
            "posttrain_plan_weight_shards",
            timeout=r.engine.update_timeout,
            args=(full_plan, gpu_uuids, full_sources),
        )
        return _build_negotiated_shard_cache(
            plans,
            full_plan,
            r.engine.tensor_parallel_size,
            layout,
            encode_response=encode_response,
            compress=compress,
        )

    async def apply(
        self,
        index: int,
        action: str,
        body: dict[str, Any],
        *,
        raw_response: bool = False,
        accepts_gzip: bool = False,
    ) -> Any:
        self.require_suspended(body.get("fence"))
        self._raise_if_failed()
        if not 0 <= index < len(self.replicas):
            raise HTTPException(404, "unknown rollout replica")
        r = self.replicas[index]
        if r.busy:
            raise HTTPException(409, "replica already has a weight operation in flight")
        if action in {"negotiate", "plan"}:
            r.busy = True
            try:
                if action == "plan":
                    await self.bind_plan(r, body)
                    return None
                # The sender negotiates once, before the first version's transaction. No engine
                # can be hot-replaced while a producer retains its plan: failures require relaunch.
                full_sources = tuple(body.get("full_sources", ()))
                gpu_uuids = body["gpu_uuids"]
                async with self.lock:
                    if r.phase != "idle" or r.plan is not None:
                        raise HTTPException(409, "TP shards must be negotiated before the first weight plan")
                    if self.plan is not None and self.plan != body["plan"]:
                        raise HTTPException(409, "TP shard replicas need an identical source plan")
                    await self.validate_plan(body["plan"])
                    assert self.plan is not None
                    r.plan = self.plan
                    r.negotiated = True
                    is_leader = self._shard_leader_done is None
                    if is_leader:
                        self._shard_leader_done = asyncio.Event()
                    leader_done = self._shard_leader_done
                try:
                    if is_leader:
                        try:
                            cache = await self._run_control(
                                self._negotiate_leader_sync,
                                r,
                                r.plan,
                                gpu_uuids,
                                full_sources,
                                self._profile_layout(),
                                encode_response=raw_response,
                                compress=accepts_gzip,
                            )
                            self._raise_if_failed()
                            self.require_suspended(body.get("fence"))
                            if cache is None:
                                self._shard_declined = True
                                self._shard_negotiated_count += 1
                                return (
                                    Response(content=b"null", media_type="application/json") if raw_response else None
                                )
                            self._shard_cache = cache
                            r.shard_buckets = cache.wire_plans
                            r.coverage = cache.coverage
                            plans = cache.plans
                            response = (
                                _shard_http_response(cache, accepts_gzip=accepts_gzip, fallback_plans=plans)
                                if raw_response
                                else plans
                            )
                            self._shard_negotiated_count += 1
                            if self._shard_negotiated_count >= len(self.replicas):
                                cache.release_payload()
                            return response
                        finally:
                            leader_done.set()

                    # Retract budgets one trace round. Run follower RPCs alongside the leader on the
                    # replica-sized executor; only comparing digests needs the canonical plan.
                    replies = await self._run_control(
                        r.engine.rpc,
                        "posttrain_plan_weight_shards",
                        timeout=r.engine.update_timeout,
                        args=(r.plan, gpu_uuids, full_sources, True),
                    )
                    await leader_done.wait()
                    self._raise_if_failed()
                    self.require_suspended(body.get("fence"))
                    cache = self._shard_cache
                    agreed = await self._run_control(
                        _verify_follower_shard_plans,
                        replies,
                        r.plan,
                        r.engine.tensor_parallel_size,
                        cache.digests if cache is not None else None,
                    )
                    if not agreed or self._shard_declined or cache is None:
                        self._shard_declined = True
                        self._shard_negotiated_count += 1
                        if cache is not None and self._shard_negotiated_count >= len(self.replicas):
                            cache.release_payload()
                        return Response(content=b"null", media_type="application/json") if raw_response else None
                    r.shard_buckets = cache.wire_plans
                    r.coverage = cache.coverage
                    plans = cache.plans
                    if raw_response and (cache.response_bytes is None or (accepts_gzip and cache.gzip_bytes is None)):
                        async with cache.encode_lock:
                            if cache.response_bytes is None:
                                assert plans is not None
                                cache.response_bytes, cache.gzip_bytes = await self._run_control(
                                    _encode_shard_response, plans, compress=accepts_gzip
                                )
                            elif accepts_gzip and cache.gzip_bytes is None:
                                cache.gzip_bytes = await self._run_control(
                                    gzip.compress, cache.response_bytes, compresslevel=1
                                )
                    response = (
                        _shard_http_response(cache, accepts_gzip=accepts_gzip, fallback_plans=plans)
                        if raw_response
                        else plans
                    )
                    self._shard_negotiated_count += 1
                    if self._shard_negotiated_count >= len(self.replicas):
                        cache.release_payload()
                    return response
                except BaseException:
                    r.phase = "failed"
                    self.fail()
                    raise
            finally:
                r.busy = False
        if action == "ready":
            if (
                r.phase != "finished"
                or type(body.get("weight_version")) is not int
                or self.target != body["weight_version"]
            ):
                raise HTTPException(409, "cannot confirm an unfinished or mismatched weight stream")
            r.phase = "ready"
            return None
        # Validate order *before* a native call can mutate a model. A lost native receipt makes
        # the whole transaction unusable. A client can still tear down the serving processes.
        phases = {
            "start": {"planned"},
            "bucket": {"loading"},
            "witness": {"loading"},
            "finish": {"loading"},
        }
        if r.phase not in phases.get(action, set()):
            raise HTTPException(409, f"weight operation {action} is invalid in phase {r.phase}")
        if action == "bucket" and (
            type(body.get("index")) is not int or body["index"] != r.applied or r.applied >= r.expected
        ):
            raise HTTPException(409, "weight bucket is missing, replayed or out of order")
        if action == "witness" and (r.applied or r.witness is not None):
            raise HTTPException(409, "set the weight witness once, before the first bucket")
        if action == "finish" and r.applied != r.expected:
            raise HTTPException(409, "weight stream is missing buckets")
        r.busy = True
        try:
            if action == "start":
                r.witness = body.get("witness")
                await self._run_control(r.engine.start, not r.initialized, body["fence"], r.witness)
                r.initialized, r.phase = True, "loading"
            elif action == "bucket":
                update = body["update_info"]
                assert r.plan is not None
                sharded = body.get("sharded", False)
                if type(sharded) is not bool or (self._sharded is not None and self._sharded != sharded):
                    raise ValueError("all replicas and buckets must use the same TP shard mode")
                self._sharded = sharded
                if sharded:
                    if self._shard_declined or r.shard_buckets is None:
                        raise ValueError("no TP shard plan was negotiated for this replica")
                    if not isinstance(update, list) or len(update) != len(r.shard_buckets):
                        raise ValueError("TP shard update needs one descriptor per worker")
                    for part, buckets in zip(update, r.shard_buckets, strict=True):
                        bucket = PackedBucket(part["names"], part["dtype_names"], part["shapes"], part["tensor_sizes"])
                        bucket.require_plan(buckets[r.applied])
                    await self._run_control(r.engine.load_bucket, update, sharded=True)
                else:
                    bucket = PackedBucket(
                        update["names"], update["dtype_names"], update["shapes"], update["tensor_sizes"]
                    )
                    bucket.require_plan(r.plan[r.applied])
                    if not r.applied and (layout := self._profile_layout()) is not None:
                        reason = None
                        if r.negotiated:
                            reason = "global_plan_fallback" if r.shard_buckets is not None else "planner_declined"
                        summary = tp_coverage(r.plan, layout, None, full_reason=reason)
                        r.coverage = [summary] * r.engine.tensor_parallel_size
                    await self._run_control(r.engine.load_bucket, update)
                r.applied += 1
            elif action == "finish":
                assert self.target is not None
                await self._run_control(r.engine.finish, self.target, body["fence"], self.source_buckets, r.witness)
                r.phase = "finished"
            else:  # install the mapper witness before the first bucket of a staged stream
                r.witness = body["spec"]
                await self._run_control(r.engine.rpc, "posttrain_set_weight_witness", args=(r.witness,))
        except BaseException:
            r.phase = "failed"
            self.fail()
            raise
        finally:
            r.busy = False
        return None


def install_weight_routes(app: FastAPI) -> None:
    def publication(request: Request) -> WeightPublication:
        proxy = request.app.state.proxy
        if proxy.weights is None:
            proxy.authorize_admin(request)
            raise HTTPException(400, "fixed-weight serving has no weight publication")
        if request.method == "GET":
            authorize(request, proxy.weights.token, proxy.admin_token)
        else:
            # Collection and verifier hooks get the session-admin credential. Only the private producer
            # may publish native IPC descriptors or change the version visible to those clients.
            authorize(request, proxy.weights.token)
        return proxy.weights

    @app.get("/admin/weights")
    async def status(request: Request, verify: bool = False) -> dict[str, Any]:
        weights = publication(request)
        status = weights.status()
        if verify:
            # Native readbacks are opt-in; polling ordinary status makes no engine RPC.
            versions = await asyncio.gather(*(asyncio.to_thread(r.engine.weight_version) for r in weights.replicas))
            if weights.status() != status:
                raise HTTPException(409, "publication advanced during native version readback; retry the snapshot")
            for item, version in zip(status["replicas"], versions, strict=True):
                item["engine_weight_version"] = version
        return status

    @app.post("/admin/weights/{action}")
    async def control(action: str, body: dict[str, Any], request: Request) -> dict[str, Any]:
        weights = publication(request)
        if action == "suspend":
            await weights.suspend(body.get("fence"))
        elif action == "publish":
            await weights.publish(body)
        elif action in {"sleep", "wake"}:
            await weights.residency(action, body)
        else:
            raise HTTPException(404, "unknown weight operation")
        return weights.status()

    @app.post("/admin/weights/replicas/{index}/{action}")
    async def replica_control(index: int, action: str, body: dict[str, Any], request: Request) -> Any:
        return await publication(request).apply(
            index,
            action,
            body,
            raw_response=action == "negotiate",
            accepts_gzip=_accepts_gzip(request.headers.get("accept-encoding", "")),
        )

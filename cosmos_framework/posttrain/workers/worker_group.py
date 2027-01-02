# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""WorkerGroup / Replica / rank abstraction.

A WorkerGroup is defined by **ports + a body**. v0 degenerate form: 1 replica,
in-process body. The interface is the real one so a Ray-backed, multi-replica
implementation drops in later without touching role/runner code.

**Handle contract:** every WG method returns a `Handle`, and any
`Handle` passed as an arg is auto-resolved before the body runs. The SAME recipe
works sync/async/local/ray: only the bound *backend* differs.
- local sync ⇒ eager Handle (value in hand)
- ray       ⇒ Handle wrapping a Ray ObjectRef; `.result()` = `ray.get`
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, TypedDict


class GridCellCall(TypedDict):
    """Arguments to a grid actor's invoke method for one routed role call."""

    name: str
    method: str
    args: tuple
    kw: dict
    retire_output_bulk: bool


class Handle:
    """Result handle.

    Holds either an eager value (local sync) or a remote ref + getter (e.g. a Ray
    ObjectRef + ray.get). The recipe never cares which — it just gets resolved at
    the next WG boundary.
    """

    __slots__ = ("_value", "_ref", "_get", "_released")

    def __init__(
        self,
        value: Any = None,
        ref: Any = None,
        getter: Optional[Callable] = None,
    ):
        self._value = value
        self._ref = ref
        self._get = getter
        self._released = False

    def result(self) -> Any:
        if self._released:
            raise RuntimeError("result handle has been released")
        if self._ref is not None:
            return self._get(self._ref)  # e.g. ray.get(ref)
        return self._value

    def release(self) -> None:
        """Drop controller-owned result references."""
        self._value = None
        self._ref = None
        self._released = True

    wait = result


@dataclass(frozen=True)
class LocalPeerRef:
    """Binder-selected body in the receiving actor; never an RPC back to that actor."""

    name: str


class LocalPeerClient:
    """Synchronous body peer with an eager local implementation of ``call_async``."""

    def __init__(self, invoke: Callable[[str, tuple, dict], Any]) -> None:
        self._invoke = invoke

    def call_async(self, method: str, *args: Any, **kwargs: Any) -> Handle:
        return Handle(self._invoke(method, args, kwargs))

    def __getattr__(self, method: str) -> Callable[..., Any]:
        if method.startswith("__") and method.endswith("__"):
            raise AttributeError(method)
        return lambda *args, **kwargs: self._invoke(method, args, kwargs)


class CollectiveHandle(Handle):
    """Mesh result handle. Holds one ObjectRef per
    (replica, rank); at the next WG boundary the backend aligns it onto each consumer
    actor via an AlignPolicy and forwards the producer ObjectRef into the actor, which
    resolves it actor-side. The controller forwards only the tiny ref — never the
    producer's metadata payload — and bulk is pulled peer-to-peer at materialize time
    ."""

    def __init__(
        self,
        refs: dict,
        shape: tuple,
        getter=None,
        context_parallel: int = 1,
        follower_bulk_retired: bool = False,
        source_actors: dict[tuple[int, int], Any] | None = None,
    ):
        self._refs = refs  # {(r, k): ref}
        # per-batch partition slots keyed by (refs, fn, static kwargs, world, reduce)
        self.partition_slices: dict[tuple, list[Any]] = {}
        self.train_micro_counts: dict[tuple, tuple[int, ...]] = {}
        # Planning descriptors are projected where the corresponding payload was produced.
        self.source_actors: dict[tuple[int, int], Any] = dict(source_actors or {})
        self.shape = shape  # (R, K)
        # The producer WG's context-parallel degree: its rank lanes repeat in groups of this size.
        self.context_parallel = context_parallel
        # True when every lane but each CP group's first dropped its result's bulk at egress
        # (`GridBackend.submit`), so only those first lanes can still be routed to a consumer.
        self.follower_bulk_retired = follower_bulk_retired
        self._get = getter or (lambda x: x)
        self._released = False

    def ref_at(self, r: int, k: int):
        if self._released:
            raise RuntimeError("result handle has been released")
        if self.follower_bulk_retired and k % self.context_parallel:
            raise RuntimeError(
                f"result lane {(r, k)} follows the first lane of its context-parallel group of "
                f"{self.context_parallel} and dropped its bulk at egress; only a rank-partitioned edge, "
                "which routes each group's first lane, can consume this result"
            )
        return self._refs[(r, k)]

    def follower_refs(self, r: int, k: int) -> list:
        """The refs of the other lanes of the context-parallel group whose first lane is ``(r, k)``.

        A consumer routed that first lane's result awaits these for completion only: their bulk was retired at
        egress, but a follower that fails after its role method returned (packing or retiring its output) must
        fail that consumer too.
        """
        if self._released:
            raise RuntimeError("result handle has been released")
        if k % self.context_parallel:
            raise ValueError(f"result lane {(r, k)} is not the first lane of its context-parallel group")
        return [self._refs[(r, k + lane)] for lane in range(1, self.context_parallel)]

    def all(self) -> dict:
        if self._released:
            raise RuntimeError("result handle has been released")
        # Error semantics (intentionally different from as_completed): all() and result()
        # are **fail-fast** — the first cell that raises propagates out of this call. Use
        # as_completed() for a **fault-tolerant** drain that surfaces per-cell exceptions
        # as values instead (one failed cell doesn't abort the rest).
        return {rk: self._get(ref) for rk, ref in self._refs.items()}

    def as_completed(self):
        """Yield ``((r, k), value)`` as each cell's result resolves — the streaming
        analog of ``all()``, for live per-cell progress without the driver touching the
        backend. **Fault-tolerant (unlike the fail-fast ``all()``/``result()``):** a cell
        whose body raised yields the ``Exception`` as its value, so one failed cell never
        aborts the drain — the caller inspects each value with ``isinstance(v, Exception)``.
        Encapsulates ``ray.wait`` here (Ray-free
        import) so the control loop stays backend-agnostic; if the refs aren't Ray
        ObjectRefs (eager/local getter, or no Ray), falls back to insertion order."""
        if self._released:
            raise RuntimeError("result handle has been released")
        try:
            import ray

            refs = list(self._refs.values())
            use_wait = bool(refs) and all(isinstance(r, ray.ObjectRef) for r in refs)
        except ImportError:
            use_wait = False
        if use_wait:
            rk_by_ref = {ref: rk for rk, ref in self._refs.items()}
            pending = list(self._refs.values())
            while pending:
                done, pending = ray.wait(pending, num_returns=1)
                for ref in done:
                    try:
                        val = self._get(ref)
                    except Exception as ex:  # noqa: BLE001 — surface per-cell, don't abort the drain
                        val = ex
                    yield rk_by_ref[ref], val
            return
        for rk, ref in self._refs.items():  # eager / non-ObjectRef refs: resolve in order
            try:
                val = self._get(ref)
            except Exception as ex:  # noqa: BLE001
                val = ex
            yield rk, val

    def replica_leads(self) -> CollectiveHandle:
        """The rank-0 cell of every replica as an ``(R, 1)`` handle, for a ranked producer whose
        replica leader alone returns the payload (e.g. a TP teacher; non-leaders return a status)."""
        replicas, _ranks = self.shape
        return CollectiveHandle({(r, 0): self.ref_at(r, 0) for r in range(replicas)}, (replicas, 1), getter=self._get)

    def result(self):  # debug convenience: replica-0 rank-0; hot path never calls this
        if self._released:
            raise RuntimeError("result handle has been released")
        return self._get(self._refs[(0, 0)])

    wait = result

    def release(self) -> None:
        """Drop every controller-owned cell reference."""
        self.partition_slices.clear()
        self.train_micro_counts.clear()
        self.source_actors.clear()
        self._refs.clear()
        self._released = True


def release_result_handles(*values: Any) -> None:
    """Release result handles while ignoring concrete values."""
    for value in values:
        if isinstance(value, Handle):
            value.release()


class Scatter:
    """Dispatch marker: wrap a per-cell sequence so the backend gives
    consumer cell ``(r, k)`` element ``seq[r]`` instead of broadcasting the whole
    sequence. ``len(seq)`` must equal the consumer's replica count. The mesh backend
    (`GridBackend`) interprets it; a local/eager backend gets the raw sequence back
    (single replica ⇒ the one cell receives ``seq[0]``). Ray-free."""

    __slots__ = ("seq",)

    def __init__(self, seq: Any):
        self.seq = list(seq)


class RankAligned:
    """Dispatch marker or registry spec for an exact per-rank producer-to-consumer edge.

    Unlike :class:`Sharded`, this marker declares that every producer rank owns a
    distinct value. The mesh backend therefore requires identical producer and
    consumer shapes and forwards ``(r, k)`` only to ``(r, k)``. This is the
    narrow escape hatch for rank-partitioned SPMD outputs; it must not be used for
    mirrored rank lanes.

    Args:
        arg: Wrapped producer handle or eager local value at a call site, or ``None`` when the
            exact-rank contract is declared in the dispatch registry.
    """

    __slots__ = ("arg",)

    def __init__(self, arg: Any = None) -> None:
        self.arg = arg


@dataclass(frozen=True)
class Partition:
    """Declarative host-side partition of a ``Sharded`` edge's batch (opt-in fast path).

    All fields are ``"module:fn"`` references resolved with ``resolve_fn``. Below, ``kw`` is the
    call's selection kwargs minus ``routing_params``.

    Args:
        fn: ``fn(items, *, dp_world, **declared) -> list[list[Any]]``; returns ``slots(**kw) * dp_world``
            lists in (slot, rank) order. ``fn`` receives only the ``kw`` entries its signature declares
            (all of them if it takes ``**kwargs``), so position kwargs that only ``slot`` consumes stay
            out of both its call and the per-batch cache key.
        slots: ``slots(**kw) -> int | None``; number of slots per rank for this call, or ``None``
            when the call is not eligible for the fast path.
        slot: ``slot(**kw) -> int``; this call's slot index from its position kwargs.
        routing_params: selection kwargs that are routing facts only (e.g. ``("ahead_pass",)``);
            excluded from every partition call and from the cache key.

    ``fn``, ``slots`` and ``slot`` must be importable on the driver: the grid resolves them there (it
    inspects ``fn``'s signature and calls ``slots``/``slot`` per call); the leader only runs ``fn``.
    """

    fn: str
    slots: str
    slot: str
    routing_params: tuple[str, ...] = ()


@dataclass(frozen=True)
class Placement:
    """Call-level placement of a ``Sharded`` edge's items over the consumer's execution replicas (opt-in).

    Args:
        realize: ``"module:fn"`` reference resolved with ``resolve_fn``;
            ``fn(lanes: ReplicaLanes, *args, **kw) -> Handle | None`` where ``args``/``kw`` are the body
            call's arguments plus the present ``params``. ``None`` keeps the default per-cell routing with
            ``params`` removed. Must be importable on the driver.
        params: call kwargs configuring the placement; the placement is opt-in on their presence and they
            never reach the body.
    """

    realize: str
    params: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.params:
            raise ValueError("Placement.params must name at least one call kwarg")
        module, sep, fn = self.realize.partition(":") if isinstance(self.realize, str) else ("", "", "")
        if not (module and sep and fn):
            raise ValueError(f"Placement.realize must be a 'module:fn' string, got {self.realize!r}")


@dataclass(frozen=True)
class ReplicaLanes:
    """Driver-side view of a consumer group's execution replicas, handed to a ``Placement`` realizer.

    Args:
        name: the worker group's name.
        shape: ``(replicas, ranks)`` of the group.
        submit_fn: ``submit_fn(replica, method, args) -> list[ref]`` backend hook.
    """

    name: str
    shape: tuple[int, int]
    submit_fn: Callable[[int, str, tuple], list[Any]]

    def submit(self, replica: int, method: str, *args: Any) -> list[Any]:
        """Submit one SPMD call on every rank lane of ``replica``.

        Args:
            replica: replica index.
            method: body method name.
            *args: concrete values or ``Dispatched`` descriptors, passed as-is (never dispatch markers).

        Returns:
            The lane result refs in rank order.
        """
        return self.submit_fn(replica, method, args)


class Sharded:
    """Dispatch marker for cross-replica redistribution.

    Declares "the producer's total output, redistributed evenly across my replicas".
    Units are producer cells per its declared sub-shape (row-major). The realization
    (1:1, reduce, or split) is selected at submit time by the routing function
    `route_sharded`, which inspects producer and consumer counts at call time.

    Args:
        arg: wrapped handle (if provided at a call site) or None (if used as a registry spec).
        reduce: optional string reference to a reduction callable (e.g. "module:fn"), required
                when P > R_c (more producer units than consumer replicas).
        split: optional string reference to a split callable (e.g. "module:fn"), required
               when R_c > P (more consumer replicas than producer units).
        on_metadata: if True, declares that split= operates only on the metadata skeleton
                     (fast-path optimization via field-level pulling; requires release protocol).
        select: optional ``"module:fn"`` reference to an ingress-selection predicate (e.g.
                mini/micro/dp chunking). With ``select_params``, selection is
                opt-in when the call supplies one of those kwargs; without them, selection is an
                unconditional part of the registered edge contract.
        select_params: names of the SIBLING call kwargs that parameterise ``select`` (e.g.
                       ``("mini", "micro", "n_mini", "n_micro")``).
        rank_partitioned: whether every producer rank owns a distinct shard. The default rejects
                          multi-rank producers because ordinary SPMD rank lanes are mirrors.
        partition: optional :class:`Partition` for the host-side partition fast path.
        placement: optional :class:`Placement`; opt-in call-level placement of the items over the
                   consumer's execution replicas.
    """

    __slots__ = (
        "arg",
        "reduce",
        "split",
        "on_metadata",
        "select",
        "select_params",
        "rank_partitioned",
        "partition",
        "placement",
    )

    def __init__(
        self,
        arg: Any = None,
        *,
        reduce: str | None = None,
        split: str | None = None,
        on_metadata: bool = False,
        select: str | None = None,
        select_params: tuple[str, ...] = (),
        rank_partitioned: bool = False,
        partition: Partition | None = None,
        placement: Placement | None = None,
    ):
        """Construct the ``Sharded`` dispatch marker / registry spec.

        Args:
            arg: wrapped producer handle at a call site, or None as a registry spec.
            reduce: ``"module:fn"`` reduction ref, required when P > R_c (fan-in).
            split: ``"module:fn"`` split ref, required when R_c > P (fan-out).
            on_metadata: True ⇒ ``split=`` operates on the metadata skeleton only.
            select: ``"module:fn"`` ingress-selection predicate ref.
            select_params: names of the sibling call kwargs that parameterise ``select``.
            rank_partitioned: True when producer rank lanes carry distinct shards rather than
                mirrored SPMD results.
            partition: optional :class:`Partition` for the host-side partition fast path.
            placement: optional :class:`Placement` for call-level placement over execution replicas.
        """
        if partition is not None and select is None:
            raise ValueError("Sharded.partition requires select")
        if placement is not None:
            if not isinstance(placement, Placement):
                raise TypeError(f"placement must be a Placement, got {placement!r}")
            overlap = sorted(set(placement.params) & set(select_params))
            if overlap:
                raise ValueError(f"Sharded.placement params overlap select_params: {overlap}")
        if type(rank_partitioned) is not bool:
            raise TypeError(f"rank_partitioned must be a bool, got {rank_partitioned!r}")
        self.arg = arg
        self.reduce = reduce
        self.split = split
        self.on_metadata = on_metadata
        self.select = select
        self.select_params = select_params
        self.rank_partitioned = rank_partitioned
        self.partition = partition
        self.placement = placement


class Mirror:
    """Dispatch marker for explicit replication.

    Declares "replicate the producer to every consumer replica". Producer must have
    exactly 1 unit (P == 1); explicit use is for eval-style edges where the same
    reference flows to all consumers without redistribution.

    Args:
        arg: wrapped handle (if provided at a call site) or None (if used as a registry spec).
    """

    __slots__ = ("arg",)

    def __init__(self, arg: Any = None):
        """Construct the ``Mirror`` dispatch marker / registry spec.

        Args:
            arg: wrapped producer handle at a call site, or None as a registry spec.
        """
        self.arg = arg


@dataclass
class Dispatched:
    """Wire descriptor for routing decisions, forwarded by `submit` to `_Host.invoke`.

    Picklable, Ray-free. Constructed backend-side in `submit` and consumed in `_Host.invoke`;
    never passed as a call-site argument (see ``_resolve`` for the supported call-site markers).
    Captures the routing decision made at submit time: which producer units (refs), in what
    operation (one/reduce/split), with what adaptation function (if any), for which consumer
    replica's shard.

    Attributes:
        refs: list of ObjectRefs (one or more producer unit refs).
        op: routing operation ("one", "reduce", or "split").
        fn: optional string reference to the adaptation callable (reduce or split function),
            resolved by the actor. None ⇒ identity (direct ref forward).
        index: split shard index this replica keeps (``r % n`` under a split op; 0 otherwise —
            see ``workers.dispatch.split_index``), NOT the consumer replica index.
        n: scaling parameter (1 for "one", count for "reduce" or "split").
        readers: expected reader count (for refcounted bulk pull).
        on_metadata: if True, adaptation operates on metadata only (skip bulk for dropped entries).
        select: optional ``"module:fn"`` ingress-selection predicate ref,
            carried for the actor to apply after materialization. ``None`` ⇒ no selection — this
            is the DPO case, which shares this edge but never passes the control kwargs.
        select_kw: the resolved selection kwargs (e.g. ``{"mini": 0, "micro": 1, "n_mini": 1,
            "n_micro": 4}``) to call ``select`` with, or ``None`` when ``select`` is ``None``.
        completions: refs of producer lanes this edge reads no data from, awaited for their completion only: the
            follower lanes of each context-parallel group ``refs`` routes (``CollectiveHandle.follower_refs``).
            Empty when every producer lane is a unit.
    """

    refs: list
    op: str
    fn: str | None
    index: int
    n: int
    readers: int
    on_metadata: bool = False
    select: str | None = None
    select_kw: dict | None = None
    completions: list = field(default_factory=list)
    # Prepared metadata for (DP rank, DP world). The actor verifies its actual mesh before use.
    rank_slice: tuple[int, int, Any] | None = None


def take_control_kwargs(spec: Sharded | None, kw: dict) -> tuple[dict, dict | None]:
    """Split a call's kwargs into (body kwargs, selection kwargs).

    Selection is OPT-IN on the presence of ``spec.select_params``: DPO shares the SAME
    ``("trainer", "train", "batch")`` registry entry as GRPO but never passes mini/micro/n_mini/
    n_micro, so it must fall through to ``(kw, None)`` unchanged — an unconditional predicate
    would silently DP-slice DPO's batch.

    Args:
        spec: the ``Sharded`` registry entry for this edge, or None (unregistered / no hit).
        kw: the call's keyword arguments.

    Returns:
        ``(body_kw, select_kw)``. ``select_kw`` is ``None`` when the spec declares no selection
        or the call passes none of its ``select_params`` — which is what keeps DPO's edge
        untouched. Otherwise ``body_kw`` has the selection kwargs stripped out.
    """
    if spec is None or not getattr(spec, "select", None):
        return kw, None
    if not spec.select_params:
        return kw, {}
    present = {name: kw[name] for name in spec.select_params if name in kw}
    if not present:
        return kw, None
    return {k: v for k, v in kw.items() if k not in present}, present


def take_placement_kwargs(spec: Any, kw: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Split a call's kwargs into (body kwargs, placement kwargs).

    Placement is OPT-IN on the presence of ``spec.placement.params``: a call passing none of them
    falls through to ``(kw, None)`` unchanged (the identical ``kw`` object).

    Args:
        spec: the ``Sharded`` registry entry for this edge, or None (unregistered / no hit).
        kw: the call's keyword arguments.

    Returns:
        ``(body_kw, placement_kw)``. ``placement_kw`` is ``None`` when the spec declares no placement or
        the call passes none of its params; otherwise ``body_kw`` has those kwargs stripped out.
    """
    placement = getattr(spec, "placement", None)
    if placement is None:
        return kw, None
    present = {name: kw[name] for name in placement.params if name in kw}
    if not present:
        return kw, None
    return {k: v for k, v in kw.items() if k not in present}, present


def scatter(seq: Any) -> Scatter:
    """Mark ``seq`` for per-replica scatter in a WG method call.

    ``sim.run_tasks(scatter(bins), policy=policy)`` hands cell ``r`` its ``bins[r]``.

    Args:
        seq: per-cell sequence; consumer cell ``(r, k)`` receives ``seq[r]``.

    Returns:
        A ``Scatter`` marker wrapping ``seq``.
    """
    return Scatter(seq)


def _local_strip_placement(role: str, method: str, args: tuple, kw: dict) -> dict:
    """Strip a declared placement's kwargs on the local path.

    A one-cell eager backend has a single engine, so the grouped (unplaced) call is the correct
    realization; the placement kwargs must not reach the body.
    """
    from cosmos_framework.posttrain.roles.core import dispatch as registry  # lazy: see _local_select

    pos_names = registry.bind_param_names(role, method, args, kw)[: len(args)]
    for name in list(pos_names) + list(kw.keys()):
        if name is None:
            continue
        candidate = registry.lookup(role, method, name)
        if candidate is not None and getattr(candidate, "placement", None) is not None:
            return take_placement_kwargs(candidate, kw)[0]
    return kw


def _local_select(
    role: str,
    method: str,
    args: tuple,
    kw: dict,
    *,
    context_parallel: int = 1,
    dispatch_profile: str | None = None,
) -> tuple[tuple, dict]:
    """Apply the local (backend-less) path's ingress selection, if any.

    The local path never reaches ``GridBackend._actor_args``/``_align_one`` — ``WorkerGroup``'s
    ``self._backend is None`` branch invokes the body directly — so it must apply the SAME
    ``take_control_kwargs`` split and consume the selection itself, or the control kwargs
    (``mini``/``micro``/``n_micro``) reach the body and raise ``TypeError`` on the path every
    CPU example and L0 test actually runs. Under torchrun the local processes form the policy's one
    model-DP world, so selection uses the live default-process-group rank/world. This is the same
    flattened ``dp_replicate * dp_shard`` coordinate used by the Ray path; without it every local
    rank would train the complete global batch. A context-parallel group shares one coordinate.

    Args:
        role: this WG's role (the registry ``kind``).
        method: the body method being called.
        args: positional call args (already ``Scatter``/``Handle``-resolved).
        kw: keyword call args (already ``Scatter``/``Handle``-resolved).
        context_parallel: this WG's context-parallel degree.
        dispatch_profile: this WG's algorithm-specific dispatch contract.

    Returns:
        ``(args, kw)`` with the selected slice substituted for the sharded argument (if any) and
        the control kwargs stripped; unchanged (byte-identical) when no edge declares a
        selection or the call passes none of its control kwargs — the DPO case.
    """
    from cosmos_framework.posttrain.roles.core import dispatch as registry  # lazy: avoid a

    # module-level cycle (roles.core.dispatch imports Sharded/Mirror from this module).
    pos_names = registry.bind_param_names(role, method, args, kw)[: len(args)]
    target_name, spec = None, None
    for name in list(pos_names) + list(kw.keys()):
        if name is None:
            continue
        candidate = registry.lookup(role, method, name, dispatch_profile=dispatch_profile)
        if candidate is not None and getattr(candidate, "select", None):
            target_name, spec = name, candidate
            break
    body_kw, select_kw = take_control_kwargs(spec, kw)
    if select_kw is None:
        return args, body_kw
    fn = registry.resolve_fn(spec.select)
    import torch.distributed as dist

    dp_rank = (dist.get_rank() if dist.is_initialized() else 0) // context_parallel
    dp_world = (dist.get_world_size() if dist.is_initialized() else 1) // context_parallel
    select_kw = dict(select_kw, dp_rank=dp_rank, dp_world=dp_world)
    if target_name in pos_names:
        i = pos_names.index(target_name)
        args = args[:i] + (fn(args[i], **select_kw),) + args[i + 1 :]
    else:
        body_kw = dict(body_kw)
        body_kw[target_name] = fn(body_kw[target_name], **select_kw)
    return args, body_kw


def _resolve(x: Any) -> Any:
    """Resolve a WG-boundary arg: pass dispatch markers through for per-actor alignment,
    materialize a plain ``Handle``, and leave any other value as-is.

    Args:
        x: the argument to resolve.

    Returns:
        The dispatch marker unchanged, the ``Handle``'s resolved value, or ``x`` itself.
    """
    if isinstance(x, (CollectiveHandle, Scatter, RankAligned, Sharded, Mirror)):
        return x  # pass through to the backend for per-actor alignment (not materialized at the WG boundary)
    return x.result() if isinstance(x, Handle) else x


def _resolve_local_dispatch(x: Any) -> Any:
    """Resolve a dispatch marker for the one-cell eager backend."""
    if isinstance(x, Scatter):
        return x.seq[0]
    if isinstance(x, RankAligned):
        inner = x.arg
        return inner.result() if isinstance(inner, Handle) else inner
    if isinstance(x, WorkerGroup):
        if x._backend is not None or x.body is None:
            raise ValueError(f"local peer {x.name!r} must have a locally bound body")
        return LocalPeerClient(lambda method, args, kwargs: getattr(x.body, method)(*args, **kwargs))
    return x


class WorkerGroup:
    """Placement-agnostic proxy for all execution replicas and ranks of one role.

    A bound Ray ``GridBackend`` fans methods over the role's resolved ``(R, K)`` cells; an unbound
    group calls its in-process body eagerly. Model parallelism is separate declaration state and
    never changes the WorkerGroup's execution-replica axis.
    """

    def __init__(
        self,
        name: str,
        role: str,
        body: Any = None,
        replicas: int = 1,
        ranks: int = 1,
        needs_bulk: bool = False,
        model_parallelism: tuple[int, int] | None = None,
        dispatch_profile: str | None = None,
        context_parallel: int = 1,
        **placement: Any,
    ) -> None:
        self.name: str = name
        self.role: str = role
        self.body: Any = body
        self.replicas: int = replicas
        self.ranks: int = ranks  # rank width K inside one execution replica
        # Model-owned data-parallel factorization `(dp_replicate, dp_shard)`. It is explicit state
        # on the role declaration, not placement metadata: placement owns `(R, K)` while the model
        # decides how its K-rank Torch world is factored. Only trainer roles set this today.
        self.model_parallelism: tuple[int, int] | None = model_parallelism
        # Model-owned context-parallel degree overlaying that factorization: each run of this many
        # adjacent ranks holds the same samples and splits their sequences. Dispatch reads it to
        # route one shard per CP group and to count every member as a reader.
        if isinstance(context_parallel, bool) or not isinstance(context_parallel, int) or context_parallel < 1:
            raise ValueError(f"WorkerGroup.context_parallel must be a positive integer, got {context_parallel!r}")
        if context_parallel > 1 and (model_parallelism is None or ranks % context_parallel):
            raise ValueError(
                f"WorkerGroup {name!r} context_parallel={context_parallel} requires model_parallelism and a "
                f"rank width divisible by it, got ranks={ranks}, model_parallelism={model_parallelism!r}"
            )
        self.context_parallel: int = context_parallel
        if dispatch_profile is not None and (
            not isinstance(dispatch_profile, str)
            or not dispatch_profile
            or dispatch_profile.strip() != dispatch_profile
        ):
            raise ValueError(
                "WorkerGroup.dispatch_profile must be a non-empty, whitespace-normalized string when set, "
                f"got {dispatch_profile!r}"
            )
        # Algorithm-specific method contracts refine the generic role dispatch registry without
        # putting routing markers in the control loop. Placement remains an independent concern.
        self.dispatch_profile: str | None = dispatch_profile
        # needs_bulk: does this WG's body COMPUTE on bulk fields (so its inputs must be
        # materialized), or does it only route/filter on metadata? A consumer-declared
        # port property; the bind/
        # transport layer pulls bulk only at WGs that set this. Default False ⇒ BulkRefs
        # flow through untouched (e.g. reward-on-text, buffer holds metadata).
        self.needs_bulk: bool = needs_bulk
        self.placement: dict[str, Any] = placement  # pin_to / colocate_with — consumed by Placement
        self._backend: Any = None  # set by bind_device_groups(); None ⇒ local sync-eager

    def plan_token_batches(
        self, batch: Any, n_mini: int, token_budget: int, *, token_pack_strategy: str = "long_short"
    ) -> tuple[int, ...]:
        """Plan metadata once; return only microstep counts to the controller."""
        if self._backend is not None:
            return self._backend.plan_token_batches(
                self.name,
                batch,
                n_mini,
                token_budget,
                dispatch_profile=self.dispatch_profile,
                token_pack_strategy=token_pack_strategy,
            )
        import torch.distributed as dist

        from cosmos_framework.posttrain.workers.token_batching import token_batch_plan

        rows = batch.result() if isinstance(batch, Handle) else batch
        world = (dist.get_world_size() if dist.is_initialized() else 1) // self.context_parallel
        return tuple(
            len(steps) for steps in token_batch_plan(rows, n_mini, world, token_budget, strategy=token_pack_strategy)
        )

    def _bind_backend(self, backend: Any) -> None:
        self._backend = backend

    # Placement introspection: real methods (not routed through
    # __getattr__ to a body) so a driver reads node IP / GPU from the bound backend
    # without reaching into `_backend`. Empty for the local/eager backend (one
    # in-process cell, no placement to report).
    def hosts(self) -> dict:
        be = self._backend
        return be.hosts() if be is not None and hasattr(be, "hosts") else {}

    def gpus(self) -> dict:
        be = self._backend
        return be.gpus() if be is not None and hasattr(be, "gpus") else {}

    def connection_registry(self) -> dict:
        """Return the bound data-plane store-owner registry."""
        be = self._backend
        return be.connection_registry() if be is not None and hasattr(be, "connection_registry") else {}

    @property
    def supports_manual_gc(self) -> bool:
        """Whether this binding isolates GC from the driver and other roles."""
        return self._backend is not None and self._backend.supports_manual_gc

    def set_manual_gc(self, enabled: bool, generation: int) -> Handle:
        """Configure GC on this group's isolated workers; shared-process bindings are explicit no-ops."""
        if not self.supports_manual_gc:
            return Handle()
        return self._backend.set_manual_gc(self.name, enabled, generation)

    def collect_garbage(self, generation: int) -> Handle:
        """Collect on every isolated worker; resolving the handle waits for the entire group."""
        if not self.supports_manual_gc:
            return Handle()
        return self._backend.collect_garbage(self.name, generation)

    def try_train_window(self, batch: Any, mini: int, dispatch: dict[str, Any]) -> list[dict[str, Any]] | None:
        """Return ordered microstep reports when the binding supports one RPC per train window."""
        submit = getattr(self._backend, "try_train_window", None)
        return submit(self, _resolve(batch), mini, dispatch) if submit is not None else None

    def _submit(self, method: str, args: tuple, kw: dict) -> Handle:
        """Resolve ``Handle`` args, then dispatch ``method`` to the bound backend
        (``_backend is None`` ⇒ local sync-eager on the in-process body).

        Args:
            method: body method name to call.
            args: positional args (Handles auto-resolved; ``Scatter`` handled per backend).
            kw: keyword args (same handling).

        Returns:
            A ``Handle`` wrapping the call result.
        """
        # Auto-resolve Handle args (v0/ray: eager — for ray this is a controller-side
        # ray.get).
        # inside) to avoid the controller round-trip + enable real overlap.
        args = tuple(_resolve(a) for a in args)
        kw = {k: _resolve(v) for k, v in kw.items()}
        if self._backend is None:
            # Local sync-eager has one cell: Scatter degenerates to element zero and
            # RankAligned unwraps its one eager producer value.
            args = tuple(_resolve_local_dispatch(a) for a in args)
            kw = {k: _resolve_local_dispatch(v) for k, v in kw.items()}
            kw = _local_strip_placement(self.role, method, args, kw)
            args, kw = _local_select(  # spec 2026-08-12 §3.4
                self.role,
                method,
                args,
                kw,
                context_parallel=self.context_parallel,
                dispatch_profile=self.dispatch_profile,
            )
            return Handle(getattr(self.body, method)(*args, **kw))  # default local sync-eager
        submit = self._backend.submit
        if "kind" in inspect.signature(submit).parameters:
            # GridBackend-only (Task A4): thread this WG's role — the
            # dispatch registry's "kind" in `(kind, method, param)` — through so `submit`
            # can look up per-edge routing specs. RayBackend/ReplicaBackend don't declare
            # a `kind` parameter (untouched by this task) and fall through to the plain
            # call below, unaffected.
            return submit(
                self.name,
                self.body,
                method,
                args,
                kw,
                kind=self.role,
                dispatch_profile=self.dispatch_profile,
            )
        return submit(self.name, self.body, method, args, kw)

    def __getattr__(self, method: str):
        # Only reached for names not on the WG itself → treat as a body method name.
        return lambda *args, **kw: self._submit(method, args, kw)

    def __repr__(self) -> str:
        return f"WorkerGroup(name={self.name!r}, role={self.role!r}, replicas={self.replicas})"

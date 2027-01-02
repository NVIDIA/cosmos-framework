# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Per-(kind, method, param) dispatch registry.

Routing semantics are a property of the METHOD's contract, not of a call site or a
topology — "`train` consumes the producer's units grouped per my replica" holds at every
topology. So the declaration lives here, keyed `(role_kind, method, param)`, in a module
every entry file already imports driver-side. `roles/core/*` must stay Ray-free (and
torch-free) at import — this module is consulted driver-side by `GridBackend.submit`
before any actor exists.

`DISPATCH` maps `(kind, method, param)` to a `Sharded`/`Mirror` spec (the dispatch markers,
constructed with `arg=None` — the registry declares SHAPE, not a wrapped value). `reduce`/
`split` on those specs are STRING references (`"module:attr"`), resolved lazily actor-side
via `resolve_fn` so the driver never imports the (possibly torch-heavy) role body module
that defines them.

`PROFILE_DISPATCH` adds algorithm-scoped overrides without changing generic role contracts.
Its `RankAligned` entries require identical producer/consumer meshes and forward the exact
`(replica, rank)` reference without a `Dispatched` materialization wrapper.

`CONTEXT_PARALLEL_SHARD_OUTPUTS` names the producer `(kind, method)` pairs whose result is one
shard per context-parallel group, which is what lets a rank-partitioned edge read only each
group's first lane while the other lanes drop their bulk at egress.

Precedence, all fail-loud, enforced by callers of this module (not here):
1. Call-site marker (explicit `RankAligned(...)`, `Sharded(...)`, or `Mirror(...)` wrapper on the arg).
2. Registry default (`lookup` below) — the normal path; loops stay marker-free.
3. Bare fallback — no entry, no marker: today's `dp_aligned` iff replica counts match,
   else RAISE naming the missing `(kind, method, param)`.

**Param-name binding (`bind_param_names`).** DISPATCH is keyed by parameter name, but call
sites hand `submit` positional args / kwargs, not names — `bind_param_names` maps a call's
`(args, kw)` onto the names `lookup` expects.

**Why `_SIGNATURES` is a hand-maintained table, not protocol reflection.** `bind_param_names`
could in principle read the live `RolloutProtocol`/`TrainerProtocol` signatures instead of a literal
table — but not torch-free, which this driver-side module must be. `roles/trainer/base.py` now also
owns the torch-backed `BaseTrainer` implementation, and importing either role protocol by dotted
path first runs the corresponding package initializer and its concrete engine imports. So any
dotted-path import of the protocol modules pulls torch into the driver. Hence the small literal
`_SIGNATURES` table below.
"""

from __future__ import annotations

import importlib

from cosmos_framework.posttrain.workers.worker_group import Mirror, Partition, Placement, RankAligned, Sharded

DispatchSpec = RankAligned | Sharded | Mirror

# Literal (kind, method) -> ordered positional parameter names. Hand-maintained rather than
# reflected off the Rollout/Trainer Protocols: their dotted-path import pulls torch onto the
# driver (see module docstring), which this module must stay free of.
_SIGNATURES: dict[tuple[str, str], tuple[str, ...]] = {
    ("rollout", "generate"): ("prompts",),
    ("trainer", "train"): ("batch",),
    ("trainer", "train_window"): ("batch",),
    # The π_old ahead pass. A DISPATCH entry alone is NOT enough: without a name for the positional
    # arg, `bind_param_names` yields None, no spec matches, `take_control_kwargs` strips nothing, and
    # the control kwargs land on the body as `compute_old_logprobs(batch, mini=...) -> TypeError`.
    # This table and DISPATCH must be edited together for any new selected method.
    ("trainer", "compute_old_logprobs"): ("batch",),
    ("trainer", "compute_reference_logprobs"): ("batch",),
    ("reward", "score_with_provider_report"): ("trajectories",),
    ("buffer", "put_samples"): ("trajectories",),
    ("reference", "score"): ("trajectories",),
    ("teacher", "score"): ("trajectories",),
    ("teacher", "score_signals"): ("trajectories",),
    ("critic", "predict"): ("trajectories",),
    ("critic", "score_values"): ("trajectories",),
    ("trainer", "prepare_batch"): ("trajectories",),
    ("trainer", "prepare_ppo_targets"): ("trajectories",),
    ("critic", "install_targets"): ("targets",),
}

# The π_old and frozen-reference passes are ordered. Each pass and train must receive the same rows
# for each (mini, micro, rank). GRPO opts into selection via the control kwargs. DPO shares
# this role-kind edge and passes none, so take_control_kwargs forwards its full batch (§3.4).
_TRAIN_BATCH = Sharded(
    reduce="cosmos_framework.posttrain.workers.dispatch:concat_batches",
    select="cosmos_framework.posttrain.workers.dispatch:select_chunk",
    select_params=(
        "mini",
        "micro",
        "n_mini",
        "n_micro",
        "ahead_pass",
        "shuffle",
        "balance",
        "balance_train_samples",
        "train_order",
        "train_token_budget",
        "expected_rows",
    ),
    partition=Partition(
        fn="cosmos_framework.posttrain.workers.dispatch:partition_train_rows",
        slots="cosmos_framework.posttrain.workers.dispatch:train_partition_slots",
        slot="cosmos_framework.posttrain.workers.dispatch:train_partition_slot",
        routing_params=("ahead_pass",),
    ),
)

# Topology-independent, placement-independent routing defaults. Both entries hold
# at EVERY topology and degenerate to op="one" (a single forwarded ref, byte-identical to the
# pre-dispatch path) whenever producer units == consumer replicas — so a symmetric or single-cell
# loop never pays for them. The string refs are resolved actor-side by `resolve_fn`:
#   - train/batch  reduce (FanIn): P > R_c routes n contiguous producer units per consumer replica,
#                  concat_batches merges the trajectory lists (workers/dispatch.py).
#   - generate/prompts split (FanOut): R_c > P shares one producer ref across s replicas, each
#                  keeping its 1/s slice via split_prompts (roles/env/dataset.py) — the asymmetric
#                  data-parallel rollout edge (e.g. data (R,1) -> rollout (s·R, K)).
#                  Passing chunk_size/version opts into spread placement (workers/sample_placement.py).
DISPATCH: dict[tuple[str, str, str], DispatchSpec] = {
    ("trainer", "train", "batch"): _TRAIN_BATCH,
    ("trainer", "compute_old_logprobs", "batch"): _TRAIN_BATCH,
    ("trainer", "compute_reference_logprobs", "batch"): _TRAIN_BATCH,
    ("rollout", "generate", "prompts"): Sharded(
        split="cosmos_framework.posttrain.roles.env.dataset:split_prompts",
        placement=Placement(
            realize="cosmos_framework.posttrain.workers.sample_placement:generate_spread",
            params=("chunk_size", "version"),
        ),
    ),
    ("buffer", "put_samples", "trajectories"): Sharded(
        reduce="cosmos_framework.posttrain.workers.dispatch:concat_batches"
    ),
    ("reference", "score", "trajectories"): Sharded(
        reduce="cosmos_framework.posttrain.workers.dispatch:concat_batches",
        select="cosmos_framework.posttrain.workers.dispatch:select_model_dp",
        rank_partitioned=True,
    ),
    ("critic", "predict", "trajectories"): Sharded(
        reduce="cosmos_framework.posttrain.workers.dispatch:concat_batches",
        select="cosmos_framework.posttrain.workers.dispatch:select_model_dp",
        rank_partitioned=True,
    ),
    ("trainer", "prepare_batch", "trajectories"): Sharded(
        reduce="cosmos_framework.posttrain.workers.dispatch:concat_batches",
        select="cosmos_framework.posttrain.workers.dispatch:select_model_dp",
        rank_partitioned=True,
    ),
    ("trainer", "prepare_ppo_targets", "trajectories"): Sharded(
        reduce="cosmos_framework.posttrain.workers.dispatch:concat_batches",
        select="cosmos_framework.posttrain.workers.dispatch:select_model_dp",
        rank_partitioned=True,
    ),
    ("critic", "install_targets", "targets"): Sharded(
        reduce="cosmos_framework.posttrain.workers.dispatch:concat_batches",
        select="cosmos_framework.posttrain.workers.dispatch:select_model_dp",
        rank_partitioned=True,
    ),
}

# Algorithm-specific method contracts override the generic role defaults without putting routing
# markers in the control loop. Online WFM currently produces one distinct sample on every model
# rank, so every data edge is exact-rank SPMD. A future disaggregated NFT layout changes this table
# and placement declarations; ``online_nft_step`` remains untouched.
_WHOLE_BATCH = Sharded(reduce="cosmos_framework.posttrain.workers.dispatch:concat_batches", rank_partitioned=True)

PROFILE_DISPATCH: dict[str, dict[tuple[str, str, str], DispatchSpec]] = {
    # PPO over recorded rows (`algorithm/ppo/rows.py`): every model rank receives the WHOLE row batch --
    # the producer's rank shares concatenated -- and returns its own `balanced_plan` share, so the next
    # consumer's concatenation holds each row exactly once. Rows are references to recordings, so the
    # whole batch is light; targets span rows of one episode, which a model-DP shard would split.
    "agent_ppo": {
        ("reference", "score", "trajectories"): _WHOLE_BATCH,
        ("critic", "predict", "trajectories"): _WHOLE_BATCH,
        ("critic", "score_values", "trajectories"): _WHOLE_BATCH,
        ("trainer", "prepare_batch", "trajectories"): _WHOLE_BATCH,
        ("critic", "install_targets", "targets"): _WHOLE_BATCH,
    },
    # MOPD (`control/loop/mopd.py`): every lane receives its group's entire input. Independent vLLM
    # groups get disjoint slices, then their leaders' rows rejoin in source order. For shared FSDP
    # teachers, the next teacher or replay concatenates the lanes' partitioned results.
    "mopd": {
        ("teacher", "score", "trajectories"): _WHOLE_BATCH,
        ("teacher", "score_signals", "trajectories"): _WHOLE_BATCH,
        ("buffer", "put_samples", "trajectories"): _WHOLE_BATCH,
    },
    # MOPD over recorded rows: the same teacher pool as above,
    # then each policy rank selects its token-balanced chunk from the combined result directly.
    "agent_mopd": {
        ("teacher", "score", "trajectories"): _WHOLE_BATCH,
        ("teacher", "score_signals", "trajectories"): _WHOLE_BATCH,
        ("trainer", "train", "batch"): Sharded(
            reduce="cosmos_framework.posttrain.workers.dispatch:concat_batches",
            select="cosmos_framework.posttrain.workers.dispatch:select_chunk",
            select_params=_TRAIN_BATCH.select_params,
            rank_partitioned=True,
        ),
    },
    "nft": {
        ("rollout", "generate", "prompts"): RankAligned(),
        ("reward", "score_with_provider_report", "trajectories"): RankAligned(),
        ("buffer", "put_samples", "trajectories"): RankAligned(),
        ("trainer", "train", "batch"): RankAligned(),
        ("trainer", "train_window", "batch"): RankAligned(),
    },
}

# Token-budget plans have data-dependent microstep counts. Their partition function excludes
# the current mini/micro coordinates and n_micro, so all optimizer windows reuse the prepared slots.
_TOKEN_TRAIN_BATCH = Sharded(
    reduce="cosmos_framework.posttrain.workers.dispatch:concat_batches",
    select="cosmos_framework.posttrain.workers.token_batching:select_token_chunk",
    select_params=(
        "mini",
        "micro",
        "n_mini",
        "n_micro",
        "ahead_pass",
        "shuffle",
        "balance",
        "balance_train_samples",
        "train_token_budget",
        "packing_micro_counts",
        "token_pack_strategy",
        "recorded_slots",
    ),
    partition=Partition(
        fn="cosmos_framework.posttrain.workers.token_batching:partition_token_rows",
        slots="cosmos_framework.posttrain.workers.token_batching:token_partition_slots",
        slot="cosmos_framework.posttrain.workers.token_batching:token_partition_slot",
        routing_params=("ahead_pass",),
    ),
)
PROFILE_DISPATCH["grpo_token_packing"] = {
    ("trainer", method, "batch"): _TOKEN_TRAIN_BATCH
    for method in ("train", "compute_old_logprobs", "compute_reference_logprobs")
}
# Independent teachers return one joined batch; an FSDP teacher returns distinct
# scored shards. The packed student must collect each shard once before ID selection.
PROFILE_DISPATCH["agent_mopd_token_packing"] = {
    **PROFILE_DISPATCH["agent_mopd"],
    ("trainer", "train", "batch"): Sharded(
        reduce=_TOKEN_TRAIN_BATCH.reduce,
        select=_TOKEN_TRAIN_BATCH.select,
        select_params=_TOKEN_TRAIN_BATCH.select_params,
        partition=_TOKEN_TRAIN_BATCH.partition,
        rank_partitioned=True,
    ),
}

# Producer methods whose result is one shard per context-parallel group: every member of a group
# computes the same value, and a rank-partitioned edge routes only the group's first lane
# (`GridBackend._dispatch_from_spec`). `GridBackend.submit` therefore has the other lanes drop the
# bulk they pack at egress, which no reader would ever pull or release; a rank-partitioned edge
# over a context-parallel producer missing from this set fails at dispatch instead of leaking it.
# The entries assume text PPO's one-shard-per-group results under any dispatch profile; agent PPO,
# whose profile routes recorded rows instead, refuses context parallelism (`entrypoints/agent_ppo.py`).
CONTEXT_PARALLEL_SHARD_OUTPUTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("reference", "score"),
        ("critic", "predict"),
        ("trainer", "prepare_batch"),
    }
)


def lookup(
    kind: str,
    method: str,
    param: str,
    *,
    dispatch_profile: str | None = None,
) -> DispatchSpec | None:
    """Registry default for a call-site arg (precedence tier 2). None ⇒ no
    registry entry; caller falls through to a call-site marker check then the bare path.

    Args:
        kind: The consumer role kind (e.g. ``"trainer"``, ``"rollout"``).
        method: The role method being dispatched (e.g. ``"train"``, ``"generate"``).
        param: The parameter name of the arg being routed.

    Returns:
        The registered `RankAligned`/`Sharded`/`Mirror` routing spec for
        ``(kind, method, param)``, or ``None`` if none.
    """
    key = (kind, method, param)
    if dispatch_profile is not None:
        profile = PROFILE_DISPATCH.get(dispatch_profile)
        if profile is None:
            raise ValueError(
                f"unknown dispatch profile {dispatch_profile!r}; supported profiles are {sorted(PROFILE_DISPATCH)}"
            )
        scoped = profile.get(key)
        if scoped is not None:
            return scoped
    return DISPATCH.get(key)


def resolve_fn(ref: str):
    """Import a `"module:attr"` string reference (actor-side use — the actor already
    imports the role module that defines `attr`, so this stays torch-free on the driver
    even though the resolved callable may not be).

    Args:
        ref: A ``"module:attr"`` reference; malformed (no ``":"``) raises `ValueError`.

    Returns:
        The `attr` object imported from `module` (the resolved `reduce`/`split` callable).
    """
    if ":" not in ref:
        raise ValueError(f"malformed function reference (expected 'module:attr'): {ref!r}")
    module_name, _, attr_name = ref.partition(":")
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def bind_param_names(kind: str, method: str, args: tuple, kw: dict) -> list[str | None]:
    """Map a call's positional `args` / keyword `kw` onto the parameter names `lookup`
    expects. Positional args bind via `_SIGNATURES[(kind, method)]` by position — `None`
    for positions beyond the known signature (or an unknown `(kind, method)` entirely, so
    every position is unbindable). Keyword args already carry their own name.

    Args:
        kind: The role kind used to key `_SIGNATURES`.
        method: The role method used to key `_SIGNATURES`.
        args: The call's positional args, bound by position to the signature's parameter names.
        kw: The call's keyword args, each already carrying its own name.

    Returns:
        One name per arg in order — positional names (or ``None`` past the known signature), then the
        keyword keys.
    """
    names = _SIGNATURES.get((kind, method), ())
    bound: list[str | None] = [names[i] if i < len(names) else None for i in range(len(args))]
    bound.extend(kw.keys())
    return bound

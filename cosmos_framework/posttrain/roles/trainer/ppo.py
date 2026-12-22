# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""PPO policy trainer body."""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from cosmos_framework.posttrain.algorithm.ppo.batch import (
    PPOUpdatePlan,
    ppo_row_batch_metrics,
    prepare_ppo_row_targets,
    prepare_ppo_training_batch,
)
from cosmos_framework.posttrain.algorithm.ppo.objective import (
    POLICY_WINDOW_WEIGHTED,
    episode_policy_logprobs,
    forward_episode_policy,
    make_ppo_policy_objective,
)
from cosmos_framework.posttrain.algorithm.ppo.records import PPORoleUpdateReceipt
from cosmos_framework.posttrain.algorithm.ppo.row_objective import (
    BYPASS,
    RECOMPUTE,
    ROW_POLICY_EPOCH_METRICS,
    ROW_POLICY_WINDOW_WEIGHTED,
    TOKEN_MEAN,
    make_ppo_row_policy_objective,
    score_row_logprobs,
)
from cosmos_framework.posttrain.algorithm.ppo.rows import (
    RowAnchorLogprobs,
    attach_row_overlays,
    row_anchor,
    row_batch_digest,
    row_digest,
    row_scores,
    trajectory_to_row,
)
from cosmos_framework.posttrain.algorithm.ppo.views import (
    PPOPreparedBatchReceipt,
    PPOTrainingEpisode,
    canonical_digest,
    global_batch_digest,
    prepared_batch_receipt,
    processor_inputs_for_role,
    project_rollout_for_role,
    training_episode_to_trajectory,
    training_target_to_trajectory,
    trajectory_digest,
    trajectory_ppo_scores,
    trajectory_to_training_episode,
)
from cosmos_framework.posttrain.algorithm.primitives.logprob_gap import logprob_gap_stats
from cosmos_framework.posttrain.algorithm.primitives.policy_forward import tiled_policy_vocab_size
from cosmos_framework.posttrain.model.context_parallel import (
    context_parallel_group,
    refuse_context_parallel_rows,
    shard_episode_inputs,
)
from cosmos_framework.posttrain.model.policy_projection import validate_projection_parallelism
from cosmos_framework.posttrain.model.ppo import (
    episode_model_inputs,
    prepare_deterministic_ppo_forward,
)
from cosmos_framework.posttrain.model.value import (
    model_device,
)
from cosmos_framework.posttrain.roles.trainer.llm import LLMTrainer
from cosmos_framework.posttrain.roles.trainer.ppo_runtime import (
    PPOTrainableRole,
    model_dp_coordinate,
    run_cached_ppo_minibatch,
    run_ppo_batch_update,
    validate_ppo_metrics,
)
from cosmos_framework.posttrain.schema import Trajectory
from cosmos_framework.posttrain.utils.dist import (
    collective_device,
    raise_if_any_rank_failed,
    rank_identical,
    run_rank_converged,
)
from cosmos_framework.posttrain.workers.train_order import lpt_rank_share


def _gather_variable_length_1d(local: torch.Tensor) -> torch.Tensor:
    """Gather a variable-length 1D tensor in rank order over the model world."""
    if local.ndim != 1:
        raise ValueError(f"on-policy delta gather requires a 1D tensor, got shape {tuple(local.shape)!r}")
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return local
    length = torch.tensor(local.numel(), dtype=torch.int64, device=local.device)  # []
    lengths = [torch.zeros_like(length) for _ in range(dist.get_world_size())]
    dist.all_gather(lengths, length)
    counts = [int(value.item()) for value in lengths]
    max_count = max(counts)
    padded = torch.zeros(max_count, dtype=local.dtype, device=local.device)  # [N_max]
    padded[: local.numel()] = local
    gathered = [torch.empty_like(padded) for _ in counts]
    dist.all_gather(gathered, padded)
    return torch.cat([value[:count] for value, count in zip(gathered, counts, strict=True)])


def _global_on_policy_delta_percentiles(local_delta: torch.Tensor) -> torch.Tensor:
    """Return exact p95/p99 over all variable-length model-DP delta shards."""
    global_delta = _gather_variable_length_1d(local_delta)
    if global_delta.numel() == 0 or not bool(torch.isfinite(global_delta).all()):
        raise ValueError("global policy on-policy deltas are empty or non-finite")
    levels = torch.tensor((0.95, 0.99), dtype=torch.float64, device=global_delta.device)  # [2]
    return torch.quantile(global_delta.double(), levels)  # [2]


class PPOPolicyLifecycle(PPOTrainableRole):
    """Own policy optimization only; behavior and reference tensors stay fixed.

    This is the shared causal engine with the PPO policy `Objective` injected, not a second
    optimizer body: the engine owns the accumulation window, finite checks, clipping, ``opt.step``,
    the scheduler, and the durable optimizer counter. PPO contributes only engine configuration and
    hook bodies -- a deterministic update-mode forward, a rank-converged window opening, a post-step
    finite check, and the optimizer-step scheduler clock -- plus `fail_stop` non-finite handling,
    because an on-policy update whose counter is a controller contract cannot silently skip.

    The engine is bound by the concrete subclass: `PPOPolicyTrainer` on the posttrain ``LLMTrainer``,
    `integrations/framework_trainer/ppo.py::FrameworkPPOPolicyTrainer` on the framework backend
    (`roles/trainer/factory.py::ppo_role_type` selects by ``rl.trainer_backend``).

    The loss coefficients are bound ONCE, at construction, because the objective's exact-resume
    identity is derived from them; `update_cached_minibatch` still accepts them per call (the
    controller's current wire shape) and rejects any value that disagrees with the bound objective.
    """

    temperature: float
    policy_clip: float
    entropy_coef: float
    jsd_coef: float
    jsd_beta: float
    gamma: float
    gae_lambda: float
    reference_kl_coef: float

    def __init__(
        self,
        model: Any,
        optimizer: torch.optim.Optimizer,
        *,
        scheduler: Any = None,
        temperature: float = 1.0,
        max_grad_norm: float = 0.0,
        force_finite_grads: bool = True,
        policy_clip: float = 0.2,
        entropy_coef: float = 0.0,
        jsd_coef: float = 0.0,
        jsd_beta: float = 0.5,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        reference_kl_coef: float = 0.01,
        checkpoint_identity: Mapping[str, Any] | None = None,
        grad_accum: int = 1,
        parallel_dims: Any = None,
        checkpoint_manager: Any = None,
        recorded_rows: bool = False,
        loss_reduction: str = TOKEN_MEAN,
        old_logprob_source: str,
        dual_clip: float | None = None,
        transfer_dtype: str | None = None,
    ) -> None:
        refuse_context_parallel_rows(recorded_rows, parallel_dims)
        validate_projection_parallelism(parallel_dims, model)
        if not 0.01 <= float(temperature) < float("inf"):
            raise ValueError(f"temperature must be finite and >= 0.01 to match vLLM, got {temperature}")
        if not 0.0 <= float(max_grad_norm) < float("inf"):
            raise ValueError(f"max_grad_norm must be finite and non-negative, got {max_grad_norm}")
        if recorded_rows:
            # A recorded row's behavior logprob is the engine's processed logprob at the run's sampling temperature
            # (serving/sampling.py), which is what a bypassed π_old reads and what the actor scores at; the row
            # objective has no entropy or JSD term.
            if float(entropy_coef) != 0.0 or float(jsd_coef) != 0.0:
                raise ValueError("recorded PPO rows train without entropy or JSD terms")
            objective = make_ppo_row_policy_objective(
                policy_clip=policy_clip,
                loss_reduction=loss_reduction,
                old_logprob_source=old_logprob_source,
                temperature=float(temperature),
                dual_clip=dual_clip,
            )
            objective.identity.update(
                {"entropy_coef": 0.0, "jsd_coef": 0.0, "jsd_beta": float(jsd_beta), "temperature": float(temperature)}
            )
        elif loss_reduction != TOKEN_MEAN:
            raise ValueError(f"text PPO episodes reduce {TOKEN_MEAN!r}, got loss_reduction={loss_reduction!r}")
        elif old_logprob_source != BYPASS:
            raise ValueError(
                f"text PPO episodes train on their rollout logprobs as π_old: old_logprob_source must be {BYPASS!r}, "
                f"got {old_logprob_source!r}"
            )
        else:
            objective = make_ppo_policy_objective(
                policy_clip=policy_clip,
                entropy_coef=entropy_coef,
                jsd_coef=jsd_coef,
                jsd_beta=jsd_beta,
                temperature=temperature,
                dual_clip=dual_clip,
            )
        for name, value in (("gamma", gamma), ("gae_lambda", gae_lambda)):
            if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1], got {value!r}")
        if not math.isfinite(float(reference_kl_coef)) or float(reference_kl_coef) < 0.0:
            raise ValueError(f"reference_kl_coef must be finite and non-negative, got {reference_kl_coef!r}")
        objective.identity.update(
            {
                "gamma": float(gamma),
                "gae_lambda": float(gae_lambda),
                "reference_kl_coef": float(reference_kl_coef),
            }
        )
        if checkpoint_identity is not None:
            objective.identity["ppo_recipe"] = dict(checkpoint_identity)
        super().__init__(
            model,
            objective,
            optimizer,
            lr_scheduler=scheduler,
            max_grad_norm=max_grad_norm,
            force_finite_grads=force_finite_grads,
            # A rejected window must reach the controller: its optimizer counter is a durable
            # cross-role contract with no way to express "this step did not happen".
            nonfinite_update="fail_stop",
            # Every policy rank holds trajectories, so an empty gradient inventory anywhere is a
            # placement fault rather than the usual vacuously finite result.
            require_gradients=True,
            grad_accum=grad_accum,
            checkpoint_manager=checkpoint_manager,
            transfer_dtype=transfer_dtype,
        )
        self.temperature = float(temperature)
        self.policy_clip = float(objective.identity["policy_clip"])
        self.entropy_coef = float(objective.identity["entropy_coef"])
        self.jsd_coef = float(objective.identity["jsd_coef"])
        self.jsd_beta = float(objective.identity["jsd_beta"])
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.reference_kl_coef = float(reference_kl_coef)
        # Take ownership of the publication clock immediately: PPO publishes on the OUTER policy
        # version, so the base class's optimizer-lockstep fallback would report minibatch steps.
        self.set_publication_version(0)
        # The role's LIVE model-DP factorization, which is what makes it able to derive its own
        # share of an update plan (`roles/trainer/ppo_runtime.py::model_dp_coordinate`). None is legitimate:
        # a single-device build, or a torchrun/spawn world where the default process group IS the
        # model world.
        self._recorded_rows = bool(recorded_rows)
        self._old_logprob_source = old_logprob_source
        self._initialize_ppo_role("policy", parallel_dims, digest=row_digest if recorded_rows else trajectory_digest)
        self._prepared_receipt: PPOPreparedBatchReceipt | None = None

    @property
    def policy_version(self) -> int:
        """Outer policy version, the weight-publication clock this role owns."""
        return self.publication_version()

    # ``_restore_optimizer_step`` is the shared engine's: it rewinds the durable clocks AND clears
    # the accumulation window and any partial-update poison, which is what makes checkpoint restore
    # the documented recovery path for this role.

    def _reduce_advantage_stats(self, stats: torch.Tensor) -> torch.Tensor:
        """Sum advantage moments across the complete policy model-DP world.

        Every rank of a context-parallel group holds the same shard, so the world sum counts each
        shard once per member; dividing by the CP degree recovers the per-shard total.
        """
        import torch.distributed as dist

        reduced = stats.clone()
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return reduced
        # Batch preparation builds these moments in float64 on CPU, while the policy's process
        # group is the accelerator group. Reducing the CPU tensor directly raises "No backend type
        # associated with device type cpu" unless a gloo group also happens to exist, so stage the
        # pair on the collective's own device and return it in the caller's device and dtype.
        staged = reduced.to(device=collective_device())
        dist.all_reduce(staged, op=dist.ReduceOp.SUM)
        return (staged / self._context_parallel).to(device=reduced.device, dtype=reduced.dtype)

    def prepare_batch(
        self,
        trajectories: list[Trajectory],
    ) -> tuple[Trajectory, ...]:
        """Compute PPO targets from trajectories enriched by reward, reference, and critic roles."""
        if self._recorded_rows:
            return self._prepare_rows(trajectories)
        # The ingress hands this rank one model-DP shard, so the identity must name the COMPLETE
        # batch: the controller compares whole receipts and then feeds one rank's id back to every
        # rank as its own cache key.
        batch_id = global_batch_digest(trajectories, context_parallel=self._context_parallel)
        policy_rollout = project_rollout_for_role(trajectories, "policy", batch_id=batch_id)
        joined = tuple(
            (base, *trajectory_ppo_scores(source)) for base, source in zip(policy_rollout, trajectories, strict=True)
        )
        episodes = tuple(item[1] for item in joined)
        reference_scores = tuple(item[2] for item in joined)
        critic_scores = tuple(item[3] for item in joined)
        training = prepare_ppo_training_batch(
            episodes,
            reference_scores,
            critic_scores,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            reference_kl_coef=self.reference_kl_coef,
            reduce_stats=self._reduce_advantage_stats,
        )
        cached = tuple(
            training_episode_to_trajectory(base, item)
            for (base, _episode, _reference, _critic), item in zip(joined, training, strict=True)
        )
        self._ppo_cache.install(batch_id, cached)
        try:
            self._prepared_receipt = prepared_batch_receipt(batch_id, training, context_parallel=self._context_parallel)
            targets = tuple(
                training_target_to_trajectory(base, item)
                for (base, _episode, _reference, _critic), item in zip(joined, training, strict=True)
            )
            return targets
        except Exception:
            self._ppo_cache.abort(batch_id)
            self._prepared_receipt = None
            raise

    def _prepare_rows(self, trajectories: list[Trajectory]) -> tuple[Trajectory, ...]:
        """Targets of a whole recorded-row batch, computed over whole episodes on every rank.

        Every rank receives the whole batch (the critic's shares concatenated) and computes the same
        targets, so the advantage statistics are global without a collective. It caches the whole
        batch and returns its own ``lpt_rank_share`` share, so the shares of all ranks partition it.
        """
        if not trajectories:
            raise ValueError("policy prepare received an empty row batch")
        batch_id = row_batch_digest(trajectories)
        scored = [row_scores(trajectory) for trajectory in trajectories]
        for row, critic, _reference, _targets in scored:
            if critic is None:
                raise ValueError(f"PPO row {row.row_id} reached the policy without its critic values")
        targets = prepare_ppo_row_targets(
            [(row, critic, reference) for row, critic, reference, _targets in scored],
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            reference_kl_coef=self.reference_kl_coef,
        )
        cached = tuple(
            attach_row_overlays(trajectory, targets=item)
            for trajectory, item in zip(trajectories, targets, strict=True)
        )
        self._ppo_cache.install(batch_id, cached)
        try:
            order = sorted(range(len(cached)), key=lambda index: cached[index].id)
            self._prepared_receipt = PPOPreparedBatchReceipt(
                batch_id=batch_id,
                episode_ids=tuple(cached[index].id for index in order),
                policy_version=scored[0][0].policy_version,
                target_digests=tuple(canonical_digest(targets[index]) for index in order),
                batch_metrics=ppo_row_batch_metrics(
                    [
                        (row, critic, reference, item)
                        for (row, critic, reference, _t), item in zip(scored, targets, strict=True)
                    ]
                ),
            )
            _dp_rank, dp_world = model_dp_coordinate(self._parallel_dims)
            return tuple(lpt_rank_share(cached, dp_rank=_dp_rank, dp_world=dp_world)[0])
        except Exception:
            self._ppo_cache.abort(batch_id)
            self._prepared_receipt = None
            raise

    def prepared_batch_receipt(self, batch_id: str | None = None) -> PPOPreparedBatchReceipt:
        """Return the tiny global receipt created by ``prepare_batch``."""
        receipt = self._prepared_receipt
        if receipt is None:
            raise RuntimeError("policy has no prepared PPO batch receipt")
        if batch_id is not None and receipt.batch_id != batch_id:
            raise RuntimeError(
                f"policy prepared receipt is stale: requested {batch_id!r}, active is {receipt.batch_id!r}"
            )
        # Also proves the trajectory cache still owns the same live batch.
        self._ppo_cache.digest_map(receipt.batch_id)
        return receipt

    def clear_batch(self, batch_id: str) -> None:
        """Strictly clear a successfully consumed policy cache."""
        self._ppo_cache.clear(batch_id)
        self._prepared_receipt = None

    def abort_batch(self, batch_id: str) -> None:
        """Retry-safe force cleanup for a partially installed policy cache."""
        self._ppo_cache.abort(batch_id)
        if self._prepared_receipt is not None and self._prepared_receipt.batch_id == batch_id:
            self._prepared_receipt = None

    def _cached_training(
        self,
        batch_id: str,
        episode_ids: tuple[str, ...] | list[str],
    ) -> tuple[list[PPOTrainingEpisode], dict[str, Mapping[str, Any]]]:
        trajectories = self._ppo_cache.select(batch_id, episode_ids)
        training = [trajectory_to_training_episode(trajectory) for trajectory in trajectories]
        inputs = {trajectory.id: processor_inputs_for_role(trajectory, "policy") for trajectory in trajectories}
        return training, inputs

    def score_cached_on_policy_metrics(
        self,
        batch_id: str,
    ) -> dict[str, float]:
        """Recompute this rank's OWN cached shard against its immutable behaviour logprobs.

        The controller names only the batch. Which episodes this rank scores is a consequence of
        which episodes its cache holds, so there is no second, controller-computed partition that
        could disagree with the first one; the metrics are reduced over the complete model world
        inside `score_on_policy_metrics`. This is ordinary algorithm-correctness evidence, not
        acceptance evidence: no threshold, hash, or report schema is involved.
        """
        if self._recorded_rows:
            raise RuntimeError("recorded rows report their train/serve logprob gap from the training forward")
        episode_ids = self._ppo_cache.episode_ids(batch_id)
        training, inputs = self._cached_training(batch_id, episode_ids)
        return self.score_on_policy_metrics(training, policy_clip=self.policy_clip, inputs_by_episode=inputs)

    def _global_episode_ids(self, batch_id: str) -> tuple[str, ...]:
        """Return the batch's complete episode order, as the prepared receipt recorded it."""
        receipt = self.prepared_batch_receipt(batch_id=batch_id)
        return receipt.episode_ids

    def train_batch(
        self,
        batch_id: str,
        plan: PPOUpdatePlan,
    ) -> PPORoleUpdateReceipt:
        """Run the policy's COMPLETE update window over one prepared batch.

        The controller calls this once per outer iteration and reads one receipt. Everything the
        old controller-side scheduler did — epochs, global minibatches, the model-DP split, and the
        per-minibatch optimizer counter — happens here, where the cache and the live
        ``ParallelDims`` that determine it actually live. Recorded rows under
        ``old_logprob_source="recompute"`` first fix the whole batch's π_old (``_fix_old_logprobs``).
        """

        def update(microbatches: list[list[str]]) -> dict[str, float | int]:
            return self.update_cached_minibatch(
                batch_id,
                microbatches,
                policy_clip=self.policy_clip,
                entropy_coef=self.entropy_coef,
                jsd_coef=self.jsd_coef,
                jsd_beta=self.jsd_beta,
            )

        cached = self._ppo_cache.episode_ids(batch_id)
        anchor_metrics: dict[str, float] = {}
        if self._recorded_rows and self._old_logprob_source == RECOMPUTE:
            anchor_metrics = self._fix_old_logprobs(batch_id, cached)
        receipt = run_ppo_batch_update(
            role="policy",
            batch_id=batch_id,
            plan=plan,
            global_episode_ids=self._global_episode_ids(batch_id),
            cached_episode_ids=cached,
            parallel_dims=self._parallel_dims,
            optimizer_step=lambda: self.optimizer_step,
            update=update,
            rows=self._ppo_cache.select(batch_id, cached) if self._recorded_rows else None,
            epoch_metrics=ROW_POLICY_EPOCH_METRICS if self._recorded_rows else frozenset(),
        )
        return dataclasses.replace(receipt, metrics={**receipt.metrics, **anchor_metrics})

    def _fix_old_logprobs(self, batch_id: str, row_ids: Sequence[str]) -> dict[str, float]:
        """Fix the whole row batch's π_old: the actor's own logprobs before its first optimizer step of the batch.

        Every rank holds the whole batch. Each forwards its ``lpt_rank_share`` share without gradients through the
        training forward's own path and mode (``score_row_logprobs`` after ``_prepare_update_model``), as many
        forwards as every peer (a short rank runs zero-weight probes); the shares are gathered and every rank
        attaches the whole batch's anchor to its cache, so every epoch and minibatch of the batch, on whichever
        rank, reads the same π_old. A batch whose anchor is already fixed is refused: none is recomputed, and
        none is completed after an update. The anchor leaves with the batch (``clear_batch``/``abort_batch``).

        Returns the anchor's gap to the behavior logprobs over every chain action of the batch -- the train/rollout
        gap at unchanged weights -- and the slowest rank's seconds for the pass, identical on every rank.
        """
        import torch.distributed as dist

        started = time.monotonic()
        rows = self._ppo_cache.select(batch_id, row_ids)

        def preflight() -> None:
            fixed = [row.id for row in rows if row_anchor(row) is not None]
            if fixed:
                raise RuntimeError(f"policy batch {batch_id}: π_old is already fixed for {len(fixed)} rows")

        run_rank_converged(preflight, "policy π_old anchor preflight")
        dp_rank, dp_world = model_dp_coordinate(self._parallel_dims)
        own, width = lpt_rank_share(rows, dp_rank=dp_rank, dp_world=dp_world)
        self._prepare_update_model()
        local: dict[str, tuple[float, ...]] = {}
        for index in range(width):
            trajectory = own[index] if index < len(own) else None
            logprobs = score_row_logprobs(self.model, trajectory, self.temperature)
            if trajectory is not None:
                local[trajectory.id] = logprobs
        # Each share carries its rank's forward seconds, so every rank reports the same (slowest) time.
        share = (local, time.monotonic() - started)
        shares: list[tuple[dict[str, tuple[float, ...]], float] | None] = [share]
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            shares = [None] * dist.get_world_size()
            dist.all_gather_object(shares, share)

        def merge() -> dict[str, tuple[float, ...]]:
            anchors: dict[str, tuple[float, ...]] = {}
            for gathered in shares:
                if gathered is None:
                    raise RuntimeError("policy π_old anchor all-gather returned an incomplete share set")
                for row_id, logprobs in gathered[0].items():
                    # A model-parallel peer of the same DP rank scores the same rows to the same values.
                    if row_id in anchors and anchors[row_id] != logprobs:
                        raise RuntimeError(f"policy π_old anchor of row {row_id} differs between ranks")
                    anchors[row_id] = logprobs
            if set(anchors) != {row.id for row in rows}:
                raise RuntimeError("policy π_old anchors do not cover the batch's rows exactly")
            return anchors

        anchors = run_rank_converged(merge, "policy π_old anchor gather")
        seconds = max(gathered[1] for gathered in shares if gathered is not None)
        self._ppo_cache.replace(
            batch_id,
            tuple(attach_row_overlays(row, anchor=RowAnchorLogprobs(anchors[row.id])) for row in rows),
            preserve_identity=True,
        )
        anchor = torch.tensor([value for row in rows for value in anchors[row.id]], dtype=torch.float32)  # [N]
        behavior = torch.tensor(
            [value for row in rows for value in trajectory_to_row(row).old_logprobs], dtype=torch.float32
        )  # [N]
        gap = logprob_gap_stats(anchor, behavior)
        return {
            "train/old_logprob_gap_mean": float(gap.mean),
            "train/old_logprob_gap_p99": float(gap.p99),
            "train/old_logprob_gap_frac": float(gap.gt_threshold_frac),
            "perf/old_logprob_seconds": float(seconds),
        }

    def update_cached_minibatch(
        self,
        batch_id: str,
        microbatches: list[list[str]],
        *,
        policy_clip: float,
        entropy_coef: float = 0.0,
        jsd_coef: float = 0.0,
        jsd_beta: float = 0.5,
    ) -> dict[str, float | int]:
        """Perform one policy optimizer step from ID-only microbatches."""
        return run_cached_ppo_minibatch(
            self,
            self._ppo_cache,
            batch_id,
            microbatches,
            role="policy",
            requested_coefficients={
                "policy_clip": policy_clip,
                "entropy_coef": entropy_coef,
                "jsd_coef": jsd_coef,
                "jsd_beta": jsd_beta,
            },
            bound_coefficients={
                "policy_clip": self.policy_clip,
                "entropy_coef": self.entropy_coef,
                "jsd_coef": self.jsd_coef,
                "jsd_beta": self.jsd_beta,
            },
            weighted=ROW_POLICY_WINDOW_WEIGHTED if self._recorded_rows else POLICY_WINDOW_WEIGHTED,
        )

    def score_on_policy_metrics(
        self,
        batch: list[PPOTrainingEpisode],
        *,
        policy_clip: float = 0.2,
        inputs_by_episode: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, float]:
        """Compare the pre-update HF policy with the immutable vLLM behaviour scores.

        Score each episode in aligned rank order, then reduce the pre-update scalars
        over the model world. Under context parallelism each rank scores the response tokens of
        its slices; those are disjoint across ranks, so the same reductions cover every token once.
        """
        if rank_identical(len(batch), "PPO on-policy trajectory count") == 0:
            raise ValueError("policy on-policy scoring received an empty batch")
        if not math.isfinite(policy_clip) or not 0.0 < policy_clip < 1.0:
            raise ValueError(f"policy_clip must be finite and in (0, 1), got {policy_clip}")
        prepare_deterministic_ppo_forward(self.model)
        device = model_device(self.model)
        group = context_parallel_group(self.model)

        def prepare() -> tuple[tuple[dict[str, Any], Sequence[int] | None], ...]:
            prepared: list[tuple[dict[str, Any], Sequence[int] | None]] = []
            for item in batch:
                episode = item.scored.episode
                inputs = episode_model_inputs(episode, device, inputs_by_episode, model=self.model)
                if group is None:
                    prepared.append((inputs, None))
                    continue
                local_inputs, shard = shard_episode_inputs(inputs, group)
                positions, offsets = shard.owned(len(episode.prompt_token_ids) - 1, len(episode.action_token_ids))
                local_inputs["logits_to_keep"] = torch.tensor(positions, dtype=torch.long, device=device)  # [M]
                prepared.append((local_inputs, offsets))
            return tuple(prepared)

        prepared_inputs = run_rank_converged(prepare, "policy on-policy input preparation")
        vocab_size = tiled_policy_vocab_size(self.model)
        log_ratios: list[torch.Tensor] = []
        clip_masks: list[torch.Tensor] = []
        reference_behavior_log_differences: list[torch.Tensor] = []
        policy_reference_log_differences: list[torch.Tensor] = []
        log_lower_ratio = math.log(1.0 - policy_clip)
        log_upper_ratio = math.log(1.0 + policy_clip)
        # ``inference_mode`` can leave model-created cache tensors permanently
        # marked as inference-only, which poisons the following PPO backward.
        with torch.no_grad():
            for episode_index, (item, (inputs, offsets)) in enumerate(zip(batch, prepared_inputs, strict=True)):
                output = forward_episode_policy(
                    self.model,
                    item,
                    inputs,
                    temperature=self.temperature,
                    entropy_coef=0.0,
                    jsd_coef=0.0,
                    device=device,
                    vocab_size=vocab_size,
                    episode_index=episode_index,
                    offsets=offsets,
                )
                (
                    valid_log_ratio,
                    outside_clip,
                    valid_reference_behavior_difference,
                    valid_policy_reference_difference,
                ) = run_rank_converged(
                    lambda item=item, output=output, offsets=offsets: self._on_policy_episode_terms(
                        item,
                        output,
                        device=device,
                        log_lower_ratio=log_lower_ratio,
                        log_upper_ratio=log_upper_ratio,
                        offsets=offsets,
                    ),
                    f"policy on-policy post-forward episode {episode_index}",
                )
                log_ratios.append(valid_log_ratio.double())  # [M]
                clip_masks.append(outside_clip)  # [M]
                reference_behavior_log_differences.append(valid_reference_behavior_difference.double())  # [M]
                policy_reference_log_differences.append(valid_policy_reference_difference.double())  # [M]
        log_ratio = torch.cat(log_ratios).double()  # [N]
        outside_clip = torch.cat(clip_masks)  # [N]
        reference_behavior_delta = torch.cat(reference_behavior_log_differences).double().abs()  # [N]
        policy_reference_delta = torch.cat(policy_reference_log_differences).double().abs()  # [N]
        delta = log_ratio.abs()  # [N]
        ratio = torch.exp(log_ratio)  # [N]
        multiplicative = torch.exp(delta)  # [N]
        delta_is_finite = torch.isfinite(delta).all()  # []
        ratio_is_finite = torch.isfinite(ratio).all()  # []
        multiplicative_is_finite = torch.isfinite(multiplicative).all()  # []
        reference_behavior_is_finite = torch.isfinite(reference_behavior_delta).all()  # []
        policy_reference_is_finite = torch.isfinite(policy_reference_delta).all()  # []
        validity_error: ValueError | None = None
        # A context-parallel slice holding only prompt positions scores no token; the global count
        # below must still be positive.
        if (
            (delta.numel() == 0 and group is None)
            or not bool(delta_is_finite)
            or not bool(ratio_is_finite)
            or not bool(multiplicative_is_finite)
            or not bool(reference_behavior_is_finite)
            or not bool(policy_reference_is_finite)
        ):
            validity_error = ValueError("policy on-policy statistics are empty or non-finite")
        raise_if_any_rank_failed(validity_error, "policy on-policy local statistics")

        def local_max(values: torch.Tensor) -> torch.Tensor:  # values: [N], returns []
            return values.max() if values.numel() else values.new_tensor(-math.inf)

        percentiles = _global_on_policy_delta_percentiles(delta)  # [2]
        global_max_log_weight = local_max(log_ratio).reshape(1)  # [1]

        import torch.distributed as dist

        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(global_max_log_weight, op=dist.ReduceOp.MAX)  # [1]
        scaled_weights = torch.exp(log_ratio - global_max_log_weight)  # [N]
        total = torch.stack(
            (
                delta.sum(),
                multiplicative.sum(),
                ratio.sum(),
                scaled_weights.sum(),
                scaled_weights.square().sum(),
                outside_clip.sum().double(),
                reference_behavior_delta.sum(),
                policy_reference_delta.sum(),
                torch.tensor(float(delta.numel()), dtype=torch.float64, device=device),
            )
        )  # [9]
        maxima = torch.stack(  # [4]
            (
                local_max(delta),
                local_max(ratio),
                local_max(reference_behavior_delta),
                local_max(policy_reference_delta),
            )
        )
        minimum = (ratio.min() if ratio.numel() else ratio.new_tensor(math.inf)).reshape(1)  # [1]

        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(total, op=dist.ReduceOp.SUM)  # [9]
            dist.all_reduce(maxima, op=dist.ReduceOp.MAX)  # [4]
            dist.all_reduce(minimum, op=dist.ReduceOp.MIN)  # [1]
        count = float(total[8].item())
        if count <= 0.0:
            raise ValueError("policy on-policy statistics are empty across the model world")
        ratio_sum = float(total[2].item())
        scaled_sum = float(total[3].item())
        importance_ess = min(1.0, scaled_sum**2 / (count * float(total[4].item())))
        metrics = {
            "behavior_logprob_delta_mean": float(total[0].item()) / count,
            "behavior_logprob_delta_max": float(maxima[0].item()),
            "behavior_logprob_multiplicative_mean": float(total[1].item()) / count,
            "behavior_logprob_delta_p95": float(percentiles[0].item()),
            "behavior_logprob_delta_p99": float(percentiles[1].item()),
            "initial_ratio_mean": ratio_sum / count,
            "initial_ratio_min": float(minimum.item()),
            "initial_ratio_max": float(maxima[1].item()),
            "initial_clip_fraction": float(total[5].item()) / count,
            "initial_importance_ess": importance_ess,
            "reference_behavior_logprob_delta_mean": float(total[6].item()) / count,
            "reference_behavior_logprob_delta_max": float(maxima[2].item()),
            "policy_reference_logprob_delta_mean": float(total[7].item()) / count,
            "policy_reference_logprob_delta_max": float(maxima[3].item()),
        }
        return validate_ppo_metrics(metrics)

    def _on_policy_episode_terms(
        self,
        item: PPOTrainingEpisode,
        output: Any,
        *,
        device: torch.device,
        log_lower_ratio: float,
        log_upper_ratio: float,
        offsets: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Postprocess one completed on-policy forward before the next aligned forward.

        ``offsets`` names the response tokens a context-parallel slice scored; None scores all T.
        S below is the scored token count.
        """
        episode = item.scored.episode
        current, _ = episode_policy_logprobs(item, output, self.temperature, device, offsets)  # [S]
        scored: Sequence[int] = range(len(episode.action_token_ids)) if offsets is None else offsets

        def owned(values: Sequence[Any]) -> list[Any]:
            return [values[offset] for offset in scored]

        old = torch.tensor(owned(episode.old_logprobs), dtype=torch.float32, device=device)  # [S]
        reference = torch.tensor(  # [S]
            owned(item.scored.reference.action_logprobs),
            dtype=torch.float32,
            device=device,
        )
        mask = torch.tensor(owned(episode.action_mask), dtype=torch.bool, device=device)  # [S]
        difference = current - old  # [S]
        valid_log_ratio = difference[mask]  # [M]
        valid_reference_behavior_difference = (reference - old)[mask]  # [M]
        valid_policy_reference_difference = (current - reference)[mask]  # [M]
        outside_clip = torch.logical_or(  # [M]
            valid_log_ratio < log_lower_ratio,
            valid_log_ratio > log_upper_ratio,
        )
        return (
            valid_log_ratio,
            outside_clip,
            valid_reference_behavior_difference,
            valid_policy_reference_difference,
        )

    def set_policy_version(self, policy_version: int) -> None:
        """Stamp one completed outer update without conflating minibatch steps."""
        if isinstance(policy_version, bool) or not isinstance(policy_version, int) or policy_version < 0:
            raise ValueError(f"policy_version must be a non-negative integer, got {policy_version!r}")
        if policy_version < self.policy_version:
            raise ValueError(f"policy_version cannot move backward from {self.policy_version} to {policy_version}")
        self.set_publication_version(policy_version)

    def iteration(self) -> int:
        """Return the outer policy version used by shared weight synchronization."""
        return self.policy_version


class PPOPolicyTrainer(PPOPolicyLifecycle, LLMTrainer):
    """The PPO policy role on the posttrain ``LLMTrainer`` engine (``rl.trainer_backend="posttrain"``)."""


__all__ = ["PPOPolicyLifecycle", "PPOPolicyTrainer"]

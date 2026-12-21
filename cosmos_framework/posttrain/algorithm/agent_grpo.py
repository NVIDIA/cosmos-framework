# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Clipped GRPO over replayed multi-turn agent segments: prompt-mean-token-mean, or verl's seq-mean-token-mean.

One optimizer window holds the rows of P prompts' complete episode groups. With m the loss mask of the tokens the
policy sampled and ℓ the token-level loss (the episode's advantage in the clipped surrogate, plus ``kl_beta`` times
the k3 penalty against a frozen reference when there is one), ``rl.loss_type`` picks the reduction:

* ``prompt-mean-token-mean``: L = (1/P) Σ_p Σ_{k,s,t} m_pkst ℓ_pkst / M_p, M_p = Σ_{k,s,t} m_pkst, so every prompt
  weighs the same however its episodes segment. A row contributes the numerator Σ_t m ℓ / M_p and the mass
  n_valid / M_p; the masses of a window sum to P.
* ``seq-mean-token-mean`` (verl's ``agg_loss`` under ``rl.trajectory_selection="longest"``, and multi-segment episodes
  under ``"all"``): L = (1/B) Σ_e (1/M_e) Σ_{s,t} m_est ℓ_est over the update's E kept episodes, B = P x G episodes
  (filtered episodes without a row included) and M_e the episode's trained tokens across its segments. A row of n_r
  tokens contributes the numerator Σ_t m ℓ / M_e and the mass ``(n_r / M_e) * (B / E)`` (``B / R`` when one row per
  episode); the masses sum to B.

The trainer divides the accumulated numerators by the window's mass once (``OBJECTIVE_WEIGHT_SUM``), so rank,
micro-batch and segment splits leave the gradient unchanged. π_θ is scored at the run's sampling temperature T.
π_old is the recorded processed rollout logprob at T (exact under ``SamplingContract``) under
``rl.use_rollout_logprobs_for_loss``, else this forward's own logprob, detached (verl's recomputed old logprob at one
optimizer step per batch, without its numerical noise). ``importance_sampling_level="sequence"`` is GSPO with the row
as its sequence. The reference, when ``kl_beta > 0``, is the frozen initial policy (``FrozenReference``, built beside
the policy by ``entrypoints/grpo.py::build_trainer``), scored at T as verl scores it; it routes naturally, never
replaying the recorded experts. Under routing replay the policy forward pins every position the engine recorded,
``[0, T-1)`` (prompt and tool context included), to its recorded experts, as miles' R3 does; the last position,
which no record describes, takes miles' first padding selection (``routing_rows``).

Each call takes one row (B=1) or none: an empty chunk runs a two-token probe forward with zero weight (the
reference's too), so every rank enters the same FSDP and vision collectives. Only the predicting positions of
sampled tokens reach the LM head (``logits_to_keep``). With the shared tiled policy projection set
(``policy_projection_backend`` ``tiled`` or ``fused``, ``docs/howto/tiled-policy-projection.md``) policy and reference
score through it; otherwise a ``SelectedTokenLogprobPolicy`` owns tiled projection and backward
recomputation and returns only FP32 [K] likelihoods at T (``model/tiled_projection.py``); other policies return the
kept logits, whose fp32 log-softmax at T is formed one chunk of positions at a time and recomputed in backward
(``algorithm/primitives/selected_logprobs.py``). Every way a segment with tens of thousands of sampled tokens never
holds fp32 [K,V] logits or log-probabilities whole, and all feed the same token losses and whole-row normalization;
a projection tile is never a training sample.

Under context parallelism (a ``ContextParallelRowPolicy``) the cp ranks of a group hold the same row,
each forwards its slice, and the policy and the reference return the whole row's kept log-probabilities on every rank
of the group. Every rank of the group therefore computes the same row loss, and the gradient of each kept position
returns only to the rank that owns it, so the group applies the row's gradient once; each rank counts ``1 / cp`` of
the row's mass and token and row counts.
"""

from __future__ import annotations

from typing import Any

import torch

from cosmos_framework.posttrain.algorithm.grpo import FrozenReference
from cosmos_framework.posttrain.algorithm.primitives.objective import (
    OBJECTIVE_WEIGHT_SUM,
    MetricAdapter,
    Objective,
    Reduction,
    normalization_scale,
)
from cosmos_framework.posttrain.algorithm.primitives.policy_forward import (
    forward_policy,
    prepare_policy_capability,
    project_policy,
    row_projection_request,
    tiled_policy_vocab_size,
)
from cosmos_framework.posttrain.algorithm.primitives.policy_gradient import clipped_policy_gradient_loss
from cosmos_framework.posttrain.algorithm.primitives.reference_window import ReferenceLogprobWindow
from cosmos_framework.posttrain.algorithm.primitives.selected_logprobs import target_logprobs
from cosmos_framework.posttrain.config.rl import TRAJECTORY_SELECTIONS
from cosmos_framework.posttrain.data.packer.agent_episode import (
    EPISODE_TRAINED_TOKENS,
    PROMPT_TRAINED_TOKENS,
    UPDATE_ROW_WEIGHT,
    load_segment,
)
from cosmos_framework.posttrain.data.packer.forward_routing import routing_rows
from cosmos_framework.posttrain.model.context_parallel import context_parallel_group
from cosmos_framework.posttrain.model.protocol import ContextParallelRowPolicy, SelectedTokenLogprobPolicy
from cosmos_framework.posttrain.roles.rollout.serving.sampling import TRAINING_LOGPROBS_MODE, VLLM_MIN_TEMPERATURE
from cosmos_framework.posttrain.schema.routing import FORWARD_REPLAY_BATCH_KEY
from cosmos_framework.posttrain.schema.trajectory import Trajectory
from cosmos_framework.posttrain.utils.dist import rank_mean_count, run_rank_converged

PROMPT_MEAN_TOKEN_MEAN = "prompt-mean-token-mean"
SEQ_MEAN_TOKEN_MEAN = "seq-mean-token-mean"
AGENT_LOSS_TYPES = (PROMPT_MEAN_TOKEN_MEAN, SEQ_MEAN_TOKEN_MEAN)

_METRIC_NAMES = {
    "agent_loss": "loss",
    "agent_tokens": "trained_tokens",
    "agent_segments": "segments",
    "agent_clip_frac": "clip_frac",
    "agent_ratio_absdev": "ratio_absdev",
    "agent_train_rollout_logprob_abs_diff": "train_rollout_logprob_abs_diff",
    OBJECTIVE_WEIGHT_SUM: "weight_sum",
}
_TOKEN_WEIGHTED = ("agent_clip_frac", "agent_ratio_absdev")


def _metric_adapter(reference: bool) -> MetricAdapter:
    """The public ``train/*`` names; the KL statistics exist only with a reference."""
    names = dict(_METRIC_NAMES)
    weighted_by = {"agent_loss": OBJECTIVE_WEIGHT_SUM, **dict.fromkeys(_TOKEN_WEIGHTED, "agent_tokens")}
    # miles' train/train_rollout_logprob_abs_diff: each row's token mean, averaged over the trained rows R.
    weighted_by["agent_train_rollout_logprob_abs_diff"] = "agent_segments"
    if reference:
        names.update(agent_kl_mean="kl_mean", agent_kl_max="kl_max")
        weighted_by["agent_kl_mean"] = "agent_tokens"
    return MetricAdapter(
        internal_prefix="agent_",
        names=names,
        phases=frozenset({"train"}),
        weighted_by=weighted_by,
        max_reduced=frozenset({"agent_kl_max"}) if reference else frozenset(),
    )


def _row_inputs(trajectories: list[Trajectory], routing: bool, loss_type: str) -> dict[str, Any] | None:
    """The one row's model inputs, behavior logprobs, divisor and mass (and recorded routing under routing replay);
    None for a probe chunk."""
    if len(trajectories) > 1:
        raise ValueError(f"agent segment replay takes one row per micro-batch, got {len(trajectories)}")
    if not trajectories:
        return None
    (transition,) = trajectories[0].transitions
    if transition.recorded is None:
        raise ValueError(f"row {trajectories[0].id}: missing recorded segment")
    sequence = load_segment(transition.recorded, routing=routing)
    count = int(sequence.loss_mask.sum())
    if loss_type == PROMPT_MEAN_TOKEN_MEAN:
        prompt_tokens = transition.algo_extra.get(PROMPT_TRAINED_TOKENS)
        if type(prompt_tokens) is not int or prompt_tokens < count:
            raise ValueError(f"row {trajectories[0].id}: M_p {prompt_tokens!r} is below its own trained tokens")
        divisor, weight = prompt_tokens, count / prompt_tokens
    else:
        weight = transition.algo_extra.get(UPDATE_ROW_WEIGHT)
        if type(weight) is not float or not weight > 0.0:
            raise ValueError(f"row {trajectories[0].id}: needs its update's row weight, got {weight!r}")
        episode_tokens = transition.algo_extra.get(EPISODE_TRAINED_TOKENS)
        if type(episode_tokens) is not int or episode_tokens < count:
            raise ValueError(f"row {trajectories[0].id}: M_e {episode_tokens!r} is below its own trained tokens")
        divisor = episode_tokens
    if not isinstance(transition.advantage, float):
        raise ValueError(f"row {trajectories[0].id}: needs a scalar episode advantage, got {transition.advantage!r}")
    # Position p predicts token p+1, so the sampled token at i is scored at i-1 (loss_mask[0] is 0).
    positions = sequence.loss_mask[1:].nonzero().squeeze(-1)  # [N]
    return {
        "input_ids": sequence.token_ids[None],  # [1,L]
        "positions": positions,
        "targets": sequence.token_ids[positions + 1],  # [N]
        "behavior": sequence.logprobs,  # [N]
        "media": sequence.media,
        "routing": sequence.routing,  # [L-1,layers,top_k] | None
        "advantage": transition.advantage,
        "divisor": divisor,
        "weight": weight,
    }


def _forward_inputs(row: dict[str, Any] | None, device: torch.device) -> tuple[dict[str, Any], torch.Tensor]:
    if row is None:
        input_ids = torch.zeros((1, 2), dtype=torch.long)  # [1,2]
        batch = {"input_ids": input_ids, "logits_to_keep": torch.zeros(1, dtype=torch.long)}
    else:
        input_ids = row["input_ids"]
        batch = {"input_ids": input_ids, "logits_to_keep": row["positions"], **row["media"]}
    batch["attention_mask"] = torch.ones_like(input_ids)  # [1,L]
    # A probe scores one placeholder target at its one kept position.
    targets = torch.zeros(1, dtype=torch.long) if row is None else row["targets"]  # [N]
    return batch, targets.to(device)


def _kept_logprobs(
    model: Any, batch: dict[str, Any], targets: torch.Tensor, temperature: float, label: str, *, probe: bool
) -> torch.Tensor:  # targets [K] -> [K]
    """One full-context forward of ``model`` through the policy seam, preflight converged across ranks; the targets'
    log-probabilities at ``temperature``. The shared tiled policy projection scores them when its backend is set
    (``tiled`` or ``fused``); otherwise the selected-token capability when the policy has one, else kept logits.
    A probe asks the projection for no position."""
    projected = tiled_policy_vocab_size(model) is not None
    selected = not projected and isinstance(model, SelectedTokenLogprobPolicy)

    def prepare() -> dict[str, Any]:
        ready = prepare_policy_capability(model, dict(batch))
        if selected:
            model.validate_token_logprobs(ready, targets[None])
        return ready

    prepared = run_rank_converged(prepare, f"agent segment {label} forward preflight")
    if projected:
        positions = batch["logits_to_keep"].to(targets.device)  # [K]
        if probe:
            positions = targets = targets[:0]
        (scores,) = project_policy(model, prepared, row_projection_request(positions, targets, temperature=temperature))
        return scores.selected[:, 0]
    if selected:
        return model.forward_token_logprobs(prepared, targets[None], temperature)[0]
    output = forward_policy(model, getattr(model, "net", model), prepared)
    logits = output if isinstance(output, torch.Tensor) else output.logits  # [1,K,V]
    if tuple(logits.shape[:2]) != (1, targets.numel()):
        raise RuntimeError(f"the policy returned logits {tuple(logits.shape)} for {targets.numel()} kept positions")
    return target_logprobs(logits[0], targets, temperature)


def _context_parallel_size(model: Any) -> int:
    """The policy's context-parallel degree; a policy bound to a CP group must score whole rows on every rank of it."""
    if isinstance(model, ContextParallelRowPolicy):
        return model.context_parallel_size()
    if context_parallel_group(model) is not None:
        raise NotImplementedError(
            f"{type(model).__name__} is bound to a context-parallel group but does not score agent rows across it "
            "(ContextParallelRowPolicy)"
        )
    return 1


def make_recorded_objective(algo_cfg: Any, *, precompute_reference: bool = False) -> Objective:
    """Build the agent replay objective from the GRPO config (module docstring).

    ``kl_beta > 0`` gives the objective an unattached ``reference_scorer``; ``build_trainer`` attaches the frozen
    twin it builds, and a call before that refuses. With ``precompute_reference`` the agent driver
    scores the entire window first; training must then consume those exact scores, never rescore.
    """
    loss_type = str(getattr(algo_cfg, "loss_type", ""))
    if loss_type not in AGENT_LOSS_TYPES:
        raise ValueError(f"agent segment replay reduces one of {AGENT_LOSS_TYPES}, got loss_type={loss_type!r}")
    selection = str(getattr(algo_cfg, "trajectory_selection", "all"))
    if selection not in TRAJECTORY_SELECTIONS:
        raise ValueError(f"trajectory_selection must be one of {TRAJECTORY_SELECTIONS}, got {selection!r}")
    temperature = float(algo_cfg.temperature)
    if not VLLM_MIN_TEMPERATURE <= temperature < float("inf"):
        raise ValueError(
            f"agent segment replay trains at a sampling temperature >= {VLLM_MIN_TEMPERATURE}, got {temperature}"
        )
    rollout_old = bool(algo_cfg.use_rollout_logprobs_for_loss)
    level = str(getattr(algo_cfg, "importance_sampling_level", "token"))
    eps_low, eps_high = float(algo_cfg.epsilon_low), float(algo_cfg.epsilon_high)
    lower_bound_ratio = float(algo_cfg.lower_bound_ratio)
    kl_beta = float(getattr(algo_cfg, "kl_beta", 0.0))
    kl_coeff_clamp = getattr(algo_cfg, "kl_coeff_clamp", None)
    kl_value_clamp = getattr(algo_cfg, "kl_value_clamp", None)
    kl_estimator = str(getattr(algo_cfg, "kl_estimator", "k3"))
    reference = FrozenReference() if kl_beta > 0.0 else None
    # Routing replay: each row's forward is pinned to the experts the engine routed (`ForwardReplayPolicy`).
    routing = str(getattr(algo_cfg, "routing_replay", "off")) == "rollout"

    def score_reference(trajectories: list[Trajectory]) -> torch.Tensor:
        def prepare() -> tuple[Any, dict[str, Any], torch.Tensor, bool]:
            if reference is None or not reference.attached:
                raise RuntimeError("no frozen reference is attached to the agent objective")
            # Only the policy needs recorded routes. Both passes use the same pinned segment and loss mask.
            row = _row_inputs(trajectories, False, loss_type)
            batch, targets = _forward_inputs(row, next(reference.net.parameters()).device)
            return reference.model, batch, targets, row is None

        model, batch, targets, probe = run_rank_converged(prepare, "agent reference segment materialization")
        return _kept_logprobs(model, batch, targets, temperature, "reference", probe=probe)  # [N]

    window = ReferenceLogprobWindow(score_reference) if precompute_reference and reference is not None else None

    def objective(model: Any, trajectories: list[Trajectory]) -> tuple[torch.Tensor, dict]:
        net = getattr(model, "net", model)
        device = next(net.parameters()).device
        share = 1.0 / _context_parallel_size(model)  # of the row's mass and counts, per rank of its CP group

        def prepare() -> tuple[dict[str, Any] | None, dict[str, Any], torch.Tensor, torch.Tensor | None]:
            if reference is not None and not reference.attached:
                raise RuntimeError("rl.kl_beta > 0 but no frozen reference is attached to the agent objective")
            row = _row_inputs(trajectories, routing, loss_type)
            batch, targets = _forward_inputs(row, device)
            return row, batch, targets, window.take(trajectories) if window is not None else None

        row, batch, targets, reference_logprobs = run_rank_converged(prepare, "agent segment materialization")
        if reference is not None and window is None:
            # First, so its projection temporaries are gone before the policy's forward; probes run it too.
            with torch.no_grad():
                reference_logprobs = _kept_logprobs(
                    reference.model, batch, targets, temperature, "reference", probe=row is None
                )  # [N]
        if row is not None and row["routing"] is not None:
            # Every recorded position [0, L-1) replays (miles' R3); the last one takes miles' padding selection. The
            # loss still reads only the sampled tokens' positions (``logits_to_keep``).
            batch[FORWARD_REPLAY_BATCH_KEY] = routing_rows(row["routing"], batch["input_ids"].shape[1])[
                None
            ]  # [1,L,layers,K]
        current = _kept_logprobs(model, batch, targets, temperature, "policy", probe=row is None)  # [N]
        if row is None:
            denom = rank_mean_count(0, device)
            metrics = dict.fromkeys(_METRIC_NAMES, 0.0)
            metrics.update(agent_tokens=0, agent_segments=0)
            if reference is not None:
                metrics.update(agent_kl_mean=0.0, agent_kl_max=0.0)
            metrics[OBJECTIVE_WEIGHT_SUM] = denom
            return current.sum() * 0.0, metrics
        count = int(row["positions"].numel())
        if current.shape != (count,):
            raise RuntimeError(f"the policy returned log-probabilities {tuple(current.shape)} for {count} positions")
        recorded = row["behavior"].to(device)  # [N]
        behavior = recorded if rollout_old else current.detach()  # [N]
        advantage = torch.full_like(current, row["advantage"])  # [N]
        stats: dict = {}
        per_token = clipped_policy_gradient_loss(
            current,
            behavior,
            advantage,
            eps_low,
            eps_high,
            reference=reference_logprobs,
            kl_beta=kl_beta,
            lower_bound_ratio=lower_bound_ratio if lower_bound_ratio > 0 else None,
            stats=stats,
            importance_sampling_level=level,
            token_counts=torch.tensor([count], device=device) if level == "sequence" else None,
            kl_coeff_clamp=kl_coeff_clamp,
            kl_value_clamp=kl_value_clamp,
            kl_estimator=kl_estimator,
        )  # [N]
        numerator = per_token.sum() / row["divisor"]  # []
        denom = rank_mean_count(row["weight"] * share, device)
        loss = numerator * normalization_scale(denom)  # []
        # miles' |train - rollout| per sampled token: nan and ±inf count as 0 but stay in the row's token count.
        abs_diff = torch.nan_to_num(
            (current.detach().float() - recorded.float()).abs(), nan=0.0, posinf=0.0, neginf=0.0
        )
        metrics = {
            # Each rank of a CP group backpropagates the row's loss scaled by cp (its mass is 1/cp) through its own
            # positions only; the group reports the row's loss once.
            "agent_loss": float(loss.detach()) * share,
            "agent_tokens": count * share,
            "agent_segments": share,
            "agent_clip_frac": stats["clip_count"] / count,
            "agent_ratio_absdev": stats["ratio_absdev_sum"] / count,
            "agent_train_rollout_logprob_abs_diff": float(abs_diff.sum()) / count,
            OBJECTIVE_WEIGHT_SUM: denom,
        }
        if reference is not None:
            metrics.update(agent_kl_mean=stats["kl_sum"] / count, agent_kl_max=stats["kl_max"])
        return loss, metrics

    # Root-chain selection and the temperature and logprob semantics the rows are scored under change the objective
    # even without any option below. Always record the current contract; control.continuation handles the one-way
    # upgrade of the saved action tag. Other settings that change rows or loss join the identity only when they
    # differ from the first agent objective, keeping earlier checkpoints resumable.
    identity: dict[str, Any] = {
        "agent_actions": "root_chain_v2",
        "temperature": temperature,
        "logprobs_mode": TRAINING_LOGPROBS_MODE,
    }
    if bool(getattr(algo_cfg, "mask_truncated_completions", False)):
        identity["left_out_episodes"] = "cut_without_positive_reward"
    if loss_type != PROMPT_MEAN_TOKEN_MEAN:
        identity["loss_type"] = loss_type
    if level != "token":
        identity["importance_sampling_level"] = level
    if not rollout_old:
        identity["pi_old"] = "current_forward"
    if reference is not None:
        identity["kl"] = {
            "beta": kl_beta,
            "coeff_clamp": kl_coeff_clamp,
            "value_clamp": kl_value_clamp,
            "reference_routing": "natural",
        }
        if kl_estimator != "k3":
            identity["kl"]["estimator"] = kl_estimator
    if selection != "all":
        identity["trajectory_selection"] = selection
    if trajectory_filter := sorted(getattr(algo_cfg, "trajectory_filter", None) or ()):
        identity["trajectory_filter"] = trajectory_filter
    if getattr(algo_cfg, "score_timeouts", False):
        identity["score_timeouts"] = True
    if (policy := getattr(algo_cfg, "agent_timeout_policy", None)) is not None:
        identity["agent_timeout_policy"] = policy
    if correction := int(getattr(algo_cfg, "advantage_std_correction", 0)):
        identity["advantage_std_correction"] = correction
    return Objective(
        objective,
        reduction=Reduction.TOKEN_SUM,
        metric_adapter=_metric_adapter(reference is not None),
        identity=identity,
        reference_scorer=reference,
        reference_window=window,
    )

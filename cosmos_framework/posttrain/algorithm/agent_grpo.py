# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Clipped GRPO over replayed multi-turn agent segments.

One optimizer window holds the rows of P prompts' complete episode groups. With m the loss mask of the tokens the
policy sampled and ℓ the token-level loss (the episode's advantage in the clipped surrogate, plus ``kl_beta`` times
the k3 penalty against a frozen reference when there is one), ``rl.loss_type`` picks the reduction:

* ``token-mean``: L = Σ m ℓ / Σ m over the entire optimizer window. Each row contributes its unscaled
  token loss sum and a mass equal to its trained-token count.
* ``prompt-mean-token-mean``: L = (1/P) Σ_p Σ_{k,s,t} m_pkst ℓ_pkst / M_p, M_p = Σ_{k,s,t} m_pkst, so every prompt
  weighs the same however its episodes segment. A row contributes the numerator Σ_t m ℓ / M_p and the mass
  n_valid / M_p; the masses of a window sum to P.
* ``seq-mean-token-mean`` (verl's ``agg_loss`` under ``rl.trajectory_selection="longest"``, and multi-segment episodes
  under ``"all"``): L = (1/B) Σ_e (1/M_e) Σ_{s,t} m_est ℓ_est over the update's E kept episodes, B = P x G episodes
  (filtered episodes without a row included) and M_e the episode's trained tokens across its segments. A row of n_r
  tokens contributes the numerator Σ_t m ℓ / M_e and the mass ``(n_r / M_e) * (B / E)`` (``B / R`` when one row per
  episode); the masses sum to B.
* ``seq-mean-token-sum-fixed``: keep the same mass B but divide each token sum by the run's fixed
  ``max_tokens`` instead of M_e. This removes the inverse episode length factor from the policy and KL
  gradients. A longer episode contributes more terms, even when spread over multiple segments.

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

Each call takes a single segment or a pack of independent text or image segments. Packing shifts predictor indices
but keeps the segment boundaries for GSPO, reduction and metrics. An empty chunk runs a two-token probe
forward with zero weight (the reference's too), so every rank enters the same FSDP and vision collectives.
Only the predicting positions of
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

import os
from dataclasses import dataclass
from pathlib import Path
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
from cosmos_framework.posttrain.algorithm.primitives.policy_gradient import (
    FIXED_RESPONSE_POLICY_GRADIENT_LOSS_TYPE,
    behavior_weight,
    clipped_policy_gradient_loss,
)
from cosmos_framework.posttrain.algorithm.primitives.recorded_prefetch import PackKey, PrefetchWindow, Prepared
from cosmos_framework.posttrain.algorithm.primitives.reference_window import ReferenceLogprobWindow
from cosmos_framework.posttrain.algorithm.primitives.selected_logprobs import target_logprobs
from cosmos_framework.posttrain.config.rl import (
    TRAJECTORY_SELECTIONS,
    BehaviorCorrectionConfig,
    validate_agent_grpo_surrogate,
)
from cosmos_framework.posttrain.data.packer.agent_episode import (
    EPISODE_TRAINED_TOKENS,
    PROMPT_TRAINED_TOKENS,
    UPDATE_ROW_WEIGHT,
    RecordedTokenSequence,
    load_segment,
)
from cosmos_framework.posttrain.data.packer.forward_routing import routing_rows
from cosmos_framework.posttrain.data.packer.recorded import pack_recorded_batch
from cosmos_framework.posttrain.integrations.framework_trainer import performance
from cosmos_framework.posttrain.model.context_parallel import context_parallel_group
from cosmos_framework.posttrain.model.protocol import ContextParallelRowPolicy, SelectedTokenLogprobPolicy
from cosmos_framework.posttrain.roles.rollout.serving.sampling import TRAINING_LOGPROBS_MODE, VLLM_MIN_TEMPERATURE
from cosmos_framework.posttrain.schema.routing import FORWARD_REPLAY_BATCH_KEY
from cosmos_framework.posttrain.schema.trajectory import Trajectory
from cosmos_framework.posttrain.utils.dist import rank_mean_count, run_rank_converged

TOKEN_MEAN = "token-mean"
PROMPT_MEAN_TOKEN_MEAN = "prompt-mean-token-mean"
SEQ_MEAN_TOKEN_MEAN = "seq-mean-token-mean"
AGENT_LOSS_TYPES = (TOKEN_MEAN, PROMPT_MEAN_TOKEN_MEAN, SEQ_MEAN_TOKEN_MEAN, FIXED_RESPONSE_POLICY_GRADIENT_LOSS_TYPE)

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
# Present only with ``rl.behavior_correction``: token means of the weight and of the tokens it truncated (tis) or
# masked (mis), and the largest weight. |log(pi_old / mu)| is ``train_rollout_logprob_abs_diff``.
_BEHAVIOR_METRIC_NAMES = {
    "agent_behavior_weight_mean": "behavior_weight_mean",
    "agent_behavior_weight_max": "behavior_weight_max",
    "agent_behavior_truncated_frac": "behavior_truncated_frac",
    "agent_behavior_masked_frac": "behavior_masked_frac",
}


def _metric_adapter(reference: bool, behavior_metrics: bool = False) -> MetricAdapter:
    """The public ``train/*`` names; the KL statistics exist only with a reference, the weight's with
    ``rl.behavior_correction``."""
    names = dict(_METRIC_NAMES)
    weighted_by = {"agent_loss": OBJECTIVE_WEIGHT_SUM, **dict.fromkeys(_TOKEN_WEIGHTED, "agent_tokens")}
    # miles' train/train_rollout_logprob_abs_diff: each row's token mean, averaged over the trained rows R.
    weighted_by["agent_train_rollout_logprob_abs_diff"] = "agent_segments"
    max_reduced: set[str] = set()
    if reference:
        names.update(agent_kl_mean="kl_mean", agent_kl_max="kl_max")
        weighted_by["agent_kl_mean"] = "agent_tokens"
        max_reduced.add("agent_kl_max")
    if behavior_metrics:
        names.update(_BEHAVIOR_METRIC_NAMES)
        weighted_by.update(dict.fromkeys(set(_BEHAVIOR_METRIC_NAMES) - {"agent_behavior_weight_max"}, "agent_tokens"))
        max_reduced.add("agent_behavior_weight_max")
    return MetricAdapter(
        internal_prefix="agent_",
        names=names,
        phases=frozenset({"train"}),
        weighted_by=weighted_by,
        max_reduced=frozenset(max_reduced),
    )


@dataclass(frozen=True)
class _Row:
    """One logical segment's supervision, in the order of its kept predictors."""

    behavior: torch.Tensor  # [N]
    advantage: float
    divisor: int
    weight: float

    @property
    def count(self) -> int:
        return self.behavior.numel()


def _row_terms(trajectory: Trajectory, behavior: torch.Tensor, loss_type: str, fixed_divisor: int | None) -> _Row:
    (transition,) = trajectory.transitions
    count = behavior.numel()
    if loss_type == TOKEN_MEAN:
        divisor, weight = 1, float(count)
    elif loss_type == PROMPT_MEAN_TOKEN_MEAN:
        prompt_tokens = transition.algo_extra.get(PROMPT_TRAINED_TOKENS)
        if type(prompt_tokens) is not int or prompt_tokens < count:
            raise ValueError(f"row {trajectory.id}: M_p {prompt_tokens!r} is below its own trained tokens")
        divisor, weight = prompt_tokens, count / prompt_tokens
    else:
        weight = transition.algo_extra.get(UPDATE_ROW_WEIGHT)
        if type(weight) is not float or not weight > 0.0:
            raise ValueError(f"row {trajectory.id}: needs its update's row weight, got {weight!r}")
        episode_tokens = transition.algo_extra.get(EPISODE_TRAINED_TOKENS)
        if type(episode_tokens) is not int or episode_tokens < count:
            raise ValueError(f"row {trajectory.id}: M_e {episode_tokens!r} is below its own trained tokens")
        divisor = episode_tokens if fixed_divisor is None else fixed_divisor
    if not isinstance(transition.advantage, float):
        raise ValueError(f"row {trajectory.id}: needs a scalar episode advantage, got {transition.advantage!r}")
    return _Row(behavior, transition.advantage, divisor, weight)


def _replay_routing(sequences: list[RecordedTokenSequence]) -> torch.Tensor:
    """Pin all [0,L-1) positions per document (including context), padding its last position independently."""
    parts: list[torch.Tensor] = []
    for sequence in sequences:
        routes = sequence.routing  # [L-1,layers,top_k]
        if routes is None or routes.shape[0] != sequence.token_ids.numel() - 1:
            raise ValueError("each recorded segment must route every position except its last")
        if len(sequences) == 1:
            return routing_rows(routes, sequence.token_ids.numel())[None]  # [1,T,layers,top_k]
        if parts and (routes.shape[1:] != parts[0].shape[1:] or routes.dtype != parts[0].dtype):
            raise ValueError("routing shape and dtype must agree across a pack")
        # Append only a single filler row per segment. Materializing the full padded routes before
        # concatenation would duplicate up to a whole pack of [T,layers,top_k] on each CP peer.
        parts.extend((routes, routing_rows(routes[:0], 1)))
    return torch.cat(parts, dim=0)[None]  # [1,T,layers,top_k]


def _materialize_pack(key: PackKey, *, routing: bool, budget: int) -> Prepared:
    """Validate and assemble recorded CPU tensors. The policy supplies live row annotations later."""
    if not key:
        # A probe scores one placeholder target at its one kept position.
        input_ids = torch.zeros((1, 2), dtype=torch.long)  # [1,2]
        batch: dict[str, Any] = {
            "input_ids": input_ids,
            "logits_to_keep": torch.zeros(1, dtype=torch.long),
            "attention_mask": torch.ones_like(input_ids),
        }
        return [], batch, torch.zeros(1, dtype=torch.long)
    if len(key) > 1 and not budget:
        raise ValueError(f"agent segment replay takes one row per micro-batch, got {len(key)}")
    sequences: list[RecordedTokenSequence] = []
    positions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for row_id, recording in key:
        with performance.phase("data_read"):
            sequence = load_segment(recording, routing=routing)
        # Position p predicts token p+1, so the sampled token at i is scored at i-1 (loss_mask[0] is 0).
        keep = sequence.loss_mask[1:].nonzero().squeeze(-1)  # [N]
        if not keep.numel() or keep.numel() != sequence.logprobs.numel():
            raise ValueError(f"row {row_id}: sampled tokens and kept predictors disagree")
        sequences.append(sequence)
        positions.append(keep)
        targets.append(sequence.token_ids[keep + 1])  # [N]
    if budget:
        if len(key) > 1 and sum(seq.token_ids.numel() for seq in sequences) > budget:
            raise ValueError("recorded pack exceeds train_token_budget")
        with performance.phase("packing"):
            batch = pack_recorded_batch(
                [seq.token_ids[None] for seq in sequences],
                positions,
                # Keep text-only packs unchanged. Mixed packs need a slot for every document.
                media=[seq.media for seq in sequences] if any(seq.media for seq in sequences) else None,
            )
    else:
        (single,) = sequences
        input_ids = single.token_ids[None]  # [1,L]
        batch = {"input_ids": input_ids, "logits_to_keep": positions[0], **single.media}
        batch["attention_mask"] = torch.ones_like(input_ids)  # [1,L]
    if routing:
        with performance.phase("r3_pack"):
            batch[FORWARD_REPLAY_BATCH_KEY] = _replay_routing(sequences)
    supports = [seq.sampling_support_ids for seq in sequences if seq.sampling_support_ids is not None]
    if supports:
        if len(supports) != len(sequences):
            raise ValueError("cannot mix full-vocabulary and sampling-support records")
        width = max(s.shape[1] for s in supports)
        batch["sampling_support_ids"] = torch.cat(
            [torch.nn.functional.pad(s, (0, width - s.shape[1]), value=-1) for s in supports]
        )
    # Only keep the joined routing tensor. Release each individual sequence's large routing array.
    return [seq.logprobs for seq in sequences], batch, targets[0] if len(key) == 1 else torch.cat(targets)


def _forward_inputs(
    trajectories: list[Trajectory],
    device: torch.device,
    *,
    loss_type: str,
    fixed_divisor: int | None,
    routing: bool,
    budget: int,
    prepared: Prepared | None = None,
) -> tuple[list[_Row], dict[str, Any], torch.Tensor]:
    if prepared is None:
        records = []
        for trajectory in trajectories:
            (transition,) = trajectory.transitions
            if transition.recorded is None:
                raise ValueError(f"row {trajectory.id}: missing recorded segment")
            records.append((trajectory.id, transition.recorded))
        prepared = _materialize_pack(tuple(records), routing=routing, budget=budget)
    behavior, batch, targets = prepared
    rows = [
        _row_terms(row, scores, loss_type, fixed_divisor) for row, scores in zip(trajectories, behavior, strict=True)
    ]
    return rows, batch, targets.to(device)  # [sum N]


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


@torch.no_grad()
def _write_diagnostics(
    directory: str,
    model: Any,
    trajectories: list[Trajectory],
    rows: list[_Row],
    current: torch.Tensor,
    recorded: torch.Tensor,
    reference: torch.Tensor,
    value_clamp: float | None,
    beta: float,
    weight: torch.Tensor | None,
) -> None:  # current/recorded/reference/weight: [N]
    """Write detached diagnostics once per CP group. Keep raw non-finites visible to the audit.

    ``weight`` is each token's ``behavior_weight`` (TIS / MIS) multiplying its policy-gradient term; None without a
    behavior correction, saved as ones.
    """
    from tempfile import NamedTemporaryFile

    import numpy as np
    import torch.distributed as dist

    from cosmos_framework.posttrain.algorithm.primitives.policy_gradient import sampled_k3_penalty

    group = context_parallel_group(model)
    if group is not None and dist.get_rank(group) != 0:
        return
    # R3 scores are gathered before the objective, so each CP rank has the same ordered tokens.
    gap = (current.float() - recorded.float()).abs()
    kl = sampled_k3_penalty(reference, current)
    recordings = [t.transitions[0].recorded for t in trajectories]
    if any(recording is None for recording in recordings):
        raise ValueError("Agent diagnostics require a recording for every row")
    path = Path(directory)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Use generated names rather than trajectory IDs as paths, including on retries.
    with NamedTemporaryFile(dir=path, suffix=".partial", delete=False) as stream:
        np.savez(
            stream,
            row_ids=[t.id for t in trajectories],
            session_ids=[recording.session_id for recording in recordings if recording is not None],
            segment_ids=[recording.segment_id for recording in recordings if recording is not None],
            counts=[r.count for r in rows],
            divisors=[r.divisor for r in rows],
            weights=[r.weight for r in rows],
            advantages=[r.advantage for r in rows],
            gap=gap.cpu().numpy(),
            current_logprobs=current.float().cpu().numpy(),
            recorded_logprobs=recorded.float().cpu().numpy(),
            reference_logprobs=reference.float().cpu().numpy(),
            deterministic_flex_backward=bool(getattr(model, "deterministic_attention_backward", False)),
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            kl=kl.float().cpu().numpy(),
            behavior_weight=(torch.ones_like(gap) if weight is None else weight.float()).cpu().numpy(),
            nonfinite=int((~(current.isfinite() & recorded.isfinite() & reference.isfinite())).sum()),
            clamp=value_clamp if value_clamp is not None else np.inf,
            beta=beta,
        )
    Path(stream.name).replace(Path(stream.name).with_suffix(".npz"))


def make_recorded_objective(
    algo_cfg: Any,
    *,
    max_tokens: int | None = None,
    precompute_reference: bool = False,
    sampling_support_replay: bool = False,
) -> Objective:
    """Build the agent replay objective from the GRPO config (module docstring).

    ``kl_beta > 0`` gives the objective an unattached ``reference_scorer``; ``build_trainer`` attaches the frozen
    twin it builds, and a call before that refuses. With ``precompute_reference`` the agent driver
    scores the entire window first; training must then consume those exact scores, never rescore.
    """
    loss_type = str(getattr(algo_cfg, "loss_type", ""))
    if loss_type not in AGENT_LOSS_TYPES:
        raise ValueError(f"agent segment replay reduces one of {AGENT_LOSS_TYPES}, got loss_type={loss_type!r}")
    fixed_divisor = None
    if loss_type == FIXED_RESPONSE_POLICY_GRADIENT_LOSS_TYPE:
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError(f"{loss_type} requires a positive integer agent max_tokens, got {max_tokens!r}")
        fixed_divisor = max_tokens
    selection = str(getattr(algo_cfg, "trajectory_selection", "all"))
    if selection not in TRAJECTORY_SELECTIONS:
        raise ValueError(f"trajectory_selection must be one of {TRAJECTORY_SELECTIONS}, got {selection!r}")
    temperature = float(algo_cfg.temperature)
    if not VLLM_MIN_TEMPERATURE <= temperature < float("inf"):
        raise ValueError(
            f"agent segment replay trains at a sampling temperature >= {VLLM_MIN_TEMPERATURE}, got {temperature}"
        )
    surrogate = validate_agent_grpo_surrogate(algo_cfg)
    rollout_old = bool(algo_cfg.use_rollout_logprobs_for_loss)
    # Decoupled PPO (miles --use-tis): the clip stays against pi_old, a bounded pi_old / mu weights each token.
    behavior_cfg = getattr(algo_cfg, "behavior_correction", None) or BehaviorCorrectionConfig()
    behavior_correction = str(behavior_cfg.mode)
    tis_clip, mis_low, mis_high = (
        float(behavior_cfg.tis_clip),
        float(behavior_cfg.mis_low),
        float(behavior_cfg.mis_high),
    )
    if behavior_correction != "none" and rollout_old:
        raise ValueError(
            "rl.behavior_correction weights pi_old / mu; with rl.use_rollout_logprobs_for_loss the clip already "
            "anchors on mu. Choose one"
        )
    level = str(getattr(algo_cfg, "importance_sampling_level", "token"))
    eps_low, eps_high = float(algo_cfg.epsilon_low), float(algo_cfg.epsilon_high)
    lower_bound_ratio = float(algo_cfg.lower_bound_ratio)
    kl_beta = float(getattr(algo_cfg, "kl_beta", 0.0))
    kl_coeff_clamp = getattr(algo_cfg, "kl_coeff_clamp", None)
    kl_value_clamp = getattr(algo_cfg, "kl_value_clamp", None)
    kl_estimator = str(getattr(algo_cfg, "kl_estimator", "k3"))
    if sampling_support_replay and (kl_beta != 0.0 or level != "sequence" or precompute_reference):
        raise ValueError("sampling support replay requires recorded GSPO without reference KL")
    reference = FrozenReference() if kl_beta > 0.0 else None
    diagnostics = os.environ.get("POSTTRAIN_AGENT_DIAGNOSTICS")
    if diagnostics and (kl_estimator != "k3" or reference is None or rollout_old):
        raise ValueError("Agent diagnostics require k3 with a reference and a detached current policy")
    # Routing replay: each row's forward is pinned to the experts the engine routed (`ForwardReplayPolicy`).
    routing = str(getattr(algo_cfg, "routing_replay", "off")) == "rollout"

    budget = 0
    if getattr(algo_cfg, "sequence_packing", False):
        budget = getattr(algo_cfg, "train_token_budget", None)
        if getattr(algo_cfg, "train_order", None) != "token_pack" or type(budget) is not int or budget < 1:
            raise ValueError("agent packing requires train_order='token_pack' and a positive train_token_budget")

    def score_reference(trajectories: list[Trajectory]) -> torch.Tensor:
        def prepare() -> tuple[Any, dict[str, Any], torch.Tensor, bool]:
            if reference is None or not reference.attached:
                raise RuntimeError("no frozen reference is attached to the agent objective")
            # Only the policy needs recorded routes. Both passes use the same pinned segment and loss mask.
            rows, batch, targets = _forward_inputs(
                trajectories,
                next(reference.net.parameters()).device,
                loss_type=loss_type,
                fixed_divisor=fixed_divisor,
                routing=False,
                budget=budget,
            )
            return reference.model, batch, targets, not rows

        model, batch, targets, probe = run_rank_converged(prepare, "agent reference segment materialization")
        with performance.phase("reference_forward"):
            return _kept_logprobs(model, batch, targets, temperature, "reference", probe=probe)  # [N]

    window: ReferenceLogprobWindow | None
    if getattr(algo_cfg, "recorded_policy_prefetch", False):
        if not precompute_reference or reference is None or not budget:
            raise ValueError("recorded_policy_prefetch requires staged KL scoring and packed agent rows")
        window = PrefetchWindow(
            score_reference,
            lambda key: _materialize_pack(key, routing=routing, budget=budget),
            parallel_first_routes=routing and getattr(algo_cfg, "parallel_first_routes", False),
        )
    else:
        window = ReferenceLogprobWindow(score_reference) if precompute_reference and reference is not None else None

    def objective(model: Any, trajectories: list[Trajectory]) -> tuple[torch.Tensor, dict]:
        net = getattr(model, "net", model)
        device = next(net.parameters()).device
        share = 1.0 / _context_parallel_size(model)  # of the row's mass and counts, per rank of its CP group

        def prepare() -> tuple[list[_Row], dict[str, Any], torch.Tensor, torch.Tensor | None]:
            if reference is not None and not reference.attached:
                raise RuntimeError("rl.kl_beta > 0 but no frozen reference is attached to the agent objective")
            if isinstance(window, PrefetchWindow):
                prepared, cached = window.take_inputs(
                    trajectories, route_shape=getattr(net, "_recorded_route_shape", None)
                )
                rows, batch, targets = _forward_inputs(
                    trajectories,
                    device,
                    loss_type=loss_type,
                    fixed_divisor=fixed_divisor,
                    routing=routing,
                    budget=budget,
                    prepared=prepared,
                )
                return rows, batch, targets, cached
            rows, batch, targets = _forward_inputs(
                trajectories, device, loss_type=loss_type, fixed_divisor=fixed_divisor, routing=routing, budget=budget
            )
            if rows and ("sampling_support_ids" in batch) != sampling_support_replay:
                raise ValueError("recorded sampling support and objective disagree")
            if sampling_support_replay and not getattr(model, "supports_sampling_support_replay", False):
                raise ValueError("policy does not implement sampling support replay")
            return rows, batch, targets, window.take(trajectories) if window is not None else None

        rows, batch, targets, reference_logprobs = run_rank_converged(prepare, "agent segment materialization")
        if reference is not None and window is None:
            # First, so its projection temporaries are gone before the policy's forward; probes run it too.
            natural = {key: value for key, value in batch.items() if key != FORWARD_REPLAY_BATCH_KEY}
            with torch.no_grad():
                reference_logprobs = _kept_logprobs(
                    reference.model, natural, targets, temperature, "reference", probe=not rows
                )  # [N]
        update = performance.active()
        if update is not None and rows:
            lengths = [t.transitions[0].recorded.tokens for t in trajectories if t.transitions[0].recorded is not None]
            update.record_work(net, lengths, targets.numel(), batch.get("image_grid_thw"))
        with performance.phase("policy_scoring"):
            current = _kept_logprobs(model, batch, targets, temperature, "policy", probe=not rows)  # [N]
        if not rows:
            denom = rank_mean_count(0, device)
            metrics = dict.fromkeys(_METRIC_NAMES, 0.0)
            metrics.update(agent_tokens=0, agent_segments=0)
            if reference is not None:
                metrics.update(agent_kl_mean=0.0, agent_kl_max=0.0)
            if behavior_correction != "none":
                metrics.update(dict.fromkeys(_BEHAVIOR_METRIC_NAMES, 0.0))
            metrics[OBJECTIVE_WEIGHT_SUM] = denom
            return current.sum() * 0.0, metrics
        counts = [row.count for row in rows]
        count = sum(counts)
        if current.shape != (count,):
            raise RuntimeError(f"the policy returned log-probabilities {tuple(current.shape)} for {count} positions")
        if len(rows) == 1:
            recorded = rows[0].behavior.to(device)  # [N]
            advantage = torch.full_like(current, rows[0].advantage)  # [N]
        else:
            recorded = torch.cat([row.behavior for row in rows]).to(device)  # [N]
            advantage = torch.cat([current.new_full((row.count,), row.advantage) for row in rows])  # [N]
        # The PPO anchor: pi_old, or mu itself under use_rollout_logprobs_for_loss. ``recorded`` (each row's
        # ``behavior``) is mu, the logprob the rollout sampled with.
        anchor = recorded if rollout_old else current.detach()  # [N]
        stats: dict = {}
        weight = (
            None
            if behavior_correction == "none"
            else behavior_weight(
                anchor,
                recorded,
                behavior_correction,
                tis_clip=tis_clip,
                mis_low=mis_low,
                mis_high=mis_high,
                stats=stats,
            )
        )  # [N]: multiplies each token's clipped term; the row divisors and the mass stay as they are
        per_token = clipped_policy_gradient_loss(
            current,
            anchor,
            advantage,
            eps_low,
            eps_high,
            reference=reference_logprobs,
            kl_beta=kl_beta,
            lower_bound_ratio=lower_bound_ratio if lower_bound_ratio > 0 else None,
            stats=stats,
            surrogate=surrogate,
            importance_sampling_level=level,
            token_counts=torch.tensor(counts, device=device) if level == "sequence" else None,
            kl_coeff_clamp=kl_coeff_clamp,
            kl_value_clamp=kl_value_clamp,
            kl_estimator=kl_estimator,
            token_weight=weight,
        )  # [N]
        if len(rows) == 1:
            numerator = per_token.sum() / rows[0].divisor  # []
        else:
            contributions = [
                values.sum() / row.divisor for values, row in zip(per_token.split(counts), rows, strict=True)
            ]
            numerator = torch.stack(contributions).sum()  # []
        denom = rank_mean_count(sum(row.weight for row in rows) * share, device)
        loss = numerator * normalization_scale(denom)  # []
        # miles' |train - rollout| per sampled token: nan and ±inf count as 0 but stay in the row's token count.
        abs_diff = torch.nan_to_num(
            (current.detach().float() - recorded.float()).abs(), nan=0.0, posinf=0.0, neginf=0.0
        )
        gap = (
            float(abs_diff.sum()) / count
            if len(rows) == 1
            else float(torch.stack([part.mean() for part in abs_diff.split(counts)]).mean())
        )  # mean over rows
        metrics = {
            # Each rank of a CP group backpropagates the row's loss scaled by cp (its mass is 1/cp) through its own
            # positions only; the group reports the row's loss once.
            "agent_loss": float(loss.detach()) * share,
            "agent_tokens": count * share,
            "agent_segments": len(rows) * share,
            "agent_clip_frac": stats["clip_count"] / count,
            "agent_ratio_absdev": stats["ratio_absdev_sum"] / count,
            "agent_train_rollout_logprob_abs_diff": gap,
            OBJECTIVE_WEIGHT_SUM: denom,
        }
        if reference is not None:
            metrics.update(agent_kl_mean=stats["kl_sum"] / count, agent_kl_max=stats["kl_max"])
        if weight is not None:
            metrics.update(
                agent_behavior_weight_mean=stats["behavior_weight_sum"] / count,
                agent_behavior_weight_max=stats["behavior_weight_max"],
                agent_behavior_truncated_frac=stats.get("behavior_truncated_count", 0.0) / count,
                agent_behavior_masked_frac=stats.get("behavior_masked_count", 0.0) / count,
            )
        if diagnostics and reference_logprobs is not None:
            directory = diagnostics if update is None else str(Path(diagnostics) / f"step-{update.step:06d}")
            with performance.phase("diagnostics"):
                _write_diagnostics(
                    directory,
                    model,
                    trajectories,
                    rows,
                    current,
                    recorded,
                    reference_logprobs,
                    kl_value_clamp,
                    kl_beta,
                    weight,
                )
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
    if surrogate == "cispo":
        identity.update(surrogate=surrogate, epsilon_low=eps_low, epsilon_high=eps_high)
    if sampling_support_replay:
        identity["sampling_support_replay"] = "fixed_csr_v1"
    if bool(getattr(algo_cfg, "mask_truncated_completions", False)):
        identity["left_out_episodes"] = "cut_without_positive_reward"
    if loss_type != PROMPT_MEAN_TOKEN_MEAN:
        identity["loss_type"] = loss_type
    if fixed_divisor is not None:
        identity["max_tokens"] = fixed_divisor
    if level != "token":
        identity["importance_sampling_level"] = level
    if not rollout_old:
        identity["pi_old"] = "current_forward"
    if behavior_correction == "tis":
        identity["behavior_correction"] = {"mode": "tis", "clip": tis_clip}
    elif behavior_correction == "mis":
        identity["behavior_correction"] = {"mode": "mis", "band": [mis_low, mis_high]}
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
    if getattr(algo_cfg, "unbiased_advantage", False):
        identity["unbiased_advantage"] = True
    if correction := int(getattr(algo_cfg, "advantage_std_correction", 0)):
        identity["advantage_std_correction"] = correction
    return Objective(
        objective,
        reduction=Reduction.TOKEN_SUM,
        metric_adapter=_metric_adapter(reference is not None, behavior_correction != "none"),
        identity=identity,
        reference_scorer=reference,
        reference_window=window,
    )

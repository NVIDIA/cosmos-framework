# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Agent GSPO against verl v0.8.0 (``tests/helpers/verl_reference.py``): the window's loss and gradient, the KL value
bound, the reduction over B, filtered group advantages and episode means over one or more segments."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.posttrain.algorithm.agent_grpo import make_recorded_objective
from cosmos_framework.posttrain.algorithm.primitives.objective import OBJECTIVE_WEIGHT_SUM
from cosmos_framework.posttrain.config.rl import GRPOConfig
from cosmos_framework.posttrain.control.loop.agent_admission import group_decision
from cosmos_framework.posttrain.control.loop.group_filter import GroupFilterConfig
from cosmos_framework.posttrain.data.packer.agent_episode import (
    EPISODE_TRAINED_TOKENS,
    UPDATE_ROW_WEIGHT,
    IneligibleEpisode,
    SamplingContract,
    episode_actions,
    episode_trajectory,
    load_segment,
    longest_root_segment,
    read_episode,
    root_episode,
    segment_rows,
)
from cosmos_framework.posttrain.roles.env.agent_episodes import AgentEpisodeRole, AttemptRecord
from cosmos_framework.posttrain.schema import FINAL_REWARD_KEY
from cosmos_framework.posttrain.tests.helpers.agent_episode_trace import SegmentPlan, write_episode
from cosmos_framework.posttrain.tests.helpers.verl_reference import filtered_grpo_advantage, gspo_kl_policy_loss

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

VOCAB = 101
GSPO = SimpleNamespace(
    loss_type="seq-mean-token-mean",
    trajectory_selection="longest",
    temperature=1.0,
    use_rollout_logprobs_for_loss=False,
    importance_sampling_level="sequence",
    epsilon_low=3e-4,
    epsilon_high=4e-4,
    lower_bound_ratio=0.0,
    kl_beta=0.001,
    kl_coeff_clamp=None,
    kl_value_clamp=10.0,
    trajectory_filter=["timeout", "env_setup_failed"],
    advantage_std_correction=1,
)


class ToyPolicy(torch.nn.Module):
    """A next-token model with the VLM policy capability: logits only at ``logits_to_keep``."""

    def __init__(self, seed: int = 0, scale: float = 0.5) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.embed = torch.nn.Embedding(VOCAB, 8)
        self.head = torch.nn.Linear(8, VOCAB)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * scale)

    def full_logits(self, ids: torch.Tensor) -> torch.Tensor:  # [L] -> [L,V]
        hidden = torch.cumsum(self.embed(ids), dim=0) / torch.arange(1, len(ids) + 1)[:, None]  # [L,H]
        return self.head(hidden)

    def prepare_policy_batch(self, batch: dict) -> dict:
        return {key: value for key, value in batch.items() if key != "attention_mask"}

    def forward_policy_batch(self, batch: dict) -> SimpleNamespace:
        logits = self.full_logits(batch["input_ids"][0])[batch["logits_to_keep"]]  # [K,V]
        return SimpleNamespace(logits=logits[None])


PLANS = (
    [SegmentPlan([([3, 4, 5], [10, 11, 12]), ([6], [13, 14, 15, 16])])],
    [SegmentPlan([([7, 8], [20, 21])])],
    [SegmentPlan([([9, 2, 2, 5], [30, 31, 32, 33, 34]), ([1], [35])])],
)


def _rows(tmp_path: Path, advantages: list[float], update_episodes: int) -> list:
    episodes = []
    for index, (plan, advantage) in enumerate(zip(PLANS, advantages, strict=True)):
        directory = write_episode(tmp_path / f"e{index}", plan, session_id=f"s{index}")
        episode = read_episode(directory, weight_version=3, sampling=SamplingContract(temperature=1.0), max_tokens=64)
        trajectory = episode_trajectory(episode, reward=0.0, group_id=f"g{index}", episode_id=f"e{index}")
        trajectory.transitions[0].advantage = advantage
        episodes.append(trajectory)
    return segment_rows(episodes, update_episodes=update_episodes)


def _window(objective, model: ToyPolicy, rows: list) -> torch.Tensor:
    """The trainer's accumulated window: Σ (loss · weight) / Σ weight, one row per call."""
    numerators, weights = [], []
    for row in rows:
        loss, metrics = objective(model, [row])
        numerators.append(loss * metrics[OBJECTIVE_WEIGHT_SUM])
        weights.append(metrics[OBJECTIVE_WEIGHT_SUM])
    return torch.stack(numerators).sum() / sum(weights)


def _verl(
    model: ToyPolicy,
    reference: ToyPolicy,
    rows: list,
    *,
    recorded_old: bool,
    batch: int,
    kl_penalty: str = "low_var_kl",
) -> torch.Tensor:
    """verl's GSPO + KL loss (``low_var_kl`` or ``mse``) over the same rows, from full-sequence logits, padded to [R,T]."""
    current, old, ref, advantages = [], [], [], []
    for row in rows:
        (transition,) = row.transitions
        sequence = load_segment(transition.recorded)
        sampled = sequence.loss_mask.nonzero().squeeze(-1)
        targets = sequence.token_ids[sampled]
        logp = torch.log_softmax(model.full_logits(sequence.token_ids), dim=-1)[sampled - 1, targets]  # [N]
        with torch.no_grad():
            ref_logp = torch.log_softmax(reference.full_logits(sequence.token_ids), dim=-1)[sampled - 1, targets]
        current.append(logp)
        old.append(sequence.logprobs if recorded_old else logp.detach())
        ref.append(ref_logp)
        advantages.append(torch.full_like(logp, transition.advantage))
    width = max(len(values) for values in current)

    def pad(values: list[torch.Tensor]) -> torch.Tensor:  # -> [R,T]
        return torch.stack([torch.nn.functional.pad(v, (0, width - len(v))) for v in values])

    mask = pad([torch.ones_like(values) for values in current])
    return gspo_kl_policy_loss(
        pad(old),
        pad(current),
        pad(ref),
        pad(advantages),
        mask,
        clip_ratio_low=3e-4,
        clip_ratio_high=4e-4,
        kl_loss_coef=0.001,
        global_batch_size=batch,
        kl_penalty=kl_penalty,
    )


def _grads(model: torch.nn.Module, loss: torch.Tensor) -> list[torch.Tensor]:
    model.zero_grad()
    loss.backward()
    return [parameter.grad.clone() for parameter in model.parameters()]


@pytest.mark.parametrize("recorded_old", [False, True], ids=["pi_old_current", "pi_old_recorded"])
def test_window_loss_and_gradient_equal_verl_gspo_with_low_var_kl(tmp_path: Path, recorded_old: bool) -> None:
    # Two of the update's five episodes have no row (filtered without a trajectory): they still count in B.
    rows = _rows(tmp_path, [1.5, -0.7, 0.0], update_episodes=5)
    model, reference = ToyPolicy(), ToyPolicy(seed=1, scale=3.0)  # a far reference: some tokens pass the k3 bound
    objective = make_recorded_objective(
        SimpleNamespace(**{**vars(GSPO), "use_rollout_logprobs_for_loss": recorded_old})
    )
    objective.reference_scorer.attach(reference)
    window = _window(objective, model, rows)
    window_grads = _grads(model, window)
    verl = _verl(model, reference, rows, recorded_old=recorded_old, batch=5)
    verl_grads = _grads(model, verl)
    assert float(window) == pytest.approx(float(verl), rel=1e-5)
    for ours, theirs in zip(window_grads, verl_grads, strict=True):
        torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-8)
    # Reverse control: verl over the R=3 rows instead of B=5 episodes is another loss.
    assert float(_verl(model, reference, rows, recorded_old=recorded_old, batch=3)) != pytest.approx(
        float(window), rel=1e-3
    )


def test_the_k3_value_bound_is_what_verl_clamps(tmp_path: Path) -> None:
    rows = _rows(tmp_path, [0.0, 0.0, 0.0], update_episodes=3)  # the KL term alone
    model, reference = ToyPolicy(), ToyPolicy(seed=1, scale=3.0)
    bounded = make_recorded_objective(GSPO)
    bounded.reference_scorer.attach(reference)
    unbounded = make_recorded_objective(SimpleNamespace(**{**vars(GSPO), "kl_value_clamp": None}))
    unbounded.reference_scorer.attach(reference)
    assert max(bounded(model, [row])[1]["agent_kl_max"] for row in rows) == 10.0, "a token must pass the bound"
    verl = float(_verl(model, reference, rows, recorded_old=False, batch=3))
    assert float(_window(bounded, model, rows)) == pytest.approx(verl, rel=1e-5)
    assert float(_window(unbounded, model, rows)) > verl * 1.01


def test_the_k2_estimator_is_verl_mse_and_joins_the_identity(tmp_path: Path) -> None:
    rows = _rows(tmp_path, [1.0, -0.5, 0.0], update_episodes=3)
    model, reference = ToyPolicy(), ToyPolicy(seed=1)
    k2 = make_recorded_objective(SimpleNamespace(**{**vars(GSPO), "kl_value_clamp": None, "kl_estimator": "k2"}))
    k2.reference_scorer.attach(reference)
    k3 = make_recorded_objective(SimpleNamespace(**{**vars(GSPO), "kl_value_clamp": None}))
    k3.reference_scorer.attach(reference)
    # Inside the ±20 nat clamp (k2 < 200), where ours and verl's unclamped `mse` agree exactly.
    assert 0.0 < max(k2(model, [row])[1]["agent_kl_max"] for row in rows) < 200.0
    window = _window(k2, model, rows)
    verl = _verl(model, reference, rows, recorded_old=False, batch=3, kl_penalty="mse")
    assert float(window) == pytest.approx(float(verl), rel=1e-5)
    for ours, theirs in zip(_grads(model, window), _grads(model, verl), strict=True):
        assert torch.allclose(ours, theirs, rtol=1e-4, atol=1e-7)
    assert k2.identity["kl"]["estimator"] == "k2" and "estimator" not in k3.identity["kl"]
    # Reverse control on the KL term alone (zero advantages): k3 is another penalty.
    kl_rows = _rows(tmp_path / "kl_only", [0.0, 0.0, 0.0], update_episodes=3)
    assert float(_window(k3, model, kl_rows)) != pytest.approx(float(_window(k2, model, kl_rows)), rel=1e-3)


def test_a_kl_objective_refuses_to_run_without_its_reference(tmp_path: Path) -> None:
    rows = _rows(tmp_path, [1.0, 0.0, 0.0], update_episodes=3)
    with pytest.raises(RuntimeError, match="no frozen reference is attached"):
        make_recorded_objective(GSPO)(ToyPolicy(), [rows[0]])
    missing_me = dataclasses.replace(
        rows[0], transitions=[dataclasses.replace(rows[0].transitions[0], algo_extra={"agent_update_row_weight": 1.0})]
    )
    attached = make_recorded_objective(SimpleNamespace(**{**vars(GSPO), "trajectory_selection": "all"}))
    attached.reference_scorer.attach(ToyPolicy(seed=1))
    with pytest.raises(ValueError, match="M_e"):
        attached(ToyPolicy(), [missing_me])
    missing_me.transitions[0].algo_extra[EPISODE_TRAINED_TOKENS] = 1
    with pytest.raises(ValueError, match="M_e"):
        attached(ToyPolicy(), [missing_me])
    with pytest.raises(ValueError, match="trajectory_selection"):
        make_recorded_objective(SimpleNamespace(**{**vars(GSPO), "trajectory_selection": "shortest"}))


@pytest.mark.parametrize("loss_type", ["seq-mean-token-mean", "token-mean"])
def test_multi_segment_gspo_matches_episode_and_global_token_means(tmp_path: Path, loss_type: str) -> None:
    # Episode 0 has 3 segments (pre-compaction, compaction, post-compaction: 3 + 2 + 4 = 9 trained tokens).
    # Episode 1 has 1 segment (2 trained tokens). Update B = 4 (two filtered episodes kept no rows).
    ep0_plans = [
        SegmentPlan([([3, 4], [10, 11, 12])]),
        SegmentPlan([([20, 21], [13, 14])]),
        SegmentPlan([([3, 4, 30], [15, 16, 17, 18])]),
    ]
    ep1_plans = [SegmentPlan([([7, 8], [20, 21])])]
    episodes = []
    for index, (plans, adv) in enumerate(((ep0_plans, 1.2), (ep1_plans, -0.8))):
        directory = write_episode(tmp_path / f"m{index}", plans, session_id=f"m{index}")
        ep = read_episode(directory, weight_version=3, sampling=SamplingContract(temperature=1.0), max_tokens=64)
        # Different prompt totals expose an accidental mean of prompt means.
        traj = episode_trajectory(ep, reward=0.0, group_id=f"g{index}", episode_id=f"m{index}")
        for tr in traj.transitions:
            tr.advantage = adv
        episodes.append(traj)
    rows = segment_rows(episodes, update_episodes=4)
    assert len(rows) == 4
    model, reference = ToyPolicy(), ToyPolicy(seed=1, scale=3.0)
    cfg = SimpleNamespace(
        **{**vars(GSPO), "loss_type": loss_type, "trajectory_selection": "all", "use_rollout_logprobs_for_loss": True}
    )
    objective = make_recorded_objective(cfg)
    assert objective.identity["loss_type"] == loss_type
    objective.reference_scorer.attach(reference)
    window = _window(objective, model, rows)
    window_grads = _grads(model, window)

    # Compute the reference from full logits, keeping the GSPO ratio local to each segment.
    from cosmos_framework.posttrain.algorithm.primitives.policy_gradient import clipped_policy_gradient_loss

    by_ep: dict[str, list[torch.Tensor]] = {"m0": [], "m1": []}
    for row in rows:
        ep_id = row.id.split("/")[0]
        tr = row.transitions[0]
        seq = load_segment(tr.recorded)
        sampled = seq.loss_mask.nonzero().squeeze(-1)
        targets = seq.token_ids[sampled]
        cur = torch.log_softmax(model.full_logits(seq.token_ids), dim=-1)[sampled - 1, targets]
        with torch.no_grad():
            ref = torch.log_softmax(reference.full_logits(seq.token_ids), dim=-1)[sampled - 1, targets]
        per_tok = clipped_policy_gradient_loss(
            cur,
            seq.logprobs,
            torch.full_like(cur, tr.advantage),
            3e-4,
            4e-4,
            reference=ref,
            kl_beta=0.001,
            lower_bound_ratio=None,
            importance_sampling_level="sequence",
            token_counts=torch.tensor([len(targets)]),
            kl_value_clamp=10.0,
        )
        by_ep[ep_id].append(per_tok)
    if loss_type == "token-mean":
        expected = torch.cat(by_ep["m0"] + by_ep["m1"]).mean()
    else:
        expected = (torch.cat(by_ep["m0"]).mean() + torch.cat(by_ep["m1"]).mean()) / 4.0
    expected_grads = _grads(model, expected)
    assert float(window) == pytest.approx(float(expected), rel=1e-5)
    for ours, theirs in zip(window_grads, expected_grads, strict=True):
        torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-8)


def test_a_probe_chunk_runs_the_reference_too() -> None:
    calls: list[str] = []

    class Recording(ToyPolicy):
        def __init__(self, label: str, seed: int) -> None:
            super().__init__(seed=seed)
            self.label = label

        def forward_policy_batch(self, batch: dict) -> SimpleNamespace:
            calls.append(self.label)
            return super().forward_policy_batch(batch)

    objective = make_recorded_objective(GSPO)
    objective.reference_scorer.attach(Recording("reference", 1))
    loss, metrics = objective(Recording("policy", 0), [])
    assert calls == ["reference", "policy"] and float(loss) == 0.0
    assert metrics[OBJECTIVE_WEIGHT_SUM] == 0.0 and metrics["agent_kl_max"] == 0.0


def _attempt(tmp_path: Path, name: str, group: str, reward: float | None, exception: str | None = None, *, trace=True):
    directory = None
    if trace:
        directory = str(write_episode(tmp_path / name, PLANS[0], session_id=name))
    status = "completed" if exception is None and reward is not None else "failed"
    return AttemptRecord(name, group, status, reward, directory, exception_type=exception)


@pytest.mark.parametrize("filters", [("timeout",), ("env_setup_failed",), ()])
def test_direct_provider_timeout_matches_verifier_admission(tmp_path: Path, filters: tuple[str, ...]) -> None:
    scored = [_attempt(tmp_path, f"a{i}", "A", reward) for i, reward in enumerate((1.0, 0.0, 1.0))]
    late = _attempt(tmp_path, "late", "A", None, "VerifierTimeoutError")
    for exception in ("VerifierTimeoutError", "DirectProviderTimeout"):
        attempts = [*scored, dataclasses.replace(late, exception_type=exception)]
        role = AgentEpisodeRole(
            SamplingContract(temperature=1.0),
            64,
            4,
            selection="longest",
            trajectory_filter=filters,
            score_timeouts=False,
        )
        verdicts = role.admit(attempts, 3)
        admitted = "timeout" in filters
        assert [v.admitted for v in verdicts] == [True, True, True, admitted]
        if not admitted:
            with pytest.raises(ValueError, match="not admitted"):
                role.rows(attempts)
            continue
        assert verdicts[-1].filtered == "timeout"
        advantages = {row.id.split("/")[0]: row.transitions[0].advantage for row in role.rows(attempts)}
        assert set(advantages) == {a.episode_id for a in attempts}
        assert advantages["late"] == 0.0  # KL only


def test_filtered_group_advantages_equal_verl(tmp_path: Path) -> None:
    attempts = [
        # A: one timed-out member leaves the baseline; the others normalize among themselves (sample std).
        _attempt(tmp_path, "a0", "A", 1.0),
        _attempt(tmp_path, "a1", "A", 0.0),
        _attempt(tmp_path, "a2", "A", 1.0, "NonZeroAgentExitCodeError"),  # out of turns: kept with its reward
        _attempt(tmp_path, "a3", "A", 1.0, "AgentTimeoutError"),
        # B: a lone kept member gets r / (1 + 1e-6).
        _attempt(tmp_path, "b0", "B", 1.0),
        _attempt(tmp_path, "b1", "B", None, "VerifierTimeoutError"),
        _attempt(tmp_path, "b2", "B", None, "SandboxApiException", trace=False),
        _attempt(tmp_path, "b3", "B", 0.0, "AgentTimeoutError"),
    ]
    role = AgentEpisodeRole(
        SamplingContract(temperature=1.0),
        64,
        4,
        selection="longest",
        trajectory_filter=("timeout", "env_setup_failed"),
        correction=1,
    )
    verdicts = role.admit(attempts, 3)
    assert all(verdict.admitted for verdict in verdicts)
    assert [verdict.filtered for verdict in verdicts] == [
        None,
        None,
        None,
        "timeout",
        None,
        "timeout",
        "env_setup_failed",
        "timeout",
    ]
    rows = role.rows(attempts)
    advantage = {row.id.split("/")[0]: row.transitions[0].advantage for row in rows}
    dropped = [verdict.filtered is not None for verdict in verdicts]
    expected = filtered_grpo_advantage([a.reward or 0.0 for a in attempts], [a.group_id for a in attempts], dropped)
    # The unscored SandboxApiException episode keeps no row; every other one does.
    assert set(advantage) == {a.episode_id for a in attempts} - {"b2"}
    for attempt, value in zip(attempts, expected, strict=True):
        if attempt.episode_id in advantage:
            assert advantage[attempt.episode_id] == pytest.approx(value, rel=1e-6, abs=1e-7), attempt.episode_id
    assert advantage["b0"] == pytest.approx(1.0 / (1.0 + 1e-6))
    # Every row carries B / R: 8 episodes over 7 rows.
    assert {row.transitions[0].algo_extra["agent_update_row_weight"] for row in rows} == {8 / 7}
    # Reverse control: the population std gives group A other advantages.
    population = AgentEpisodeRole(
        SamplingContract(temperature=1.0), 64, 4, selection="longest", trajectory_filter=("timeout", "env_setup_failed")
    )
    population.admit(attempts, 3)
    other = {row.id.split("/")[0]: row.transitions[0].advantage for row in population.rows(attempts)}
    assert other["a0"] != pytest.approx(advantage["a0"], rel=1e-3)


def test_scored_timeouts_train_with_their_score_in_the_baseline(tmp_path: Path) -> None:
    attempts = [
        _attempt(tmp_path, "a0", "A", 1.0),
        _attempt(tmp_path, "a1", "A", 0.0),
        _attempt(tmp_path, "a2", "A", 0.0, "AgentTimeoutError"),
        _attempt(tmp_path, "a3", "A", 1.0, "AgentTimeoutError"),  # solved before its time ran out
        _attempt(tmp_path, "b0", "B", 1.0),
        _attempt(tmp_path, "b1", "B", None, "VerifierTimeoutError"),  # no score: env_setup_failed, no row
        _attempt(tmp_path, "b2", "B", 1.0),
        _attempt(tmp_path, "b3", "B", 0.0, "AgentTimeoutError"),
    ]
    role = AgentEpisodeRole(
        SamplingContract(temperature=1.0),
        64,
        4,
        selection="longest",
        trajectory_filter=("env_setup_failed",),
        score_timeouts=True,
        correction=1,
    )
    verdicts = role.admit(attempts, 3)
    assert all(verdict.admitted for verdict in verdicts)
    assert [verdict.filtered for verdict in verdicts] == [None] * 5 + ["env_setup_failed"] + [None] * 2
    rows = role.rows(attempts)
    advantage = {row.id.split("/")[0]: row.transitions[0].advantage for row in rows}
    assert set(advantage) == {attempt.episode_id for attempt in attempts} - {"b1"}
    dropped = [verdict.filtered is not None for verdict in verdicts]
    expected = filtered_grpo_advantage([a.reward or 0.0 for a in attempts], [a.group_id for a in attempts], dropped)
    for attempt, value in zip(attempts, expected, strict=True):
        if attempt.episode_id in advantage:
            assert advantage[attempt.episode_id] == pytest.approx(value, rel=1e-6, abs=1e-7), attempt.episode_id
    # A timed-out failure is penalized like a finished one; a timed-out success is rewarded like one.
    assert advantage["a2"] == pytest.approx(advantage["a1"]) and advantage["a2"] < 0
    assert advantage["a3"] == pytest.approx(advantage["a0"]) and advantage["a3"] > 0
    assert advantage["b3"] < 0
    assert {row.transitions[0].algo_extra["agent_update_row_weight"] for row in rows} == {8 / 7}
    identity = make_recorded_objective(
        SimpleNamespace(**{**vars(GSPO), "trajectory_filter": ["env_setup_failed"], "score_timeouts": True})
    ).identity
    assert identity["score_timeouts"] is True and identity["trajectory_filter"] == ["env_setup_failed"]
    assert "score_timeouts" not in make_recorded_objective(GSPO).identity


def test_unified_admission_preserves_group_mass_and_only_trains_valid_timeouts(tmp_path: Path) -> None:
    attempts = [
        _attempt(tmp_path, "clean", "A", 0.0),
        _attempt(tmp_path, "late", "A", 1.0, "AgentTimeoutError"),
        _attempt(tmp_path, "trial", "A", None, "TrialTimeoutError", trace=False),
        _attempt(tmp_path, "unscored", "A", None, "AgentTimeoutError"),
        AttemptRecord("empty", "A", "completed", 1.0, str(write_episode(tmp_path / "empty", []))),
    ]
    # One additional missing slot contributes to B just like the rowless slots above.
    group_size = len(attempts) + 1
    for policy, filters in ((None, ()), (None, ("timeout",)), ("score", ()), ("zero", ()), ("filter", ("timeout",))):
        role = AgentEpisodeRole(
            SamplingContract(temperature=1.0),
            64,
            group_size,
            unified_admission=True,
            selection="longest",
            agent_timeout_policy=policy,
            trajectory_filter=filters,
            score_timeouts=policy in ("zero", "score"),
            correction=1,
        )
        verdicts = role.admit(attempts, 3)
        kl_only = "timeout" in filters
        assert all(v.admitted for v in verdicts)
        assert [v.filtered for v in verdicts] == [
            None,
            "timeout" if kl_only else None,
            "trial_timeout",
            "env_setup_failed",
            "no_training_content",
        ]
        assert role.masking(attempts)["informative_groups"] == int(not kl_only and policy != "zero")
        rows = role.rows(attempts)
        assert [row.session for row in rows] == ["clean", "late"]
        expected = filtered_grpo_advantage([0.0, float(policy != "zero")], ["A", "A"], [False, kl_only])
        assert [row.transitions[0].advantage for row in rows] == pytest.approx(expected, abs=1e-6)
        model, reference = ToyPolicy(), ToyPolicy(seed=1, scale=3.0)
        objective = make_recorded_objective(GSPO)
        objective.reference_scorer.attach(reference)
        ours = _window(objective, model, rows)
        target = _verl(model, reference, rows, recorded_old=False, batch=group_size)
        torch.testing.assert_close(ours, target)
        for actual, wanted in zip(_grads(model, ours), _grads(model, target), strict=True):
            torch.testing.assert_close(actual, wanted, rtol=1e-5, atol=1e-8)


def test_mixed_draw_keeps_tied_group_kl_and_full_slot_denominator(tmp_path: Path) -> None:
    # A ties after applying the timeout reward policy. B remains informative.
    attempts = [
        _attempt(tmp_path, "a0", "A", 0.0),
        _attempt(tmp_path, "a1", "A", 1.0, "AgentTimeoutError"),
        _attempt(tmp_path, "a2", "A", None, "TrialTimeoutError", trace=False),
        _attempt(tmp_path, "b0", "B", 0.0),
        _attempt(tmp_path, "b1", "B", 1.0),
        _attempt(tmp_path, "b2", "B", None, "TrialTimeoutError", trace=False),
    ]
    for exact in (True, False):
        role = AgentEpisodeRole(
            SamplingContract(1.0),
            64,
            3,
            selection="longest",
            score_timeouts=True,
            agent_timeout_policy="zero",
            correction=1,
            unified_admission=True,
        )
        verdicts = role.admit(attempts, 3, exact_version=exact)
        assert all(v.admitted for v in verdicts)
        assert role.masking(attempts)["informative_groups"] == 1
        config = SimpleNamespace(
            group_size=3,
            min_group_size=2,
            unused_group_policy="retry",
            max_group_retries=1,
            group_filter=GroupFilterConfig(drop_all_zero=True),
        )
        assert group_decision(config, verdicts[:3], 0) == "retry"
        assert group_decision(config, verdicts[3:], 0) == "keep"
        config.min_group_size = 3
        matched: list[str] = []
        assert group_decision(config, verdicts[:3], 0, matched=matched) == "retry"
        assert set(matched) == {"incomplete", "all_zero"}
        assert group_decision(config, verdicts[3:], 1) == "drop"
        config.unused_group_policy = "drop"
        assert group_decision(config, verdicts[:3], 0) == "drop"
        rows = role.rows(attempts)
        assert [r.session for r in rows] == ["a0", "a1", "b0", "b1"]
        assert [r.transitions[0].advantage for r in rows[:2]] == [0.0, 0.0]
        assert {r.transitions[0].algo_extra["agent_update_row_weight"] for r in rows} == {6 / 4}

        model, reference = ToyPolicy(), ToyPolicy(seed=1, scale=3.0)
        objective = make_recorded_objective(GSPO)
        objective.reference_scorer.attach(reference)
        actual = _window(objective, model, rows)
        expected = _verl(model, reference, rows, recorded_old=False, batch=6)
        torch.testing.assert_close(actual, expected)
        for grad, wanted in zip(_grads(model, actual), _grads(model, expected), strict=True):
            torch.testing.assert_close(grad, wanted, rtol=1e-5, atol=1e-8)
        kl = _window(objective, model, rows[:2])
        assert kl.item() > 0 and any(g.abs().sum() > 0 for g in _grads(model, kl))


def test_trial_deadline_is_an_independent_rowless_filter(tmp_path: Path) -> None:
    peers = [_attempt(tmp_path, f"a{i}", "A", float(i % 2)) for i in range(7)]
    expired = _attempt(tmp_path, "expired", "A", None, "TrialTimeoutError", trace=False)
    attempts = [*peers, expired]
    expected = filtered_grpo_advantage([a.reward or 0.0 for a in peers], ["A"] * len(peers), [False] * len(peers))
    for policy in (None, "filter", "score", "zero"):
        filters = ["env_setup_failed", "invalid_tokens"]
        if policy in (None, "filter"):
            filters.append("timeout")
        for enabled in (False, True):
            config = GRPOConfig(
                agent_timeout_policy=policy,
                score_timeouts=policy in ("score", "zero"),
                trajectory_filter=filters + (["trial_timeout"] if enabled else []),
            )
            role = AgentEpisodeRole(
                SamplingContract(temperature=1.0),
                64,
                len(attempts),
                selection="longest",
                trajectory_filter=tuple(config.trajectory_filter),
                score_timeouts=config.score_timeouts,
                agent_timeout_policy=config.agent_timeout_policy,
                correction=1,
            )
            verdict = role.admit(attempts, 3)[-1]
            assert verdict.admitted is enabled and verdict.reason == "trial_timeout"
            if not enabled:
                with pytest.raises(ValueError, match="not admitted"):
                    role.rows(attempts)
                continue
            assert verdict.filtered == "trial_timeout"
            rows = role.rows(attempts)
            assert [row.id.split("/")[0] for row in rows] == [a.episode_id for a in peers]
            assert [row.transitions[0].advantage for row in rows] == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("policy", ["score", "zero", "filter"])
def test_agent_timeout_policy_uses_only_valid_scored_agent_timeouts(tmp_path: Path, policy: str) -> None:
    attempts = [
        _attempt(tmp_path, "pass", "A", 1.0),
        _attempt(tmp_path, "fail", "A", 0.0),
        _attempt(tmp_path, "late", "A", 1.0, "AgentTimeoutError"),
        _attempt(tmp_path, "late_fail", "A", 0.0, "AgentTimeoutError"),
        _attempt(tmp_path, "no_score", "A", None, "AgentTimeoutError"),
        _attempt(tmp_path, "verifier", "A", None, "VerifierTimeoutError"),
        _attempt(tmp_path, "scored_verifier", "A", 1.0, "VerifierTimeoutError"),
        _attempt(tmp_path, "no_trace", "A", 1.0, "AgentTimeoutError", trace=False),
    ]
    filters = ["env_setup_failed", "timeout"] if policy == "filter" else ["env_setup_failed"]
    rl = GRPOConfig(agent_timeout_policy=policy, score_timeouts=policy != "filter", trajectory_filter=filters)
    role = AgentEpisodeRole(
        SamplingContract(temperature=1.0),
        64,
        len(attempts),
        selection="longest",
        trajectory_filter=tuple(rl.trajectory_filter),
        score_timeouts=rl.score_timeouts,
        agent_timeout_policy=rl.agent_timeout_policy,
        correction=1,
    )
    verdicts = role.admit(attempts, 3)
    assert all(v.admitted for v in verdicts)
    report = role.masking(attempts)["agent_timeout_rewards"]
    assert isinstance(report, dict)
    rows = {r.id.split("/")[0]: r for r in role.rows(attempts)}
    assert set(rows) == {"pass", "fail", "late", "late_fail", "scored_verifier"}
    missing = "env_setup_failed"
    timeout = "timeout" if policy == "filter" else None
    reasons = [None, None, timeout, timeout, missing, missing, None, missing]
    assert [v.filtered for v in verdicts] == reasons
    scores = [1.0, 0.0, float(policy == "score"), 0.0, 0.0, 0.0, 1.0, 0.0]
    expected = filtered_grpo_advantage(scores, [a.group_id for a in attempts], [r is not None for r in reasons])
    assert report["kept"] == reasons.count(None)
    assert report["train_mean"] == pytest.approx(sum(scores) / reasons.count(None))
    assert report["raw_mean"] == pytest.approx(4 / 6)
    for a, reason, reward, advantage in zip(attempts, reasons, scores, expected, strict=True):
        assert report["episodes"][a.episode_id] == {
            "raw_reward": a.reward,
            "train_reward": reward if reason is None else None,
            "filtered": reason,
            "has_row": a.episode_id in rows,
        }
        if a.episode_id in rows:
            (transition,) = rows[a.episode_id].transitions
            assert transition.reward == {FINAL_REWARD_KEY: reward}
            assert transition.advantage == pytest.approx(advantage, abs=1e-6)
            assert transition.algo_extra["agent_update_row_weight"] == len(attempts) / len(rows)
    assert attempts[2].reward == 1.0
    objective = make_recorded_objective(
        SimpleNamespace(
            **{
                **vars(GSPO),
                "trajectory_filter": filters,
                "score_timeouts": rl.score_timeouts,
                "agent_timeout_policy": policy,
            }
        )
    )
    assert objective.identity["agent_timeout_policy"] == policy
    late = rows["late"].transitions[0]
    if policy == "zero":
        assert late.advantage == rows["fail"].transitions[0].advantage < 0
    elif policy == "score":
        assert late.advantage == rows["pass"].transitions[0].advantage > 0
    else:
        assert late.advantage == 0
        model = ToyPolicy()
        objective.reference_scorer.attach(ToyPolicy(seed=1))
        loss, metrics = objective(model, [rows["late"]])
        assert metrics["agent_kl_mean"] > 0 and float(loss.detach()) > 0
        assert any(torch.count_nonzero(g) for g in _grads(model, loss))


@pytest.mark.parametrize("policy", ["zero", "filter"])
def test_only_agent_timeouts_keep_their_rows_when_no_peer_is_scored(tmp_path: Path, policy: str) -> None:
    attempts = [
        _attempt(tmp_path, "late", "A", 1.0, "AgentTimeoutError"),
        _attempt(tmp_path, "infra", "A", None, "SandboxApiException", trace=False),
    ]
    role = AgentEpisodeRole(
        SamplingContract(temperature=1.0),
        64,
        2,
        selection="longest",
        trajectory_filter=("env_setup_failed", "timeout") if policy == "filter" else ("env_setup_failed",),
        score_timeouts=policy == "zero",
        agent_timeout_policy=policy,
        correction=1,
    )
    assert all(v.admitted for v in role.admit(attempts, 3))
    report = role.masking(attempts)["agent_timeout_rewards"]
    assert isinstance(report, dict)
    assert report["train_mean"] == (None if policy == "filter" else 0.0)
    (row,) = role.rows(attempts)
    assert row.id == "late/000" and row.transitions[0].advantage == 0.0


@pytest.mark.parametrize(
    ("policy", "scoring", "filters"),
    [
        ("skip", True, ["env_setup_failed"]),
        ("zero", False, ["env_setup_failed", "timeout"]),
        ("filter", True, ["env_setup_failed"]),
        ("filter", False, ["timeout"]),
        ("score", False, []),
    ],
)
def test_inconsistent_agent_timeout_policy_is_rejected(policy: str, scoring: bool, filters: list[str]) -> None:
    with pytest.raises(ValueError, match="agent_timeout_policy"):
        GRPOConfig(agent_timeout_policy=policy, score_timeouts=scoring, trajectory_filter=filters)


def test_without_a_filter_admission_is_unchanged(tmp_path: Path) -> None:
    attempts = [
        _attempt(tmp_path, "a0", "A", 1.0),
        _attempt(tmp_path, "a1", "A", 1.0, "NonZeroAgentExitCodeError"),
        _attempt(tmp_path, "a2", "A", 1.0, "AgentTimeoutError"),
    ]
    verdicts = AgentEpisodeRole(SamplingContract(temperature=1.0), 64, 3).admit(attempts, 3)
    assert [verdict.admitted for verdict in verdicts] == [True, False, False]
    assert verdicts[1].reason == "attempt failed" and verdicts[1].filtered is None
    # A reason the filter does not list leaves its episode out instead.
    only_timeouts = AgentEpisodeRole(SamplingContract(temperature=1.0), 64, 3, trajectory_filter=("timeout",))
    unscored = _attempt(tmp_path, "u0", "A", None, "SandboxApiException", trace=False)
    (verdict,) = only_timeouts.admit([unscored], 3)
    assert not verdict.admitted and verdict.reason == "env_setup_failed, not filtered"


def test_one_sequence_per_episode_is_the_root_agents_longest_segment(tmp_path: Path) -> None:
    plans = [
        SegmentPlan([([40, 41, 50], [60, 61, 62])]),
        # A delegated subagent (x-claude-code-agent-id): it samples the most tokens and stays out.
        SegmentPlan([([42, 43, 51], [63, 64, 65, 66, 67])]),
        # Auto-compaction on the root session (no agent_id): ties segment 0, the later one wins.
        SegmentPlan([([44, 45, 70], [68, 69, 70])]),
    ]
    origins = {
        "r00": {"kind": "claude-code", "session_id": "s-root"},
        "r10": {"kind": "claude-code", "session_id": "s-root", "agent_id": "sub-1"},
        "r20": {"kind": "claude-code", "session_id": "s-root"},
    }
    sampling = SamplingContract(temperature=1.0)
    directory = write_episode(tmp_path / "cc", plans, agent="claude-code", origins=origins)
    episode = read_episode(directory, weight_version=3, sampling=sampling, max_tokens=64)
    spans = episode_actions(episode)
    assert [span.main for span in spans] == [True, False, True]
    chosen = longest_root_segment(root_episode(episode, spans))
    assert [segment.index for segment in chosen.segments] == [2]
    # Reverse control: when events name every generation as the root's, segment 1 (the longest overall) wins.
    events = read_episode(write_episode(tmp_path / "events", plans), weight_version=3, sampling=sampling, max_tokens=64)
    assert [s.index for s in longest_root_segment(root_episode(events, episode_actions(events))).segments] == [1]
    with pytest.raises(IneligibleEpisode, match="root agent recorded no segment"):
        longest_root_segment(dataclasses.replace(episode, segments=()))


EPISODE_MEAN_GSPO = SimpleNamespace(**{**vars(GSPO), "trajectory_selection": "all"})

# Three multi-segment episodes matching unequal segment counts and unequal token lengths:
#   e0: 2 segments (8 + 2 = 10 tokens -> 80% / 20% within episode, 4:1 ratio like 80k / 20k)
#   e1: 1 segment  (5 tokens -> 100% within episode, like 25k)
#   e2: 3 segments (3 + 4 + 2 = 9 tokens)
MULTI_SEGMENT_PLANS = (
    [
        SegmentPlan([([3, 4], [10, 11, 12, 13]), ([5], [14, 15, 16, 17])]),
        SegmentPlan([([6, 7], [18, 19])]),
    ],
    [
        SegmentPlan([([8, 9, 2], [20, 21, 22, 23, 24])]),
    ],
    [
        SegmentPlan([([4, 5], [30, 31, 32])]),
        SegmentPlan([([6, 7], [33, 34, 35, 36])]),
        SegmentPlan([([8, 9], [37, 38])]),
    ],
)


def _multi_segment_rows(
    tmp_path: Path,
    plans: tuple[list[SegmentPlan], ...],
    advantages: list[float],
    update_episodes: int,
    *,
    behavior_logprob_shifts: list[float] | None = None,
) -> list:
    episodes = []
    for index, (plan, advantage) in enumerate(zip(plans, advantages, strict=True)):
        directory = write_episode(tmp_path / f"ep{index}", plan, session_id=f"ms{index}")
        episode = read_episode(directory, weight_version=3, sampling=SamplingContract(temperature=1.0), max_tokens=64)
        trajectory = episode_trajectory(episode, reward=0.0, group_id=f"g{index}", episode_id=f"ep{index}")
        for transition in trajectory.transitions:
            transition.advantage = advantage
        episodes.append(trajectory)
    rows = segment_rows(episodes, update_episodes=update_episodes)
    if behavior_logprob_shifts is not None:
        # Rewrite recorded logprobs per segment (updating pinned sha256) so GSPO ratio != 1 and varies per segment.
        import hashlib
        import json

        for row, shift in zip(rows, behavior_logprob_shifts, strict=True):
            seg = row.transitions[0].recorded
            seg_file = Path(seg.directory) / "segments" / f"{seg.index:06d}.json"
            payload = json.loads(seg_file.read_text())
            payload["token_logprobs"] = [None if v is None else float(v) + shift for v in payload["token_logprobs"]]
            raw = json.dumps(payload).encode("utf-8")
            seg_file.write_bytes(raw)
            row.transitions[0].recorded = dataclasses.replace(seg, sha256=hashlib.sha256(raw).hexdigest())
    return rows


def _episode_mean_reference(
    model: ToyPolicy,
    reference: ToyPolicy | None,
    rows: list,
    *,
    recorded_old: bool,
    batch: int,
    kl_beta: float = 0.001,
    episode_level_ratio: bool = False,
    fixed_divisor: int | None = None,
) -> torch.Tensor:
    """Sum token losses per episode and divide by its trained length or a common fixed divisor."""
    by_episode: dict[str, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float]]] = {}
    for row in rows:
        (transition,) = row.transitions
        ep_id = row.id.split("/")[0]
        sequence = load_segment(transition.recorded)
        sampled = sequence.loss_mask.nonzero().squeeze(-1)
        targets = sequence.token_ids[sampled]
        logp = torch.log_softmax(model.full_logits(sequence.token_ids), dim=-1)[sampled - 1, targets]
        old = sequence.logprobs if recorded_old else logp.detach()
        ref_logp = None
        if reference is not None:
            with torch.no_grad():
                ref_logp = torch.log_softmax(reference.full_logits(sequence.token_ids), dim=-1)[sampled - 1, targets]
        by_episode.setdefault(ep_id, []).append((logp, old, ref_logp, float(transition.advantage)))

    total = torch.zeros((), dtype=torch.float32)
    for segments in by_episode.values():
        ep_tokens = sum(logp.numel() for logp, _, _, _ in segments)
        if episode_level_ratio:
            all_logp = torch.cat([s[0] for s in segments])
            all_old = torch.cat([s[1] for s in segments])
            ep_log_ratio = (all_logp - all_old).mean()
        ep_sum = torch.zeros((), dtype=torch.float32)
        for logp, old, ref_logp, adv in segments:
            seq_log_ratio = ep_log_ratio if episode_level_ratio else (logp - old).mean()
            ratio = torch.exp(torch.clamp(logp - logp.detach() + seq_log_ratio.detach(), max=10.0))
            unclipped = -adv * ratio
            clipped = -adv * ratio.clamp(1.0 - 3e-4, 1.0 + 4e-4)
            token_loss = torch.maximum(unclipped, clipped)
            if ref_logp is not None and kl_beta > 0.0:
                diff = (ref_logp - logp).clamp(-20.0, 20.0)
                k3 = (torch.exp(diff) - diff - 1.0).clamp(-10.0, 10.0)
                token_loss = token_loss + kl_beta * k3
            ep_sum = ep_sum + token_loss.sum()
        total = total + ep_sum / (ep_tokens if fixed_divisor is None else fixed_divisor)
    return total / batch


def test_fixed_gspo_removes_inverse_length_weighting_on_failed_tokens(tmp_path: Path) -> None:
    # Identical targets and uniform logits isolate the reduction. The target bias gradient sums
    # the contributions of all trained tokens, so dividing it by length gives the per-token signal.
    lengths = (2, 20)
    target = 10
    plans = tuple([SegmentPlan([([3, 4], [target] * length)])] for length in lengths)
    rows = _multi_segment_rows(tmp_path, plans, [-1.0, -1.0], update_episodes=2)
    model = ToyPolicy(scale=0.0)
    for mode, expected_ratio in (("seq-mean-token-mean", 10.0), ("seq-mean-token-sum-fixed", 1.0)):
        cfg = SimpleNamespace(**{**vars(GSPO), "loss_type": mode, "kl_beta": 0.0})
        objective = make_recorded_objective(cfg, max_tokens=64)
        penalties = []
        for row, length in zip(rows, lengths, strict=True):
            loss, _ = objective(model, [row])
            (grad,) = torch.autograd.grad(loss, model.head.bias)  # [V]
            penalties.append(grad[target].item() / length)
        assert min(penalties) > 0
        assert penalties[0] / penalties[1] == pytest.approx(expected_ratio)


def test_fixed_gspo_preserves_batch_mass_and_uses_one_divisor_across_segments(tmp_path: Path) -> None:
    # Two unequal failures, a KL-only episode and two filtered slots. A per-episode mean would
    # give each token in the shorter failure twice the weight of a token in the longer one.
    rows = _multi_segment_rows(tmp_path, MULTI_SEGMENT_PLANS, [-1.0, -1.0, 0.0], update_episodes=5)
    model, reference = ToyPolicy(), ToyPolicy(seed=1)
    cfg = SimpleNamespace(**{**vars(EPISODE_MEAN_GSPO), "loss_type": "seq-mean-token-sum-fixed"})
    objective = make_recorded_objective(cfg, max_tokens=64)
    objective.reference_scorer.attach(reference)
    loss = _window(objective, model, rows)
    expected = _episode_mean_reference(model, reference, rows, recorded_old=False, batch=5, fixed_divisor=64)
    torch.testing.assert_close(loss, expected)
    for got, want in zip(_grads(model, loss), _grads(model, expected), strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-8)


def test_fixed_gspo_requires_a_positive_bound_and_pins_it_for_resume() -> None:
    cfg = SimpleNamespace(**{**vars(GSPO), "loss_type": "seq-mean-token-sum-fixed"})
    for invalid in (None, 0, -1, True):
        with pytest.raises(ValueError, match="max_tokens"):
            make_recorded_objective(cfg, max_tokens=invalid)
    assert make_recorded_objective(cfg, max_tokens=64).identity != make_recorded_objective(cfg, max_tokens=128).identity
    cfg.advantage_std_correction = 0
    legacy = make_recorded_objective(cfg, max_tokens=64).identity
    cfg.unbiased_advantage = False
    assert make_recorded_objective(cfg, max_tokens=64).identity == legacy
    cfg.unbiased_advantage = True
    assert make_recorded_objective(cfg, max_tokens=64).identity != legacy
    assert make_recorded_objective(GSPO, max_tokens=64).identity == make_recorded_objective(GSPO).identity


@pytest.mark.parametrize("recorded_old", [False, True], ids=["pi_old_current", "pi_old_recorded"])
def test_episode_mean_multi_segment_loss_and_gradient_match_reference(tmp_path: Path, recorded_old: bool) -> None:
    # 3 multi-segment episodes (6 rows) + 2 rowless filtered episodes -> B = 5.
    # Ep2 has advantage=0.0 (valid timeout trajectory) and still contributes KL.
    shifts = [0.002, -0.003, 0.001, -0.002, 0.003, -0.001] if recorded_old else None
    rows = _multi_segment_rows(
        tmp_path,
        MULTI_SEGMENT_PLANS,
        [1.5, -0.7, 0.0],
        update_episodes=5,
        behavior_logprob_shifts=shifts,
    )
    assert len(rows) == 6
    assert [row.transitions[0].algo_extra[EPISODE_TRAINED_TOKENS] for row in rows] == [10, 10, 5, 9, 9, 9]
    # Each of the three retained episodes carries 5/3 of the batch mass, split across its tokens.
    assert [row.transitions[0].algo_extra[UPDATE_ROW_WEIGHT] for row in rows] == pytest.approx(
        [4 / 3, 1 / 3, 5 / 3, 5 / 9, 20 / 27, 10 / 27]
    )

    model, reference = ToyPolicy(), ToyPolicy(seed=1, scale=3.0)
    objective = make_recorded_objective(
        SimpleNamespace(**{**vars(EPISODE_MEAN_GSPO), "use_rollout_logprobs_for_loss": recorded_old})
    )
    objective.reference_scorer.attach(reference)
    window = _window(objective, model, rows)
    window_grads = _grads(model, window)

    ref_loss = _episode_mean_reference(model, reference, rows, recorded_old=recorded_old, batch=5)
    ref_grads = _grads(model, ref_loss)
    assert float(window) == pytest.approx(float(ref_loss), rel=1e-5)
    for ours, theirs in zip(window_grads, ref_grads, strict=True):
        torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-8)

    # Reverse control 1: dividing by active episodes (3) instead of global B (5) disagrees.
    wrong_b = _episode_mean_reference(model, reference, rows, recorded_old=recorded_old, batch=3)
    assert float(wrong_b) != pytest.approx(float(window), rel=1e-3)
    # Reverse control 2: treating every segment as an equal-weight sequence (verl per-row mean) disagrees.
    wrong_per_row = _verl(model, reference, rows, recorded_old=recorded_old, batch=5)
    assert float(wrong_per_row) != pytest.approx(float(window), rel=1e-3)
    # Reverse control 3: under recorded pi_old, cross-segment episode-level GSPO ratio disagrees with per-segment ratio.
    if recorded_old:
        wrong_ep_ratio = _episode_mean_reference(
            model, reference, rows, recorded_old=True, batch=5, episode_level_ratio=True
        )
        assert float(wrong_ep_ratio) != pytest.approx(float(window), rel=1e-4)


def test_episode_mean_single_segment_matches_longest_and_multi_segment_has_no_extra_weight(tmp_path: Path) -> None:
    # 1. Single-segment episodes: all + seq-mean-token-mean is numerically and gradient-identical to longest.
    rows_single = _rows(tmp_path / "single", [1.2, -0.8, 0.3], update_episodes=4)
    model, reference = ToyPolicy(), ToyPolicy(seed=2, scale=2.0)
    obj_longest = make_recorded_objective(GSPO)
    obj_all = make_recorded_objective(EPISODE_MEAN_GSPO)
    obj_longest.reference_scorer.attach(reference)
    obj_all.reference_scorer.attach(reference)
    loss_longest = _window(obj_longest, model, rows_single)
    grads_longest = _grads(model, loss_longest)
    loss_all = _window(obj_all, model, rows_single)
    grads_all = _grads(model, loss_all)
    assert float(loss_all) == pytest.approx(float(loss_longest), rel=1e-6)
    for g_all, g_long in zip(grads_all, grads_longest, strict=True):
        torch.testing.assert_close(g_all, g_long, rtol=1e-6, atol=1e-8)

    # 2. Exact segment weights for 2 episodes: Ep0 has 8 + 2 tokens, Ep1 has 5 tokens -> weights 40%, 10%, 50%.
    # With kl_beta=0, pi_old=current_forward (ratio=1), and constant advantage A=-1.0, every token loss is +1.0,
    # so each row's weighted contribution to the window loss equals its exact weight in the final loss!
    two_ep_rows = _multi_segment_rows(tmp_path / "two_ep", MULTI_SEGMENT_PLANS[:2], [-1.0, -1.0], update_episodes=2)
    assert len(two_ep_rows) == 3
    no_kl = SimpleNamespace(**{**vars(EPISODE_MEAN_GSPO), "kl_beta": 0.0})
    obj_no_kl = make_recorded_objective(no_kl)
    contributions, weights = [], []
    for row in two_ep_rows:
        loss, metrics = obj_no_kl(model, [row])
        contributions.append(float(loss.detach()) * metrics[OBJECTIVE_WEIGHT_SUM])
        weights.append(metrics[OBJECTIVE_WEIGHT_SUM])
    total_weight = sum(weights)
    assert total_weight == pytest.approx(2.0, rel=1e-6)
    segment_weights = [c / total_weight for c in contributions]
    assert segment_weights == pytest.approx([0.40, 0.10, 0.50], rel=1e-6)
    # Ep0's two segments sum to 0.50 (equal to single-segment Ep1) -> splitting never adds extra episode weight.
    assert segment_weights[0] + segment_weights[1] == pytest.approx(segment_weights[2], rel=1e-6)


def test_episode_mean_admission_counts_rowless_filtered_in_b_and_trains_timeout_kl(tmp_path: Path) -> None:
    # Full AgentEpisodeRole admission with selection="all", rowless filtered episodes, and advantage=0 KL timeout.
    def _ms_attempt(name: str, group: str, plan: list[SegmentPlan], reward: float | None, exc: str | None = None):
        directory = str(write_episode(tmp_path / name, plan, session_id=name)) if plan else None
        status = "completed" if exc is None and reward is not None else "failed"
        return AttemptRecord(name, group, status, reward, directory, exception_type=exc)

    attempts = [
        _ms_attempt("a0", "A", MULTI_SEGMENT_PLANS[0], 1.0),  # 2 segments (8+2)
        _ms_attempt("a1", "A", MULTI_SEGMENT_PLANS[1], 0.0),  # 1 segment  (5)
        _ms_attempt("a2", "A", MULTI_SEGMENT_PLANS[2], 1.0, "AgentTimeoutError"),  # 3 segments (3+4+2), KL-only
        _ms_attempt("a3", "A", [], None, "SandboxApiException"),  # rowless env_setup_failed
        _ms_attempt("a4", "A", [], None, "VerifierTimeoutError"),  # rowless env_setup_failed
    ]
    role = AgentEpisodeRole(
        SamplingContract(temperature=1.0),
        64,
        len(attempts),
        selection="all",
        trajectory_filter=("timeout", "env_setup_failed"),
        score_timeouts=False,
        agent_timeout_policy="filter",
        correction=1,
    )
    verdicts = role.admit(attempts, 3)
    assert all(v.admitted for v in verdicts)
    assert [v.filtered for v in verdicts] == [None, None, "timeout", "env_setup_failed", "env_setup_failed"]
    rows = role.rows(attempts)
    assert len(rows) == 6  # 2 + 1 + 3 segments from the 3 active episodes
    assert sum(row.transitions[0].algo_extra[UPDATE_ROW_WEIGHT] for row in rows) == pytest.approx(5.0, rel=1e-6)
    timeout_rows = [row for row in rows if row.id.startswith("a2/")]
    assert len(timeout_rows) == 3 and all(row.transitions[0].advantage == 0.0 for row in timeout_rows)

    model, reference = ToyPolicy(), ToyPolicy(seed=1, scale=3.0)
    objective = make_recorded_objective(
        SimpleNamespace(
            **{
                **vars(EPISODE_MEAN_GSPO),
                "trajectory_filter": ["timeout", "env_setup_failed"],
                "score_timeouts": False,
                "agent_timeout_policy": "filter",
            }
        )
    )
    objective.reference_scorer.attach(reference)

    # All 3 timeout segments (advantage=0) contribute positive KL loss and nonzero gradients.
    timeout_loss = _window(objective, model, timeout_rows)
    timeout_grads = _grads(model, timeout_loss)
    assert float(timeout_loss) > 0.0
    assert any(torch.count_nonzero(g) for g in timeout_grads)

    # Full window matches independent Episode Mean reference with B = 5 (including both rowless filtered episodes).
    full_loss = _window(objective, model, rows)
    full_grads = _grads(model, full_loss)
    ref_loss = _episode_mean_reference(model, reference, rows, recorded_old=False, batch=5)
    ref_grads = _grads(model, ref_loss)
    assert float(full_loss) == pytest.approx(float(ref_loss), rel=1e-5)
    for ours, theirs in zip(full_grads, ref_grads, strict=True):
        torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-8)


def _agent_mean_dp_worker(
    rank: int, world_size: int, rendezvous_path: str, output_queue: object, rows_path: str, loss_type: str
) -> None:
    import traceback

    import torch.distributed as dist

    from cosmos_framework.posttrain.roles.trainer import LLMTrainer
    from cosmos_framework.posttrain.tests.helpers.distributed import init_gloo_process_group
    from cosmos_framework.posttrain.utils.report import merge_training_metric_window

    try:
        torch.set_num_threads(1)
        init_gloo_process_group(rank, world_size, rendezvous_path, timeout_seconds=120.0)
        rows = torch.load(rows_path, weights_only=False)
        # Uneven DP split of 6 rows across 2 ranks (plus an explicit probe on rank 1):
        # rank 0 runs 4 microbatches (rows 0, 1, 2, 3), rank 1 runs 2 rows (4, 5) + 2 empty probes [].
        per_rank = [
            [[rows[0]], [rows[1]], [rows[2]], [rows[3]]],
            [[rows[4]], [rows[5]], [], []],
        ]
        model, reference = ToyPolicy(), ToyPolicy(seed=1, scale=3.0)
        objective = make_recorded_objective(SimpleNamespace(**{**vars(EPISODE_MEAN_GSPO), "loss_type": loss_type}))
        objective.reference_scorer.attach(reference)
        # Capture pre-step normalized gradients cleanly via a zero-LR optimizer or step hook.
        captured_grads: list[torch.Tensor] = []

        class _CaptureOpt(torch.optim.SGD):
            def step(self, closure=None):  # type: ignore[override]
                captured_grads.extend(p.grad.detach().clone() for p in model.parameters())
                return super().step(closure)

        trainer = LLMTrainer(
            model,
            objective,
            _CaptureOpt(model.parameters(), lr=0.0),
            grad_accum=4,
            max_grad_norm=0.0,
        )
        trainer.set_accumulation_window(4)
        reports = [trainer.train(chunk) for chunk in per_rank[rank]]
        assert reports[-1]["optim/update_outcome"] == "applied"
        merged = merge_training_metric_window(
            reports,
            max_keys=frozenset(trainer.training_metric_max_keys()),
            weighted_mean_by=trainer.training_metric_weight_map(),
        )
        # Simulate FSDP gradient averaging across ranks on the accumulated/normalized gradients.
        avg_grads = []
        for g in captured_grads:
            reduced = g.clone()
            dist.all_reduce(reduced, op=dist.ReduceOp.AVG)
            avg_grads.append(reduced.tolist())
        output_queue.put((rank, {"loss": merged["train/loss"], "grads": avg_grads}))  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        output_queue.put((rank, {"worker_error": traceback.format_exc()}))  # type: ignore[attr-defined]
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("loss_type", ["seq-mean-token-mean", "token-mean"])
def test_agent_mean_uneven_dp_sharding_and_grad_accum(tmp_path: Path, loss_type: str) -> None:
    from cosmos_framework.posttrain.tests.helpers.distributed import run_spawned_ranks

    rows = _multi_segment_rows(tmp_path, MULTI_SEGMENT_PLANS, [1.5, -0.7, 0.0], update_episodes=5)
    rows_path = tmp_path / "dp_rows.pt"
    torch.save(rows, rows_path)
    results = run_spawned_ranks(
        _agent_mean_dp_worker,
        world_size=2,
        rendezvous_path=tmp_path / "rendezvous",
        args=(str(rows_path), loss_type),
        timeout_seconds=120.0,
        context=f"{loss_type} uneven DP",
    )
    model, reference = ToyPolicy(), ToyPolicy(seed=1, scale=3.0)
    if loss_type == "token-mean":
        # Sum each episode without rescaling, then divide once by all trained tokens across both ranks.
        tokens = sum(row.transitions[0].recorded.trained_tokens for row in rows)
        ref_loss = _episode_mean_reference(model, reference, rows, recorded_old=False, batch=tokens, fixed_divisor=1)
    else:
        ref_loss = _episode_mean_reference(model, reference, rows, recorded_old=False, batch=5)
    ref_grads = _grads(model, ref_loss)
    for rank in (0, 1):
        assert results[rank]["loss"] == pytest.approx(float(ref_loss), rel=1e-5)
        for dp_g, ref_g in zip(results[rank]["grads"], ref_grads, strict=True):
            torch.testing.assert_close(torch.tensor(dp_g), ref_g, rtol=1e-5, atol=1e-7)


def test_episode_mean_objective_identity_is_distinct_and_backward_compatible() -> None:
    base = {**vars(GSPO)}
    id_prompt_all = make_recorded_objective(
        SimpleNamespace(**{**base, "loss_type": "prompt-mean-token-mean", "trajectory_selection": "all"})
    ).identity
    id_prompt_longest = make_recorded_objective(
        SimpleNamespace(**{**base, "loss_type": "prompt-mean-token-mean", "trajectory_selection": "longest"})
    ).identity
    id_seq_longest = make_recorded_objective(
        SimpleNamespace(**{**base, "loss_type": "seq-mean-token-mean", "trajectory_selection": "longest"})
    ).identity
    id_seq_all = make_recorded_objective(
        SimpleNamespace(**{**base, "loss_type": "seq-mean-token-mean", "trajectory_selection": "all"})
    ).identity

    identities = [id_prompt_all, id_prompt_longest, id_seq_longest, id_seq_all]
    for i in range(len(identities)):
        for j in range(i + 1, len(identities)):
            assert identities[i] != identities[j]
    # Existing checkpoints keep their exact historical identity keys.
    assert "loss_type" not in id_prompt_all and "trajectory_selection" not in id_prompt_all
    assert id_seq_longest["loss_type"] == "seq-mean-token-mean"
    assert id_seq_longest["trajectory_selection"] == "longest"
    assert id_seq_all["loss_type"] == "seq-mean-token-mean"
    assert "trajectory_selection" not in id_seq_all


def test_episode_mean_framework_trainer_matches_posttrain_backend(tmp_path: Path) -> None:
    import copy

    from cosmos_framework.posttrain.integrations.framework_trainer.trainer import FrameworkTrainer
    from cosmos_framework.posttrain.roles.trainer.factory import causal_trainer_type

    rows = _multi_segment_rows(tmp_path, MULTI_SEGMENT_PLANS, [1.5, -0.7, 0.0], update_episodes=5)
    chunks = [[row] for row in rows] + [[]]  # 6 multi-segment rows + 1 probe

    def _build(backend: str):
        policy, reference = ToyPolicy(seed=0), ToyPolicy(seed=1, scale=3.0)
        obj = make_recorded_objective(EPISODE_MEAN_GSPO)
        obj.reference_scorer.attach(reference)
        opt = torch.optim.AdamW(policy.parameters(), lr=1e-2, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0 / (step + 1))
        return causal_trainer_type(backend)(
            policy, obj, opt, lr_scheduler=sched, grad_accum=len(chunks), max_grad_norm=1.0
        )

    baseline = _build("posttrain")
    candidate = _build("framework")
    assert isinstance(candidate, FrameworkTrainer)
    for window in range(2):
        baseline.set_accumulation_window(len(chunks))
        candidate.set_accumulation_window(len(chunks))
        for chunk in chunks:
            exp = baseline.train(copy.deepcopy(chunk))
            act = candidate.train(copy.deepcopy(chunk))
            assert act.keys() == exp.keys()
            for key, value in exp.items():
                if isinstance(value, str):
                    assert act[key] == value, key
                else:
                    torch.testing.assert_close(act[key], value, msg=f"{key} mismatch")
        torch.testing.assert_close(candidate._net().state_dict(), baseline._net().state_dict())
        torch.testing.assert_close(candidate.opt.state_dict(), baseline.opt.state_dict())
        assert candidate.iteration() == window + 1 == baseline.iteration()
    assert candidate.objective_identity == {**baseline.objective_identity, "trainer_backend": "framework-v1"}

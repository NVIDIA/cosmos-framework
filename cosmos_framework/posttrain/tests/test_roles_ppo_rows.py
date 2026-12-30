# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The public PPO roles over recorded rows: every rank holds the whole batch, forwards its planned share in the same
number of forwards as its peers, and trains on targets bound to the rows it predicted."""

from __future__ import annotations

import dataclasses
import json
import traceback
from pathlib import Path

import pytest
import torch

from cosmos_framework.posttrain.algorithm.ppo.batch import PPOUpdatePlan
from cosmos_framework.posttrain.algorithm.ppo.row_objective import PROMPT_MEAN
from cosmos_framework.posttrain.algorithm.ppo.rows import row_scores
from cosmos_framework.posttrain.model.value import DenseValueModel
from cosmos_framework.posttrain.roles.critic import PPOCriticRole
from cosmos_framework.posttrain.roles.env.agent_episodes import AttemptRecord
from cosmos_framework.posttrain.roles.trainer.ppo import PPOPolicyTrainer
from cosmos_framework.posttrain.roles.trainer.ppo_runtime import run_ppo_batch_update
from cosmos_framework.posttrain.tests.helpers.distributed import init_gloo_process_group, run_spawned_ranks
from cosmos_framework.posttrain.tests.helpers.ppo_rows import (
    ToyCriticBase,
    ToyPolicy,
    chain_plans,
    rows_of,
    write_tasks,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# Three prompts of two episodes, recorded in 9 rows.
LAYOUT = {
    "A": [(chain_plans(True), 1.0), (chain_plans(False), 0.0)],
    "B": [(chain_plans(False), 0.0), (chain_plans(False), 1.0)],
    "C": [(chain_plans(True), 1.0), (chain_plans(True), 1.0)],
}
PLAN = PPOUpdatePlan(epochs=1, num_minibatches=2, microbatch_size=1, seed=5)


def _roles() -> tuple[PPOCriticRole, PPOPolicyTrainer]:
    critic_model = DenseValueModel(ToyCriticBase())
    critic = PPOCriticRole(
        critic_model,
        torch.optim.SGD(critic_model.parameters(), lr=0.01),
        recorded_rows=True,
        loss_reduction=PROMPT_MEAN,
    )
    policy_model = ToyPolicy()
    policy = PPOPolicyTrainer(
        policy_model,
        torch.optim.SGD(policy_model.parameters(), lr=0.01),
        gamma=1.0,
        gae_lambda=1.0,
        reference_kl_coef=0.0,
        recorded_rows=True,
        loss_reduction=PROMPT_MEAN,
        old_logprob_source="bypass",  # the recorded behavior logprobs are pi_old
    )
    return critic, policy


def test_the_agent_profile_hands_every_rank_the_whole_row_batch() -> None:
    pytest.importorskip("ray")
    from cosmos_framework.posttrain.workers.grid import GridBackend
    from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle, Dispatched

    backend = GridBackend({(0, 0): ("sid0", object())}, shape=(1, 1))

    def handle(shape: tuple[int, int]) -> CollectiveHandle:
        return CollectiveHandle({(0, k): f"ref_0_{k}" for k in range(shape[1])}, shape, getter=lambda ref: ref)

    edges = [
        ("critic", "predict", (1, 1)),  # the Env cell's rows
        ("critic", "score_values", (1, 1)),
        ("reference", "score", (1, 1)),
        ("critic", "predict", (1, 4)),  # the reference's rank shares
        ("trainer", "prepare_batch", (1, 4)),  # the critic's rank shares
        ("critic", "install_targets", (1, 4)),  # the policy's rank shares
    ]
    for kind, method, producer in edges:
        for rank in range(4):
            args, _kwargs = backend._actor_args(
                0, rank, (1, 4), (handle(producer),), {}, kind=kind, method=method, dispatch_profile="agent_ppo"
            )
            (dispatched,) = args
            assert isinstance(dispatched, Dispatched) and dispatched.select is None, (kind, method)
            assert dispatched.refs == [f"ref_0_{k}" for k in range(producer[1])], (kind, method)
            assert dispatched.readers == 4


def test_rows_flow_through_the_public_roles_without_a_reference(tmp_path: Path) -> None:
    rows = rows_of(write_tasks(tmp_path, LAYOUT))
    critic, policy = _roles()
    valued = critic.predict(rows)
    assert sorted(t.id for t in valued) == sorted(t.id for t in rows)
    targets = policy.prepare_batch(list(valued))
    receipt = policy.prepared_batch_receipt()
    assert "batch/reference_kl_mean" not in receipt.batch_metrics and receipt.batch_metrics["batch/episodes"] == 6
    installed = critic.install_targets(list(targets))
    assert (installed.batch_id, installed.target_digests) == (receipt.batch_id, receipt.target_digests)
    # The validation path scores without touching the training cache, as often as asked.
    cached = critic._ppo_cache.digest_map(receipt.batch_id)
    first, second = critic.score_values(rows), critic.score_values(rows)
    assert [row_scores(t)[1] for t in first] == [row_scores(t)[1] for t in second]
    assert [row_scores(t)[1] for t in first] == [row_scores(t)[1] for t in valued]
    assert critic._ppo_cache.digest_map(receipt.batch_id) == cached
    critic_update = critic.train_batch(receipt.batch_id, PLAN)
    policy_update = policy.train_batch(receipt.batch_id, PLAN)
    # One optimizer step per minibatch; the publication clock is the controller's to move.
    assert (critic_update.optimizer_steps, critic.optimizer_step) == (2, 2)
    assert (policy_update.optimizer_steps, policy.optimizer_step, policy.policy_version) == (2, 2, 0)
    policy.clear_batch(receipt.batch_id)
    critic.clear_batch(receipt.batch_id)


def test_targets_for_other_rows_than_the_critic_predicted_are_refused(tmp_path: Path) -> None:
    rows = rows_of(write_tasks(tmp_path, LAYOUT))
    critic, policy = _roles()
    targets = policy.prepare_batch(list(critic.predict(rows)))
    # Targets of a subset name another batch than the one the critic holds.
    with pytest.raises(RuntimeError, match="stale batch"):
        critic.install_targets(list(targets)[:-1])


def test_a_cache_without_the_whole_batch_is_refused_before_any_step(tmp_path: Path) -> None:
    rows = rows_of(write_tasks(tmp_path, LAYOUT))
    ids = [row.id for row in rows]
    steps: list[int] = []
    with pytest.raises(RuntimeError, match="does not hold the whole recorded-row batch"):
        run_ppo_batch_update(
            role="critic",
            batch_id="b",
            plan=PLAN,
            global_episode_ids=ids,
            cached_episode_ids=ids[:-1],
            parallel_dims=None,
            optimizer_step=lambda: 0,
            update=lambda micro: steps.append(1) or {},
            rows=rows[:-1],
        )
    assert steps == []


@pytest.mark.parametrize("head", ["frozen", "trainable"])
def test_a_trained_critic_restores_from_its_checkpoint(tmp_path: Path, head: str) -> None:
    from cosmos_framework.posttrain.schema.checkpoint import FULL_CHECKPOINT_COMPONENTS

    rows = rows_of(write_tasks(tmp_path / "rows", LAYOUT))

    def critic() -> PPOCriticRole:
        model = DenseValueModel(ToyCriticBase())
        if head == "trainable":  # reverse control: the unused language head left in the optimizer
            model.base_model.head.requires_grad_(True)
        role = PPOCriticRole(
            model,
            torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3),
            recorded_rows=True,
            loss_reduction=PROMPT_MEAN,
        )
        role.checkpoint_format = "dcp"
        return role

    trained, policy = critic(), _roles()[1]
    targets = policy.prepare_batch(list(trained.predict(rows)))
    trained.install_targets(list(targets))
    trained.train_batch(policy.prepared_batch_receipt().batch_id, PLAN)
    trained.save(str(tmp_path / "ckpt"), publish=False, update_latest=False, components=FULL_CHECKPOINT_COMPONENTS)
    restored = critic()
    if head == "trainable":
        # A trained optimizer holds no state for a parameter that never had a gradient; the restore
        # target, shaped from every trainable parameter, then names keys the checkpoint lacks.
        from torch.distributed.checkpoint.api import CheckpointException

        with pytest.raises(CheckpointException, match="Missing key in checkpoint state_dict: state.base_model.head"):
            restored.load(str(tmp_path / "ckpt"))
        return
    assert not restored.model.base_model.head.weight.requires_grad
    assert restored.load(str(tmp_path / "ckpt")) == trained.optimizer_step == 2


@pytest.mark.parametrize("temperature", [0.7, 1.0, 1.3])
def test_the_actor_and_reference_score_train_and_resume_at_the_sampling_temperature(
    tmp_path: Path, temperature: float
) -> None:
    """Rows sampled at T carry the actor's own processed logprobs: its recomputed π_old shows no gap to them, the
    reference scores at T, the critic is untouched by T, and a saved actor resumes into the uninterrupted update."""
    from cosmos_framework.posttrain.data.packer.agent_episode import load_segment
    from cosmos_framework.posttrain.roles.reference.ppo import PPOReferenceRole
    from cosmos_framework.posttrain.schema.checkpoint import FULL_CHECKPOINT_COMPONENTS
    from cosmos_framework.posttrain.tests.helpers.agent_episode_trace import TRAIN_SAMPLING, record_policy_logprobs

    def sampled(name: str, layout: dict) -> list:
        attempts = write_tasks(tmp_path / name, layout, sampling={**TRAIN_SAMPLING, "temperature": temperature})
        for attempt in attempts:
            record_policy_logprobs(Path(attempt.directory), ToyPolicy().full_logits, temperature)
        return rows_of(attempts, temperature=temperature)

    reference_model = ToyPolicy(seed=7)
    reference_role = PPOReferenceRole(reference_model, top_k=4, recorded_rows=True, temperature=temperature)
    referenced = reference_role.score(sampled("rows", LAYOUT))
    for trajectory in referenced:
        row, _critic, reference, _targets = row_scores(trajectory)
        sequence = load_segment(row.recording)
        logp = torch.log_softmax(reference_model.full_logits(sequence.token_ids) / temperature, dim=-1)  # [L,V]
        positions = torch.tensor(row.positions)  # [N]
        expected = logp[positions - 1, sequence.token_ids[positions]]  # [N]
        assert reference.action_logprobs == pytest.approx(expected.tolist(), abs=1e-6)

    critic, _ = _roles()
    valued = list(critic.predict(list(referenced)))
    untempered = rows_of(write_tasks(tmp_path / "untempered", LAYOUT))
    assert sorted(row_scores(t)[1].values for t in valued) == sorted(
        row_scores(t)[1].values for t in critic.score_values(untempered)
    )

    def actor(model: ToyPolicy) -> PPOPolicyTrainer:
        role = PPOPolicyTrainer(
            model,
            torch.optim.AdamW(model.parameters(), lr=0.01),
            temperature=temperature,
            gamma=1.0,
            gae_lambda=1.0,
            reference_kl_coef=0.05,
            recorded_rows=True,
            loss_reduction=PROMPT_MEAN,
            old_logprob_source="recompute",
        )
        role.checkpoint_format = "dcp"
        return role

    trained = actor(ToyPolicy())
    assert trained.objective.identity["temperature"] == temperature
    trained.prepare_batch(valued)
    first = trained.train_batch(trained.prepared_batch_receipt().batch_id, PLAN)
    assert first.metrics["train/old_logprob_gap_mean"] < 1e-6
    trained.clear_batch(first.batch_id)
    trained.save(str(tmp_path / "ckpt"), publish=False, update_latest=False, components=FULL_CHECKPOINT_COMPONENTS)
    blank = ToyPolicy()
    with torch.no_grad():
        for parameter in blank.parameters():
            parameter.zero_()
    restored = actor(blank)
    assert restored.load(str(tmp_path / "ckpt")) == trained.optimizer_step == 2
    # The next batch: other rewards, the same sampling.
    flipped = {task: [(plans, 1.0 - reward) for plans, reward in members] for task, members in LAYOUT.items()}
    following = list(_roles()[0].predict(list(reference_role.score(sampled("next", flipped)))))
    for role in (restored, trained):
        role.prepare_batch(following)
        update = role.train_batch(role.prepared_batch_receipt().batch_id, PLAN)
        role.clear_batch(update.batch_id)
    assert restored.optimizer_step == trained.optimizer_step == 4
    torch.testing.assert_close(restored.model.state_dict(), trained.model.state_dict())
    torch.testing.assert_close(restored.opt.state_dict(), trained.opt.state_dict())


def _rank_worker(rank: int, world: int, rendezvous: str, queue, root: str) -> None:
    import torch.distributed as dist

    try:
        init_gloo_process_group(rank, world, rendezvous, timeout_seconds=120)
        attempts = [AttemptRecord(**item) for item in json.loads((Path(root) / "attempts.json").read_text())]
        rows = rows_of(attempts)
        critic, policy = _roles()
        base = critic.model.base_model
        valued = critic.predict(rows)  # this rank's share of the old values
        predicted = len(base.calls)
        # The ranks' shares concatenate into the whole batch on every rank (the agent_ppo edge).
        shares: list = [None] * world
        dist.all_gather_object(shares, list(valued))
        whole = [trajectory for share in shares for trajectory in share]
        targets = policy.prepare_batch(whole)
        receipt = policy.prepared_batch_receipt()
        target_shares: list = [None] * world
        dist.all_gather_object(target_shares, list(targets))
        critic.install_targets([trajectory for share in target_shares for trajectory in share])
        critic_update = critic.train_batch(receipt.batch_id, PLAN)
        policy_update = policy.train_batch(receipt.batch_id, PLAN)
        queue.put(
            (
                rank,
                {
                    "share": sorted(t.id for t in valued),
                    "values": {t.id: row_scores(t)[1].values for t in valued},
                    "predict_forwards": predicted,
                    "targets": sorted(t.id for t in targets),
                    "steps": (critic_update.optimizer_steps, policy_update.optimizer_steps),
                    "counters": (critic.optimizer_step, policy.optimizer_step),
                },
            )
        )
    except BaseException:
        queue.put((rank, {"worker_error": traceback.format_exc()}))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_two_ranks_share_the_rows_in_equal_forwards(tmp_path: Path) -> None:
    attempts = write_tasks(tmp_path, LAYOUT)
    (tmp_path / "attempts.json").write_text(json.dumps([dataclasses.asdict(attempt) for attempt in attempts]))
    rows = rows_of(attempts)
    single, _policy = _roles()
    expected = {t.id: row_scores(t)[1].values for t in single.predict(rows)}
    results = run_spawned_ranks(
        _rank_worker, world_size=2, rendezvous_path=tmp_path / "rendezvous", args=(str(tmp_path),), timeout_seconds=180
    )
    shares = [results[rank]["share"] for rank in (0, 1)]
    # Each row predicted once, by one rank; 9 rows give shares of 5 and 4, the short rank adding a probe.
    assert sorted(shares[0] + shares[1]) == sorted(expected) and not set(shares[0]) & set(shares[1])
    assert sorted(map(len, shares)) == [4, 5]
    assert results[0]["predict_forwards"] == results[1]["predict_forwards"] == 5
    for rank in (0, 1):
        for row_id, values in results[rank]["values"].items():
            assert values == pytest.approx(expected[row_id], abs=1e-6)
        assert results[rank]["steps"] == (2, 2) and results[rank]["counters"] == (2, 2)
    # The policy's target shares partition the batch the same way.
    assert sorted(results[0]["targets"] + results[1]["targets"]) == sorted(expected)

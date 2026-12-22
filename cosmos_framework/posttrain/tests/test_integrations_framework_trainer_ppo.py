# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The PPO policy and critic roles run their update windows identically on both trainer backends.

`roles/trainer/factory.py::ppo_role_type` binds the engine-agnostic role lifecycles to the posttrain
``LLMTrainer`` or the framework ``Trainer``; the controller-facing receipts, model, optimizer and scheduler
state after one complete update window must not depend on that choice, and the PPO loop must run end to end
(two iterations, a checkpoint) on the framework backend.
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.posttrain.algorithm.ppo.batch import PPOUpdatePlan
from cosmos_framework.posttrain.algorithm.ppo.records import PPORoleUpdateReceipt
from cosmos_framework.posttrain.algorithm.ppo.views import (
    CriticScore,
    PPOEpisode,
    ReferenceScore,
    attach_critic_score,
    attach_reference_score,
    episode_to_trajectory,
)
from cosmos_framework.posttrain.config.rl import PPOConfig
from cosmos_framework.posttrain.integrations.framework_trainer.ppo import (
    FrameworkPPOCriticRole,
    FrameworkPPOPolicyTrainer,
)
from cosmos_framework.posttrain.integrations.framework_trainer.trainer import FrameworkTrainer
from cosmos_framework.posttrain.model.value import DenseValueModel
from cosmos_framework.posttrain.roles.critic.ppo import PPOCriticRole
from cosmos_framework.posttrain.roles.trainer.factory import ppo_role_type
from cosmos_framework.posttrain.roles.trainer.joint_ppo import JointPPOTrainer
from cosmos_framework.posttrain.roles.trainer.llm import CausalPolicyTrainer, LLMTrainer
from cosmos_framework.posttrain.roles.trainer.ppo import PPOPolicyTrainer
from cosmos_framework.posttrain.roles.trainer.ppo_runtime import PPOTrainableRole
from cosmos_framework.posttrain.schema import ObsBundle, Trajectory

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# One global minibatch of single-episode micro-batches: one accumulation window, one optimizer step.
PLAN = PPOUpdatePlan(epochs=1, num_minibatches=1, microbatch_size=1, seed=5)


class _ToyLM(torch.nn.Module):
    def __init__(self, hidden_size: int = 8, vocabulary_size: int = 9) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embedding = torch.nn.Embedding(vocabulary_size, hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocabulary_size, bias=False)

    # The HF accessors `DenseValueModel` uses to freeze the untied language head: the critic never grads it, and
    # an optimizer-state DCP restore shapes its target from every trainable parameter.
    def get_input_embeddings(self) -> torch.nn.Module:
        return self.embedding

    def get_output_embeddings(self) -> torch.nn.Module:
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,  # [B,L]
        *,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        use_cache: bool = True,
        **_: object,
    ) -> SimpleNamespace:
        del return_dict
        assert not use_cache
        hidden = self.embedding(input_ids)  # [B,L,H]
        logits = self.lm_head(hidden)  # [B,L,V]
        return SimpleNamespace(logits=logits, hidden_states=(hidden,) if output_hidden_states else None)


def _episode(episode_id: str, policy_version: int = 0, *, terminal_reward: float = 1.0) -> PPOEpisode:
    return PPOEpisode(
        episode_id=episode_id,
        policy_version=policy_version,
        rendered_prompt="1 + 1 =",
        prompt_token_ids=(5, 6, 7),
        action_token_ids=(2, 3),
        action_mask=(True, True),
        terminated=True,
        truncated=False,
        old_logprobs=(-1.25, -0.75),
        terminal_reward=terminal_reward,
        process_rewards=(0.1, 0.2),
    )


def _trajectory(episode: PPOEpisode) -> Trajectory:
    inputs = {"input_ids": torch.tensor([episode.prompt_token_ids + episode.action_token_ids], dtype=torch.long)}
    return episode_to_trajectory(
        episode,
        observation=ObsBundle(
            representations={"prompt": episode.rendered_prompt, "reference": 2}, id=episode.episode_id
        ),
        processor_inputs_by_role=dict.fromkeys(("policy", "reference", "critic"), inputs),
        completion_text="2",
    )


def _reference_scored(episode: PPOEpisode) -> Trajectory:
    reference = ReferenceScore(
        episode_id=episode.episode_id,
        policy_version=episode.policy_version,
        rendered_prompt=episode.rendered_prompt,
        prompt_token_ids=episode.prompt_token_ids,
        action_token_ids=episode.action_token_ids,
        action_mask=episode.action_mask,
        media=episode.media,
        action_logprobs=(-1.0, -0.5),
        support_token_ids=((0, 1), (1, 2)),
        support_probabilities=((0.2, 0.3), (0.1, 0.6)),
        residual_probabilities=(0.5, 0.3),
    )
    return attach_reference_score(_trajectory(episode), reference)


def _fully_scored(episode: PPOEpisode) -> Trajectory:
    critic = CriticScore(
        episode_id=episode.episode_id,
        policy_version=episode.policy_version,
        rendered_prompt=episode.rendered_prompt,
        prompt_token_ids=episode.prompt_token_ids,
        action_token_ids=episode.action_token_ids,
        action_mask=episode.action_mask,
        media=episode.media,
        values=(0.4, 0.5, 0.6),
    )
    return attach_critic_score(_reference_scored(episode), critic)


def _batch(scored: Any, prefix: str = "episode") -> list[Trajectory]:
    return [scored(_episode(f"{prefix}-{index}", terminal_reward=float(index + 1))) for index in range(4)]


def _optimizer(model: torch.nn.Module) -> tuple[torch.optim.Optimizer, Any]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03)
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 / (step + 1))


def _equal_state(actual: CausalPolicyTrainer, expected: CausalPolicyTrainer, steps: int = 1) -> None:
    """Model, optimizer and scheduler state equal bitwise (no tolerance: the engines run the same ops in order)."""
    torch.testing.assert_close(actual._net().state_dict(), expected._net().state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(actual.opt.state_dict(), expected.opt.state_dict(), rtol=0, atol=0)
    assert actual.optimizer_step == expected.optimizer_step == steps
    assert actual.lr_scheduler.state_dict() == expected.lr_scheduler.state_dict()


def _equal_receipts(actual: PPORoleUpdateReceipt, expected: PPORoleUpdateReceipt) -> None:
    assert (actual.role, actual.batch_id, actual.optimizer_steps, actual.optimizer_step) == (
        expected.role,
        expected.batch_id,
        expected.optimizer_steps,
        expected.optimizer_step,
    )
    assert actual.metrics.keys() == expected.metrics.keys()
    for key, value in expected.metrics.items():
        torch.testing.assert_close(actual.metrics[key], value, rtol=0, atol=0, msg=key)


def _policy_window(backend: str, model: torch.nn.Module) -> tuple[Any, PPORoleUpdateReceipt]:
    optimizer, scheduler = _optimizer(model)
    policy = ppo_role_type(backend, "policy")(
        model, optimizer, scheduler=scheduler, max_grad_norm=0.7, old_logprob_source="bypass"
    )
    policy.prepare_batch(_batch(_fully_scored))
    receipt = policy.prepared_batch_receipt()
    return policy, policy.train_batch(receipt.batch_id, PLAN)


def test_policy_update_window_matches_existing_engine() -> None:
    torch.manual_seed(7)
    model = _ToyLM()
    baseline, expected = _policy_window("posttrain", copy.deepcopy(model))
    candidate, actual = _policy_window("framework", model)
    assert isinstance(baseline, PPOPolicyTrainer) and isinstance(candidate, FrameworkPPOPolicyTrainer)
    assert expected.optimizer_steps == 1 and "policy_grad_norm" in expected.metrics
    _equal_receipts(actual, expected)
    _equal_state(candidate, baseline)
    # The embedded session's own update clock stays in lockstep with the role's durable counter.
    assert candidate.execution.optimizer_steps == candidate.optimizer_step
    assert candidate.objective_identity["trainer_backend"] == "framework-v1"
    assert "trainer_backend" not in baseline.objective_identity


def _critic_window(backend: str, model: torch.nn.Module, policy_model: torch.nn.Module) -> tuple[Any, Any]:
    optimizer, scheduler = _optimizer(model)
    critic = ppo_role_type(backend, "critic")(model, optimizer, scheduler=scheduler, max_grad_norm=0.7)
    valued = list(critic.predict(_batch(_reference_scored)))
    # The same frozen policy turns both critics' (identical) predictions into targets.
    policy = PPOPolicyTrainer(
        policy_model, torch.optim.SGD(policy_model.parameters(), lr=0.0), old_logprob_source="bypass"
    )
    receipt = critic.install_targets(list(policy.prepare_batch(valued)))
    return critic, critic.train_batch(receipt.batch_id, PLAN)


def test_critic_update_window_matches_existing_engine() -> None:
    torch.manual_seed(11)
    policy_model = _ToyLM()
    model = DenseValueModel(_ToyLM())
    baseline, expected = _critic_window("posttrain", copy.deepcopy(model), copy.deepcopy(policy_model))
    candidate, actual = _critic_window("framework", model, policy_model)
    assert isinstance(baseline, PPOCriticRole) and isinstance(candidate, FrameworkPPOCriticRole)
    assert expected.optimizer_steps == 1 and "critic_grad_norm" in expected.metrics
    _equal_receipts(actual, expected)
    _equal_state(candidate, baseline)


class _SharedModelRollout:
    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.version = -1
        self.pending_version: int | None = None

    def generate(self, prompts: list[ObsBundle], *, policy_version: int) -> list[Trajectory]:
        assert policy_version == self.version
        return [_trajectory(_episode(prompt.id, policy_version)) for prompt in prompts]

    def prepare_weight_version(self, version: int, producer_identity: str | None) -> None:
        from cosmos_framework.posttrain.comm.weight_transfer import shared_model_identity

        assert producer_identity == shared_model_identity(self.model)
        self.pending_version = version

    def commit_weight_version(self, version: int) -> None:
        assert version == self.pending_version
        self.version = version
        self.pending_version = None


def _async_framework_manager(tmp_path: Path) -> Any:
    """A role's checkpoint manager on the framework store in its asynchronous mode (the posttrain default
    `save_async=True` with `rl.trainer_backend=framework`): `save` returns with the shards in a background writer and
    the control tail deferred until the manager's `commit_pending`."""
    from cosmos_framework.posttrain.checkpoint.manager import CheckpointManager
    from cosmos_framework.posttrain.checkpoint.store_framework import FrameworkCheckpointStore
    from cosmos_framework.posttrain.tests.helpers.background_checkpointer import BackgroundCheckpointer

    store = FrameworkCheckpointStore(save_async=True, checkpointer=BackgroundCheckpointer(tmp_path))
    assert store.async_enabled and store.may_defer_writes
    return CheckpointManager(checkpoint_format="dcp", checkpoint_store=store, keep_optim_last=0, keep_model_last=0)


@pytest.mark.parametrize("store", ["synchronous-consolidated", "framework-async-dcp"])
def test_ppo_loop_runs_two_updates_on_the_framework_backend(store: str, tmp_path: Path) -> None:
    """The public PPO loop crosses every role with framework-backed policy and critic and commits a checkpoint.

    With the framework store in its asynchronous mode (the default route when only `rl.trainer_backend=framework`
    is selected: `PPOConfig` defaults to DCP, `save_every=1` and `save_async=True`), each role's `save` returns with
    its control tail deferred; the multi-role coordinator must have every role commit it inside its I/O window before
    it verifies the boundary and publishes `_SUCCESS`, or the boundary is torn down as incomplete.
    """
    from cosmos_framework.posttrain.control import ExperienceBuffer
    from cosmos_framework.posttrain.entrypoints.ppo import build_reward, loop
    from cosmos_framework.posttrain.roles.env import DatasetEnv, DeterministicArithmeticDataset
    from cosmos_framework.posttrain.roles.reference import PPOReferenceRole

    asynchronous = store == "framework-async-dcp"
    torch.manual_seed(19)
    policy_model = _ToyLM()
    critic_model = DenseValueModel(_ToyLM())
    config = PPOConfig(
        trainer_backend="framework",
        max_steps=2,
        save_every=1,
        resume="off",
        checkpoint_format="dcp" if asynchronous else "consolidated",
        save_async=asynchronous,
        prompts_per_iteration=2,
        ppo_epochs=1,
        num_minibatches=1,
        microbatch_size=1,
        old_logprob_source="bypass",
    )
    managers = {"checkpoint_manager": _async_framework_manager(tmp_path)} if asynchronous else {}
    rollout = _SharedModelRollout(policy_model)
    policy = ppo_role_type(config.trainer_backend, "policy")(
        policy_model,
        torch.optim.SGD(policy_model.parameters(), lr=0.01),
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        reference_kl_coef=config.reference_kl_coef,
        old_logprob_source=config.old_logprob_source,
        **managers,
    )
    critic_managers = {"checkpoint_manager": _async_framework_manager(tmp_path)} if asynchronous else {}
    critic = ppo_role_type(config.trainer_backend, "critic")(
        critic_model, torch.optim.SGD(critic_model.parameters(), lr=0.01), **critic_managers
    )
    assert isinstance(policy, FrameworkTrainer) and isinstance(critic, FrameworkTrainer)
    units = {
        "data": DatasetEnv(DeterministicArithmeticDataset(seed=4, length=4, max_operand=2), repeat=True),
        "rollout": rollout,
        "rm": build_reward(config),
        "replay": ExperienceBuffer(exact_batch_size=config.prompts_per_iteration),
        "reference": PPOReferenceRole(copy.deepcopy(policy_model), top_k=4),
        "critic": critic,
        "policy": policy,
    }

    summary = loop(units, SimpleNamespace(rl=config, job=SimpleNamespace(wandb_mode="disabled")), str(tmp_path))

    assert summary["policy_version"] == policy.policy_version == rollout.version == 2
    assert policy.optimizer_step == critic.optimizer_step == 2
    assert policy.execution.optimizer_steps == critic.execution.optimizer_steps == 2
    assert (tmp_path / "checkpoints/iter_000002/_SUCCESS").is_file()
    assert (tmp_path / "checkpoints/iter_000002/policy/data.pt").is_file()


def _role(backend: str, role: str, model: torch.nn.Module) -> Any:
    """A PPO role of ``backend`` with a DCP checkpoint manager (the roles' own `save`/`load` path)."""
    from cosmos_framework.posttrain.checkpoint.manager import CheckpointManager

    optimizer, scheduler = _optimizer(model)
    manager = CheckpointManager(checkpoint_format="dcp", keep_optim_last=0, keep_model_last=0)
    if role == "policy":
        return ppo_role_type(backend, "policy")(
            model,
            optimizer,
            scheduler=scheduler,
            max_grad_norm=0.7,
            old_logprob_source="bypass",
            checkpoint_manager=manager,
        )
    return ppo_role_type(backend, "critic")(
        model, optimizer, scheduler=scheduler, max_grad_norm=0.7, checkpoint_manager=manager
    )


def _update_once(role: str, trainer: Any, batch: str, plan: PPOUpdatePlan = PLAN) -> PPORoleUpdateReceipt:
    """One complete update window of the role over the input batch ``batch`` (its episode-id prefix).

    A role's cache refuses to re-install a batch it already completed, so consecutive updates name distinct
    batches; every role of one test still consumes the same batches in the same order. The critic's targets come
    from a policy built here, so the caller seeds torch before each call to give every role the same targets.
    """
    if role == "policy":
        trainer.prepare_batch(_batch(_fully_scored, batch))
        batch_id = trainer.prepared_batch_receipt().batch_id
    else:
        valued = list(trainer.predict(_batch(_reference_scored, batch)))
        policy_model = _ToyLM()
        policy = PPOPolicyTrainer(
            policy_model, torch.optim.SGD(policy_model.parameters(), lr=0.0), old_logprob_source="bypass"
        )
        batch_id = trainer.install_targets(list(policy.prepare_batch(valued))).batch_id
    receipt = trainer.train_batch(batch_id, plan)
    trainer.clear_batch(batch_id)
    return receipt


def _fresh_model(role: str) -> torch.nn.Module:
    torch.manual_seed(23)
    return _ToyLM() if role == "policy" else DenseValueModel(_ToyLM())


# Several optimizer steps per update (epochs x minibatches) and a window that changes size between updates:
# 2 x 2 over four episodes (two episodes per minibatch), then 3 x 4 (one episode per minibatch).
UNEVEN_PLANS = (
    PPOUpdatePlan(epochs=2, num_minibatches=2, microbatch_size=1, seed=5),
    PPOUpdatePlan(epochs=3, num_minibatches=4, microbatch_size=1, seed=9),
)


@pytest.mark.parametrize("role", ["policy", "critic"])
def test_ppo_role_multi_step_uneven_windows_match_the_existing_engine(role: str) -> None:
    """Multi-step updates with a resized window run identically on both engines.

    One optimizer step per update (`PLAN`) cannot tell an optimizer-step scheduler clock from a per-batch one and
    never resizes the embedded session's accumulation window; two consecutive updates with 4 and then 12 optimizer
    steps do both. Receipts, model, optimizer and scheduler state stay bitwise equal, and the framework session's
    own step clock stays in lockstep with the role's durable counter.
    """
    baseline = _role("posttrain", role, _fresh_model(role))
    candidate = _role("framework", role, _fresh_model(role))
    steps = 0
    for index, plan in enumerate(UNEVEN_PLANS):
        torch.manual_seed(100 + index)
        expected = _update_once(role, baseline, f"window-{index}", plan)
        torch.manual_seed(100 + index)
        actual = _update_once(role, candidate, f"window-{index}", plan)
        steps += plan.epochs * plan.num_minibatches
        assert expected.optimizer_steps == plan.epochs * plan.num_minibatches
        _equal_receipts(actual, expected)
        _equal_state(candidate, baseline, steps=steps)
        assert candidate.execution.optimizer_steps == candidate.optimizer_step == steps


@pytest.mark.parametrize("backend", ["posttrain", "framework"])
@pytest.mark.parametrize("role", ["policy", "critic"])
def test_ppo_role_resume_matches_an_uninterrupted_run_on_each_backend(role: str, backend: str, tmp_path: Path) -> None:
    """Save after one update, load into a fresh role of the same backend, update again: the resumed role's receipt
    and model/optimizer/scheduler state equal the uninterrupted two-update run bitwise. The checkpoint names its
    engine (`trainer_backend=framework-v1`), so the other backend refuses it before touching any state."""
    uninterrupted = _role(backend, role, _fresh_model(role))
    saved = _role(backend, role, _fresh_model(role))
    _equal_receipts(_update_once(role, saved, "first"), _update_once(role, uninterrupted, "first"))
    checkpoint = tmp_path / "checkpoints" / "iter_000001" / role
    saved.save(str(checkpoint))

    resumed = _role(backend, role, _fresh_model(role))
    assert resumed.load(str(checkpoint)) == 1
    _equal_state(resumed, saved)
    second_resumed = _update_once(role, resumed, "second")
    second_uninterrupted = _update_once(role, uninterrupted, "second")
    _equal_receipts(second_resumed, second_uninterrupted)
    assert second_resumed.optimizer_step == 2
    _equal_state(resumed, uninterrupted, steps=2)
    if backend == "framework":
        assert resumed.execution.optimizer_steps == resumed.optimizer_step

    other = _role("framework" if backend == "posttrain" else "posttrain", role, _fresh_model(role))
    before = copy.deepcopy(other._net().state_dict())
    with pytest.raises(RuntimeError, match="objective exact-resume identity differs"):
        other.load(str(checkpoint))
    torch.testing.assert_close(other._net().state_dict(), before, rtol=0, atol=0)
    assert other.optimizer_step == 0


def test_ppo_config_accepts_the_framework_backend_and_the_factory_binds_each_role() -> None:
    assert PPOConfig(trainer_backend="framework").trainer_backend == "framework"
    assert PPOConfig().trainer_backend == "posttrain"
    with pytest.raises(ValueError, match="trainer_backend"):
        PPOConfig(trainer_backend="other")
    assert ppo_role_type("posttrain", "policy") is PPOPolicyTrainer
    assert ppo_role_type("posttrain", "critic") is PPOCriticRole
    assert ppo_role_type("framework", "policy") is FrameworkPPOPolicyTrainer
    assert ppo_role_type("framework", "critic") is FrameworkPPOCriticRole
    with pytest.raises(ValueError, match="trainer backend"):
        ppo_role_type("other", "policy")
    with pytest.raises(ValueError, match="trainable role"):
        ppo_role_type("framework", "joint")  # type: ignore[arg-type]
    # The posttrain bindings keep their engine; the hook mixin precedes the engine in every MRO.
    for role_type, engine in (
        (PPOPolicyTrainer, LLMTrainer),
        (PPOCriticRole, LLMTrainer),
        (JointPPOTrainer, LLMTrainer),
        (FrameworkPPOPolicyTrainer, FrameworkTrainer),
        (FrameworkPPOCriticRole, FrameworkTrainer),
    ):
        mro = role_type.__mro__
        assert issubclass(role_type, engine)
        assert mro.index(PPOTrainableRole) < mro.index(engine)

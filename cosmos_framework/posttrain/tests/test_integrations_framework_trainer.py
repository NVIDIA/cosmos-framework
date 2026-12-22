# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The framework engine runs existing SFT/agent-GRPO objectives and durable role state."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.trainer.trainer import Trainer
from cosmos_framework.posttrain.algorithm.agent_grpo import make_recorded_objective
from cosmos_framework.posttrain.algorithm.primitives.objective import Objective
from cosmos_framework.posttrain.algorithm.sft import make_objective as sft_objective
from cosmos_framework.posttrain.checkpoint.manager import CheckpointManager
from cosmos_framework.posttrain.config.model import HFModelConfig
from cosmos_framework.posttrain.config.rl import GRPOConfig, PPOConfig
from cosmos_framework.posttrain.config.sft import SFTConfig
from cosmos_framework.posttrain.control.continuation import preflight_resume_identity
from cosmos_framework.posttrain.data.packer.agent_episode import load_segment
from cosmos_framework.posttrain.integrations.framework_trainer.trainer import FrameworkTrainer, input_imbalance
from cosmos_framework.posttrain.roles.trainer.base import PartialUpdateError
from cosmos_framework.posttrain.roles.trainer.factory import causal_trainer_type
from cosmos_framework.posttrain.roles.trainer.llm import CausalPolicyTrainer
from cosmos_framework.posttrain.tests.helpers.agent_grpo import ToyPolicy, recorded_rows
from cosmos_framework.posttrain.tests.helpers.sft_objective import MemoryPacker, Policy, sample_batch
from cosmos_framework.posttrain.utils.log import logger

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _agent_objective(temperature: float = 1.0) -> Objective:
    return make_recorded_objective(
        SimpleNamespace(
            loss_type="prompt-mean-token-mean",
            kl_beta=0.0,
            temperature=temperature,
            use_rollout_logprobs_for_loss=True,
            epsilon_low=0.2,
            epsilon_high=0.2,
            lower_bound_ratio=0.0,
        )
    )


def _trainer(
    backend: str, policy: torch.nn.Module, objective: Objective, *, grad_accum: int, n_mini: int = 1, **kwargs: Any
) -> CausalPolicyTrainer:
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.03)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 / (step + 1))
    return causal_trainer_type(backend)(
        policy,
        objective,
        optimizer,
        lr_scheduler=scheduler,
        grad_accum=grad_accum,
        n_mini=n_mini,
        max_grad_norm=0.7,
        **kwargs,
    )


def _equal_state(actual: CausalPolicyTrainer, expected: CausalPolicyTrainer) -> None:
    torch.testing.assert_close(actual._net().state_dict(), expected._net().state_dict())
    torch.testing.assert_close(actual.opt.state_dict(), expected.opt.state_dict())
    assert actual.iteration() == expected.iteration()
    assert actual.lr_scheduler.state_dict() == expected.lr_scheduler.state_dict()


def _equal_metrics(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, str):
            assert actual[key] == value
        else:
            torch.testing.assert_close(actual[key], value)


def test_input_imbalance_compares_ranks_at_the_same_microbatch() -> None:
    positions = torch.tensor([[2, 6], [6, 2], [6, 6], [6, 18]])  # [rank,micro]
    metrics = input_imbalance(positions, shard_degree=2)
    assert metrics["train/fsdp_group_0_input_max_over_mean"] == 1.5
    assert metrics["train/fsdp_group_1_input_max_over_mean"] == 1.25
    assert metrics["train/fsdp_group_peaks_max_over_mean"] == 1.25


def test_framework_phase_timing_counts_optimizer_only_at_window_end() -> None:
    packer = MemoryPacker()
    rows = sample_batch(packer)
    trainer = _trainer("framework", Policy(), sft_objective(packer), grad_accum=2, train_phase_timing=True)
    for micro in range(4):
        metrics = trainer.train([rows[micro % len(rows)]])
        assert metrics["timer-train/forward_loss_s"] > 0
        assert metrics["timer-train/backward_s"] > 0
        assert metrics["timer-train/worker_epilogue_s"] > 0
        assert (metrics["timer-train/optimizer_s"] > 0) == (micro % 2 == 1)


def test_sft_accumulation_and_resume_match_existing_engine(tmp_path: Path) -> None:
    torch.manual_seed(19)
    packer = MemoryPacker()
    rows = sample_batch(packer)
    policy = Policy()
    baseline = _trainer("posttrain", copy.deepcopy(policy), sft_objective(packer), grad_accum=len(rows))
    candidate = _trainer("framework", policy, sft_objective(packer), grad_accum=len(rows), checkpoint_format="dcp")
    for row in rows:
        expected = baseline.train([row])
        actual = candidate.train([row])
        _equal_metrics(actual, expected)
    _equal_state(candidate, baseline)
    checkpoint = tmp_path / "checkpoints" / "iter_000001"
    candidate.save(str(checkpoint))
    restored = _trainer("framework", Policy(), sft_objective(packer), grad_accum=len(rows), checkpoint_format="dcp")
    assert restored.load(str(checkpoint)) == candidate.iteration()
    _equal_state(restored, candidate)
    for row in rows:
        restored.train([row])
        candidate.train([row])
    _equal_state(restored, candidate)

    another_backend = _trainer("posttrain", Policy(), sft_objective(packer), grad_accum=len(rows))
    before = copy.deepcopy(another_backend._net().state_dict())
    with pytest.raises(RuntimeError, match="objective exact-resume identity differs"):
        another_backend.load(str(checkpoint))
    torch.testing.assert_close(another_backend._net().state_dict(), before)


def test_agent_grpo_uses_native_microsteps_with_empty_rows_and_batch_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = recorded_rows(tmp_path, {"A": [(True, 1.0), (False, 0.0)], "B": [(False, 0.0), (False, 1.0)]})
    chunks = [[row] for row in rows] + [[]]
    model = ToyPolicy()
    baseline = _trainer("posttrain", copy.deepcopy(model), _agent_objective(), grad_accum=len(chunks), n_mini=2)
    candidate = _trainer("framework", model, _agent_objective(), grad_accum=len(chunks), n_mini=2)
    assert isinstance(candidate, FrameworkTrainer)
    native_calls: list[int] = []
    native_step = Trainer.training_step

    def step(native: Trainer, data: Any, iteration: int = 0) -> Any:
        native_calls.append(iteration)
        return native_step(native, data, iteration)

    monkeypatch.setattr(Trainer, "training_step", step)
    for _ in range(2):
        candidate.set_accumulation_window(len(chunks))
        baseline.set_accumulation_window(len(chunks))
        for chunk in chunks:
            expected = baseline.train(chunk)
            actual = candidate.train(chunk)
            _equal_metrics(actual, expected)
        _equal_state(candidate, baseline)
    assert len(native_calls) == 2 * len(chunks)
    assert candidate.execution.optimizer_steps == candidate.iteration()


def _tempered_window_loss(model: ToyPolicy, rows: list, temperature: float) -> torch.Tensor:
    """(1/P) Σ_p Σ m ℓ / M_p of the clipped surrogate at ``temperature``, from full-sequence logits, written out
    independently of the objective."""
    by_prompt: dict[str, list[torch.Tensor]] = {}
    for row in rows:
        (transition,) = row.transitions
        sequence = load_segment(transition.recorded)
        logp = torch.log_softmax(model.full_logits(sequence.token_ids) / temperature, dim=-1)  # [L,V]
        sampled = sequence.loss_mask.nonzero().squeeze(-1)  # positions of sampled tokens
        ratio = torch.exp(logp[sampled - 1, sequence.token_ids[sampled]] - sequence.logprobs)  # [N]
        advantage = transition.advantage
        by_prompt.setdefault(row.group_id, []).append(
            -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)  # [N]
        )
    return sum(torch.cat(losses).mean() for losses in by_prompt.values()) / len(by_prompt)


@pytest.mark.parametrize("temperature", [0.7, 1.0, 1.3])
@pytest.mark.parametrize("backend", ["posttrain", "framework"])
def test_agent_grpo_updates_and_resumes_at_the_sampling_temperature(
    tmp_path: Path, backend: str, temperature: float
) -> None:
    """Rows sampled at T carry the policy's own processed logprobs: each backend sees no train/rollout gap, its
    update is an independent tempered reference's clipped AdamW step, and a saved trainer resumes into the
    uninterrupted next update (model, optimizer, scheduler and step)."""
    model = ToyPolicy()
    layout = {"A": [(True, 1.0), (False, 0.0)], "B": [(False, 0.0), (False, 1.0)]}
    rows = recorded_rows(tmp_path / "rows", layout, temperature=temperature, behavior=model, distinct=True)
    chunks = [[row] for row in rows] + [[]]  # A's split episode makes two segments; the last chunk is a probe
    trainer = _trainer(
        backend, copy.deepcopy(model), _agent_objective(temperature), grad_accum=len(chunks), checkpoint_format="dcp"
    )
    reference = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(reference.parameters(), lr=0.03)
    _tempered_window_loss(reference, rows, temperature).backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.7)
    optimizer.step()

    trainer.set_accumulation_window(len(chunks))
    for chunk in chunks:
        metrics = trainer.train(chunk)
        if chunk:  # on-policy rows: the trainer's tempered logprobs are the recorded processed ones
            assert metrics["train/train_rollout_logprob_abs_diff"] < 1e-6 and metrics["train/ratio_absdev"] < 1e-6
    assert trainer.iteration() == 1
    torch.testing.assert_close(trainer._net().state_dict(), reference.state_dict(), rtol=1e-5, atol=1e-6)

    checkpoint = tmp_path / "checkpoints" / "iter_000001"
    trainer.save(str(checkpoint))
    blank = ToyPolicy()
    with torch.no_grad():
        for parameter in blank.parameters():
            parameter.zero_()
    restored = _trainer(backend, blank, _agent_objective(temperature), grad_accum=len(chunks), checkpoint_format="dcp")
    assert restored.load(str(checkpoint)) == trainer.iteration()
    _equal_state(restored, trainer)
    for candidate in (restored, trainer):
        candidate.set_accumulation_window(len(chunks))
        for chunk in chunks:
            candidate.train(chunk)
    assert restored.iteration() == 2
    _equal_state(restored, trainer)


@pytest.mark.parametrize(("backend", "layout"), [("framework", "dcp"), ("posttrain", "consolidated")])
def test_agent_action_upgrade_restores_state_once_and_resaves_v2(
    tmp_path: Path, backend: str, layout: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    monkeypatch.setattr(logger, "propagate", False)
    with torch.random.fork_rng(devices=[]):
        policy = ToyPolicy()
        rows = recorded_rows(tmp_path / "rows", {"A": [(False, 1.0), (False, 0.0)]}, behavior=policy, distinct=True)
        historical = _agent_objective()
        historical.identity["agent_actions"] = "root_chain_v1"
        original = _trainer(backend, policy, historical, grad_accum=len(rows), checkpoint_format=layout)
        for row in rows:
            original.train([row])
        assert original.iteration() == 1 and original.opt.state
        first = str(tmp_path / "checkpoints" / "iter_000001")
        original.save(first)
        expected_rng = torch.get_rng_state()
        restored = _trainer(backend, ToyPolicy(), _agent_objective(), grad_accum=len(rows), checkpoint_format=layout)
        assert not torch.equal(expected_rng, torch.get_rng_state())
        preflight_resume_identity(first, objective_identity=restored.objective_identity, continuation_identity={})
        assert "root_chain_v1" not in caplog.text
        assert restored.load(first) == original.iteration()
        assert torch.equal(expected_rng, torch.get_rng_state())
        assert restored.resumed_from_checkpoint() and restored.publication_version() == original.publication_version()
        _equal_state(restored, original)
        for row in rows:
            restored.train([row])
            original.train([row])
        _equal_state(restored, original)
        second = str(tmp_path / "checkpoints" / "iter_000002")
        restored.save(second)
        for path, version in ((first, "root_chain_v1"), (second, "root_chain_v2")):
            state = restored.checkpoint_manager.load_component(path, "trainer")
            assert state is not None and state["objective_identity"] == {
                **restored.objective_identity,
                "agent_actions": version,
            }
        current = _trainer(backend, ToyPolicy(), _agent_objective(), grad_accum=len(rows), checkpoint_format=layout)
        assert current.load(second) == 2
        _equal_state(current, restored)
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "agent_actions" in r.getMessage()
        ]
        assert len(warnings) == 1 and "root_chain_v1" in warnings[0] and "root_chain_v2" in warnings[0]


@pytest.mark.parametrize(
    ("saved_version", "configured_version", "drift"),
    [
        ("root_chain_v2", "root_chain_v1", "agent_actions"),
        ("root_chain_v3", "root_chain_v2", "agent_actions"),
        (None, "root_chain_v2", "agent_actions"),
        ("root_chain_v1", "root_chain_v2", "temperature"),
        ("root_chain_v1", "root_chain_v2", "seed"),
    ],
)
def test_agent_action_upgrade_rejects_other_identity_changes_before_restore(
    tmp_path: Path,
    saved_version: str | None,
    configured_version: str,
    drift: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    monkeypatch.setattr(logger, "propagate", False)
    with torch.random.fork_rng(devices=[]):
        saved = _agent_objective()
        if saved_version is None:
            del saved.identity["agent_actions"]
        else:
            saved.identity["agent_actions"] = saved_version
        source = _trainer("framework", ToyPolicy(), saved, grad_accum=1, continuation_identity={"seed": 42})
        checkpoint = str(tmp_path / "checkpoints" / "iter_000000")
        source.save(checkpoint)
        configured = _agent_objective(0.7 if drift == "temperature" else 1.0)
        configured.identity["agent_actions"] = configured_version
        facts = {"seed": 7 if drift == "seed" else 42}
        target = _trainer("framework", ToyPolicy(), configured, grad_accum=1, continuation_identity=facts)
        with pytest.raises(RuntimeError, match=f"identity differs.*{drift}"):
            preflight_resume_identity(
                checkpoint, objective_identity=target.objective_identity, continuation_identity=facts
            )
        with torch.no_grad():
            target.model.embed.weight.zero_()
        with pytest.raises(RuntimeError, match=f"identity differs.*{drift}"):
            target.load(checkpoint)
        assert not target.model.embed.weight.count_nonzero() and not target.resumed_from_checkpoint()
        assert "root_chain_v1" not in caplog.text


@pytest.mark.parametrize("deferred", [False, True])
def test_nonfinite_gradient_rejects_the_complete_window(deferred: bool) -> None:
    packer = MemoryPacker()
    rows = sample_batch(packer)
    policy = Policy()
    candidate = _trainer("framework", policy, sft_objective(packer), grad_accum=1)
    assert isinstance(candidate, FrameworkTrainer)
    candidate.set_accumulation_window(len(rows), defer_window_metrics=deferred)
    before = copy.deepcopy(policy.net.state_dict())
    hook = next(policy.parameters()).register_hook(
        lambda gradient: torch.full_like(gradient, float("nan"))  # [*parameter]
    )
    for row in rows:
        result = candidate.train([row])
    hook.remove()
    assert result["optim/skip_reason"] == "nonfinite_gradient"
    assert not candidate._pending_metrics
    assert candidate.iteration() == candidate.execution.optimizer_steps == 0
    assert not candidate.opt.state and candidate.lr_scheduler.last_epoch == 0
    torch.testing.assert_close(policy.net.state_dict(), before)


def test_partial_optimizer_failure_requires_real_checkpoint_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packer = MemoryPacker()
    rows = sample_batch(packer)
    candidate = _trainer("framework", Policy(), sft_objective(packer), grad_accum=len(rows), checkpoint_format="dcp")
    pristine = copy.deepcopy(candidate._net().state_dict())
    checkpoint = tmp_path / "checkpoints" / "iter_000000"
    candidate.save(str(checkpoint))
    assert candidate.iteration() == 0 and not candidate.opt.state
    torch.testing.assert_close(candidate._net().state_dict(), pristine)
    update = candidate.opt.step

    def fail_after_update(*args: Any, **kwargs: Any) -> None:
        update(*args, **kwargs)
        raise RuntimeError("optimizer failed after mutation")

    monkeypatch.setattr(candidate.opt, "step", fail_after_update)
    with pytest.raises(PartialUpdateError, match="optimizer_step"):
        for row in rows:
            candidate.train([row])
    with pytest.raises(PartialUpdateError):
        candidate.train([rows[0]])
    with pytest.raises(RuntimeError, match="partial optimizer update"):
        candidate.save(str(tmp_path / "must-not-publish"))
    monkeypatch.setattr(candidate.opt, "step", update)
    assert candidate.load(str(checkpoint)) == 0
    assert candidate.resumed_from_checkpoint() and not candidate.opt.state
    torch.testing.assert_close(candidate._net().state_dict(), pristine)
    for row in rows:
        result = candidate.train([row])
    assert result["optim/update_outcome"] == "applied"


def test_sft_entry_assembles_the_selected_framework_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.entrypoints import sft

    assert SFTConfig().trainer_backend == GRPOConfig().trainer_backend == "posttrain"
    with pytest.raises(ValueError, match="trainer_backend"):
        GRPOConfig(trainer_backend="unknown")
    # PPO's roles bind to either engine (test_integrations_framework_trainer_ppo.py); only the value set is checked.
    assert PPOConfig(trainer_backend="framework").trainer_backend == "framework"

    packer = MemoryPacker()
    rows = sample_batch(packer)
    policy = Policy()
    config = SimpleNamespace(
        model_backend="hf",
        model_hf=HFModelConfig(name_or_path="fixture", dtype="float32"),
        rl=SFTConfig(trainer_backend="framework", grad_accum=len(rows)),
    )
    monkeypatch.setattr("cosmos_framework.posttrain.config.build.build_backbone", lambda _config: policy)
    monkeypatch.setattr("cosmos_framework.posttrain.data.packer.sft.build_sft_packer", lambda *args, **kwargs: packer)
    trainer = sft.build_trainer(
        config,
        config.rl,
        SimpleNamespace(source_fingerprint="fixture"),
        None,
        SimpleNamespace(manager=CheckpointManager(), resume_checkpoint=None),
    )
    assert isinstance(trainer, FrameworkTrainer)
    before = copy.deepcopy(policy.net.state_dict())
    for row in rows:
        result = trainer.train([row])
    assert result["optim/update_outcome"] == "applied"
    assert any(not torch.equal(parameter, before[name]) for name, parameter in policy.net.state_dict().items())


def test_algorithms_without_a_backend_field_reject_the_knob_instead_of_ignoring_it() -> None:
    """DPO and NFT run on the diffusion engine and joint PPO has one engine binding (`JointPPOConfig` extends
    `RunConfig`): their typed configs carry no `trainer_backend`, so selecting one is a schema error, never a
    silently ignored knob. Text/agent PPO's `PPOConfig` does carry it (test_integrations_framework_trainer_ppo.py)."""
    from cosmos_framework.posttrain.config.language_nft import LanguageNFTConfig
    from cosmos_framework.posttrain.config.rl import DPOConfig, JointPPOConfig, NFTConfig

    for config_type in (DPOConfig, NFTConfig, JointPPOConfig):
        assert not hasattr(config_type(), "trainer_backend")
        with pytest.raises(TypeError, match="trainer_backend"):
            config_type(trainer_backend="framework")
    # The GRPO family, language NFT included, does carry the knob.
    assert LanguageNFTConfig(trainer_backend="framework").trainer_backend == "framework"


def test_engine_knobs_zero_gradient_skip_and_clipping_match_the_existing_engine() -> None:
    """`skip_zero_grad` and `max_grad_norm` are engine knobs: the framework executor must reach the same update
    outcome and clipping metrics as the posttrain engine for the same batch."""
    from cosmos_framework.posttrain.algorithm.primitives.objective import OBJECTIVE_WEIGHT_SUM, Reduction

    def zero_loss(model: torch.nn.Module, batch: list) -> tuple[torch.Tensor, dict[str, Any]]:
        loss = sum((parameter * 0.0).sum() for parameter in model.parameters())  # []
        return loss, {OBJECTIVE_WEIGHT_SUM: 1.0, "train/loss": float(loss)}

    objective = Objective(fn=zero_loss, reduction=Reduction.MEAN, identity={"algorithm": "zero"})
    torch.manual_seed(3)
    policy = Policy()
    baseline = _trainer("posttrain", copy.deepcopy(policy), objective, grad_accum=1, skip_zero_grad=True)
    candidate = _trainer("framework", policy, objective, grad_accum=1, skip_zero_grad=True)
    expected = baseline.train([object()])
    actual = candidate.train([object()])
    assert expected["optim/update_outcome"] == actual["optim/update_outcome"] == "skipped"
    assert expected["optim/zero_grad_skips_total"] == actual["optim/zero_grad_skips_total"] == 1
    _equal_metrics(actual, expected)
    _equal_state(candidate, baseline)

    # A real gradient is clipped identically (max_grad_norm=0.7 in `_trainer`) and the clipping metrics agree.
    packer = MemoryPacker()
    rows = sample_batch(packer)
    policy = Policy()
    baseline = _trainer("posttrain", copy.deepcopy(policy), sft_objective(packer), grad_accum=1)
    candidate = _trainer("framework", policy, sft_objective(packer), grad_accum=1)
    expected = baseline.train(rows[:1])
    actual = candidate.train(rows[:1])
    for key in ("train/grad_norm", "train/grad_clip_coef", "train/grad_clipped", "optim/update_outcome"):
        assert key in expected and key in actual, key
    _equal_metrics(actual, expected)
    _equal_state(candidate, baseline)


def test_variable_windows_preserve_deferred_metrics_and_optimizer_state() -> None:
    packer = MemoryPacker()
    rows = sample_batch(packer)
    policy = Policy()
    baseline = _trainer("framework", copy.deepcopy(policy), sft_objective(packer), grad_accum=1)
    candidate = _trainer("framework", policy, sft_objective(packer), grad_accum=1)
    assert isinstance(candidate, FrameworkTrainer)
    for count, deferred in ((1, True), (3, True), (2, False), (2, True)):
        baseline.set_accumulation_window(count)
        candidate.set_accumulation_window(count, defer_window_metrics=deferred)
        reports: list[dict[str, Any]] = []
        expected: list[dict[str, Any]] = []
        for micro in range(count):
            chunk = rows[:1] if micro % 2 else rows
            expected.append(baseline.train(chunk))
            report = candidate.train(chunk)
            prior = report.pop("_prior_train_metrics", ())
            if prior:
                assert len(prior) == len(reports)
                for earlier, values in zip(reports, prior, strict=True):
                    earlier.update(values)
            reports.append(report)
        for actual, reference in zip(reports, expected, strict=True):
            _equal_metrics(actual, reference)
        _equal_state(candidate, baseline)
        assert not candidate._pending_metrics

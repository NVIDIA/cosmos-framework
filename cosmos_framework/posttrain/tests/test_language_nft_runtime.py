# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU integration of binary rewards, exact likelihoods, and the existing trainer."""

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist

from cosmos_framework.posttrain.algorithm.annotators.binary_outcome import binary_outcomes
from cosmos_framework.posttrain.algorithm.language_nft import make_objective, validate_behavior_version
from cosmos_framework.posttrain.algorithm.primitives.objective import OBJECTIVE_WEIGHT_SUM
from cosmos_framework.posttrain.algorithm.reward import (
    RewardCandidate,
    RewardContext,
    RewardProviderResult,
    bind_candidate_provider,
)
from cosmos_framework.posttrain.checkpoint.data import prompt_source_checkpoint
from cosmos_framework.posttrain.config.language_nft import FIXED_FIELDS, LanguageNFTConfig, validate_run_config
from cosmos_framework.posttrain.config.rl import GridConfig
from cosmos_framework.posttrain.control.checkpointing import CheckpointCoordinator, CheckpointLifecycle
from cosmos_framework.posttrain.data.packer.decoder_only_llm import DecoderOnlyLLMDataPacker
from cosmos_framework.posttrain.roles.env.continuation import prepare_prompt_continuation
from cosmos_framework.posttrain.roles.env.dataset import DatasetEnv, TrainValidationEnv, map_prompt_items
from cosmos_framework.posttrain.roles.env.identity import dataset_fingerprint
from cosmos_framework.posttrain.roles.reward import RewardWorker
from cosmos_framework.posttrain.roles.trainer import LLMTrainer
from cosmos_framework.posttrain.schema import ObsBundle, Status, Trajectory, Transition
from cosmos_framework.posttrain.tests.helpers.distributed import init_gloo_process_group, run_spawned_ranks
from cosmos_framework.posttrain.utils.batch_stats import reward_batch_stats
from cosmos_framework.posttrain.utils.report import reportable_metrics, validate_metric_frame

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _packer() -> DecoderOnlyLLMDataPacker:
    packer = DecoderOnlyLLMDataPacker()
    packer.tokenizer = SimpleNamespace(pad_token_id=0)
    return packer


def _model() -> torch.nn.Module:
    torch.manual_seed(17)
    return torch.nn.Sequential(torch.nn.Embedding(8, 4), torch.nn.Linear(4, 8))


def _rows() -> list[Trajectory]:
    rows: list[Trajectory] = []
    for index, completion in enumerate(([3, 4], [5], [6, 7, 3], [4, 5])):
        rows.append(
            Trajectory(
                id=f"sample-{index}",
                group_id="prompt",
                status=Status.COMPLETED,
                transitions=[
                    Transition(
                        obs=ObsBundle(representations={"prompt": "question"}, id="prompt"),
                        action=torch.tensor(completion, dtype=torch.long),  # [T]
                        reward={"final": float(index % 2 == 0)},
                        policy_info={
                            "prompt_ids": torch.tensor([1, 2], dtype=torch.long),  # [P]
                            "completion_ids": list(completion),
                            "completion_token_count": len(completion),
                            "completion_text": "yes" if index % 2 == 0 else "no",
                            "rollout_logprobs": [-2.0] * len(completion),
                            "finish_reason": "stop",
                            "weight_version": 0,
                        },
                    )
                ],
            )
        )
    binary_outcomes(4)(rows)
    return rows


def _score(candidate: RewardCandidate, context: RewardContext) -> RewardProviderResult:
    return RewardProviderResult(terms={"task": float(candidate.completion == "yes")})


def test_binary_worker_report_uses_lengths_without_advantages() -> None:
    worker = RewardWorker(
        [bind_candidate_provider("binary", _score)], annotators=(binary_outcomes(4),), training_group_size=4
    )
    rows = worker.score_with_report(_rows())
    report = worker.batch_stats()
    assert report.advantage_moments is None
    assert report.completion_length_moments.count == 4
    assert report.mean_reward == 0.5
    assert len(report.previews) == 2
    rows[0].transitions[0].advantage = 1.0
    with pytest.raises(ValueError, match="mix present and missing"):
        reward_batch_stats(rows)


def test_microbatch_accumulation_matches_one_global_update() -> None:
    full, split = _model(), _model()
    for model, micro in ((full, 0), (split, 1)):
        config = LanguageNFTConfig(group_size=4, batch_per_replica=4, micro_batch_per_replica=micro)
        trainer = LLMTrainer(
            model,
            make_objective(_packer(), config),
            torch.optim.SGD(model.parameters(), lr=0.5),
            grad_accum=config.n_micro,
        )
        rows = _rows()
        chunks = [rows] if micro == 0 else [[row] for row in rows]
        for chunk in chunks:
            result = trainer.train(chunk)
        assert result["optim/update_outcome"] == "applied"
        assert trainer.iteration() == 1
        assert trainer._denom_at_last_step == pytest.approx(1000.0)
    for a, b in zip(full.parameters(), split.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("micro", [0, 1])
def test_language_nft_public_metrics_keep_denominator_private(micro: int) -> None:
    config = LanguageNFTConfig(group_size=4, batch_per_replica=4, micro_batch_per_replica=micro)
    model = _model()
    objective = make_objective(_packer(), config)
    rows = _rows()
    chunks = [rows] if micro == 0 else [[row] for row in rows]
    _loss, raw_metrics = objective(model, chunks[0])  # []
    expected_denominator = 1000.0 / config.n_micro
    assert raw_metrics[OBJECTIVE_WEIGHT_SUM] == pytest.approx(expected_denominator)
    before = dict(raw_metrics)
    for phase in ("train", "val"):
        public = objective.adapt_metrics(raw_metrics, phase)
        validate_metric_frame(reportable_metrics(public))
        assert set(public) == {f"{phase}/loss_avg", f"{phase}/valid_token_count"}
    assert raw_metrics == before
    # Only the declared denominator is private; unrelated invalid names still fail loudly.
    invalid = objective.adapt_metrics({**raw_metrics, "_unexpected_private": 1.0}, "train")
    with pytest.raises(ValueError, match="_unexpected_private"):
        validate_metric_frame(reportable_metrics(invalid))
    trainer = LLMTrainer(model, objective, torch.optim.SGD(model.parameters(), lr=0.5), grad_accum=config.n_micro)
    for chunk in chunks:
        result = trainer.train(chunk)
        validate_metric_frame(reportable_metrics(result))
        assert OBJECTIVE_WEIGHT_SUM not in result
    assert result["optim/update_outcome"] == "applied"
    assert trainer.iteration() == 1
    assert trainer._denom_at_last_step == pytest.approx(1000.0)


def test_stale_behavior_is_rejected_before_optimizer_mutation() -> None:
    model = _model()
    before = copy.deepcopy(model.state_dict())
    trainer = LLMTrainer(
        model,
        make_objective(_packer(), LanguageNFTConfig(group_size=4, batch_per_replica=4)),
        torch.optim.SGD(model.parameters(), lr=0.5),
    )
    rows = _rows()
    rows[1].transitions[0].policy_info["weight_version"] = 7
    with pytest.raises(ValueError, match="behavior version"):
        trainer.train(rows)
    assert trainer.iteration() == 0
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key])


def test_behavior_lengths_and_frozen_group_mean_fail_closed() -> None:
    objective = make_objective(_packer(), LanguageNFTConfig(group_size=4, batch_per_replica=4))
    rows = _rows()
    rows[0].transitions[0].policy_info["rollout_logprobs"].append(-1.0)
    with pytest.raises(ValueError, match="exactly one behavior"):
        objective(_model(), rows)
    rows = _rows()
    rows[0].transitions[0].algo_extra["group_reward_mean"] = 1.0
    with pytest.raises(ValueError, match="frozen facts"):
        objective(_model(), rows)


def test_failed_second_microbatch_aborts_window_before_retry() -> None:
    config = LanguageNFTConfig(group_size=4, batch_per_replica=4, micro_batch_per_replica=1)
    model = _model()
    trainer = LLMTrainer(
        model, make_objective(_packer(), config), torch.optim.SGD(model.parameters(), lr=0.5), grad_accum=4
    )
    rows = _rows()
    trainer.train(rows[:1])
    rows[1].transitions[0].policy_info["weight_version"] = 3
    with pytest.raises(ValueError, match="behavior version"):
        trainer.train(rows[1:2])
    assert trainer._accum == 0 and trainer._denom_accum == 0 and trainer._attempt_id == 0
    for row in _rows():
        trainer.train([row])
    baseline = _model()
    clean = LLMTrainer(
        baseline, make_objective(_packer(), config), torch.optim.SGD(baseline.parameters(), lr=0.5), grad_accum=4
    )
    for row in _rows():
        clean.train([row])
    for actual, expected in zip(model.parameters(), baseline.parameters(), strict=True):
        torch.testing.assert_close(actual, expected)


def test_validation_wrapper_preserves_training_cursor_and_provenance() -> None:
    rows = [{"prompt": f"q{index}"} for index in range(4)]
    dataset = map_prompt_items(rows, "prompt", cursor_fingerprint=dataset_fingerprint(rows))
    env = TrainValidationEnv(DatasetEnv(dataset, shuffle=False, repeat=True), [{"prompt": "held-out"}])
    env.get_samples(2)
    env.begin_validation()
    env.get_validation_samples(1)
    saved = env.state_dict()
    expected = env.get_samples(1)[0]
    restored = TrainValidationEnv(DatasetEnv(dataset, shuffle=False, repeat=True), [{"prompt": "held-out"}])
    assert restored.load_state_dict(saved)
    restored.set_loaded_checkpoint_provenance({"generation": 3})
    assert restored.loaded_checkpoint_provenance() == {"generation": 3}
    assert restored.get_samples(1)[0] == expected
    assert restored.get_validation_samples(1)[0].representations["prompt"] == "held-out"


@pytest.mark.parametrize("name,expected", list(FIXED_FIELDS.items()))
def test_inactive_inherited_variants_are_rejected(name: str, expected: Any) -> None:
    if isinstance(expected, list):
        alternate: Any = ["timeout"]  # the only list field, rl.trajectory_filter: a valid GRPO value NFT refuses
    elif isinstance(expected, bool):
        alternate = not expected
    else:
        alternate = "unsupported" if isinstance(expected, str) else (1 if expected is None else expected + 1)
    with pytest.raises((ValueError, TypeError)):
        LanguageNFTConfig(**{name: alternate})


def test_tp_shard_delivery_opt_in_is_refused() -> None:
    with pytest.raises(ValueError, match="weight_sync_tp_shards.*language NFT"):
        LanguageNFTConfig(weight_sync_tp_shards=True)


def test_lpt_token_budget_train_order_is_refused() -> None:
    # The objective requires a fixed global row count per microstep, which LPT bins do not keep.
    with pytest.raises(ValueError, match="language NFT.*lpt_token_budget.*global microbatch trajectory count"):
        LanguageNFTConfig(group_size=4, batch_per_replica=4, train_order="lpt_token_budget")
    with pytest.raises(ValueError, match="language NFT.*lpt_token_budget"):
        LanguageNFTConfig(group_size=4, batch_per_replica=4, train_order="lpt_token_budget", train_token_budget=64)
    for order in ("canonical", "length_snake", None):
        assert LanguageNFTConfig(group_size=4, batch_per_replica=4, train_order=order).train_order == order


def _rank_test(rank: int, world_size: int, rendezvous: str, queue: Any, split_at: int) -> None:
    try:
        init_gloo_process_group(rank, world_size, rendezvous)
        model = _model()
        objective = make_objective(_packer(), LanguageNFTConfig(group_size=4, batch_per_replica=4))
        rows = _rows()
        local = rows[:split_at] if rank == 0 else rows[split_at:]
        validate_behavior_version(local, 0)
        loss, metrics = objective(model, local)  # []
        assert metrics["_objective_weight_sum"] == 1000.0 / world_size
        loss.backward()
        actual: list[torch.Tensor] = []
        for parameter in model.parameters():
            dist.all_reduce(parameter.grad)
            actual.append(parameter.grad.detach().clone() / world_size)  # parameter shape
        dist.destroy_process_group()
        expected_model = _model()
        expected_loss, _ = objective(expected_model, rows)  # []
        expected_loss.backward()
        for actual_grad, parameter in zip(actual, expected_model.parameters(), strict=True):
            torch.testing.assert_close(actual_grad, parameter.grad, atol=1e-7, rtol=1e-5)
        queue.put((rank, {"passed": True}))
    except Exception as error:
        queue.put((rank, {"worker_error": repr(error)}))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("split_at", [0, 3])
def test_gloo_uneven_and_empty_rank_normalization(tmp_path: Path, split_at: int) -> None:
    run_spawned_ranks(_rank_test, world_size=2, rendezvous_path=tmp_path / "rendezvous", args=(split_at,))


def _cursor_rank_test(rank: int, world_size: int, rendezvous: str, queue: Any, checkpoint: str) -> None:
    try:
        init_gloo_process_group(rank, world_size, rendezvous)
        rows = [{"prompt": f"q{index}"} for index in range(8)]
        dataset = map_prompt_items(rows, "prompt", cursor_fingerprint=dataset_fingerprint(rows))
        env = DatasetEnv(dataset, shuffle=True, seed=7, repeat=True)
        env.get_samples(2)
        raw_state = env.state_dict()
        rl = LanguageNFTConfig(group_size=4, batch_per_replica=4 * world_size)
        model = _model()
        trainer = LLMTrainer(
            model,
            make_objective(_packer(), rl),
            torch.optim.SGD(model.parameters(), lr=0.5),
        )
        trainer.train(_rows())
        coordinator = CheckpointCoordinator(
            checkpoint, trainer, trainer.checkpoint_manager, data=prompt_source_checkpoint(env, "strict")
        )
        # Use the production coordinator: a positional cursor argument would be
        # interpreted as `publish` by LLMTrainer.save and omit the data component.
        coordinator.save(1)
        trainer.finalize_checkpoints()
        saved_path = coordinator.path(1)
        component = trainer.checkpoint_manager.load_component(saved_path, "data")
        assert component == {"version": 1, "replica_count": 1, "states": {0: raw_state}}
        expected = env.get_samples(1)[0]
        restored = DatasetEnv(dataset, shuffle=True, seed=7, repeat=True)
        rl.resume = saved_path
        config = SimpleNamespace(rl=rl, job=SimpleNamespace(project="test", group="nft", name="cursor"))
        prepare_prompt_continuation(restored, config, rl, {})
        restored_model = _model()
        restored_trainer = LLMTrainer(
            restored_model, make_objective(_packer(), rl), torch.optim.SGD(restored_model.parameters(), lr=0.5)
        )
        lifecycle = CheckpointLifecycle.from_config(config, rl)
        assert lifecycle.load_trainer(restored_trainer, saved_path) == 1
        resumed = lifecycle.coordinator(
            checkpoint, restored_trainer, data=prompt_source_checkpoint(restored, "strict"), initial_step=1
        )
        resumed.verify_source_restore()
        assert restored.get_samples(1)[0] == expected
        for name, value in trainer.model.state_dict().items():  # [*parameter]
            torch.testing.assert_close(restored_model.state_dict()[name], value, rtol=0, atol=0)
        provenance = restored.loaded_checkpoint_provenance()
        assert provenance is not None
        restored.set_loaded_checkpoint_provenance({**provenance, "checkpoint_id": "different-generation"})
        with pytest.raises(RuntimeError, match="different checkpoint revisions"):
            resumed.verify_source_restore()
        queue.put((rank, {"passed": True}))
    except Exception as error:
        queue.put((rank, {"worker_error": repr(error)}))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.serial
def test_gloo_singleton_cursor_save_restore_next_prompt(tmp_path: Path) -> None:
    run_spawned_ranks(
        _cursor_rank_test,
        world_size=2,
        rendezvous_path=tmp_path / "cursor-rendezvous",
        args=(str(tmp_path / "checkpoint"),),
        timeout_seconds=90,
        context="language NFT singleton cursor round trip",
    )


def test_language_nft_cursor_topology_is_independent_of_policy_width() -> None:
    rl = LanguageNFTConfig()
    validate_run_config(SimpleNamespace(grid=GridConfig(ranks=4)), rl)
    with pytest.raises(ValueError, match="one rollout/data replica"):
        validate_run_config(SimpleNamespace(grid=GridConfig(num_replicas=2, ranks=4)), rl)
    rl.data.cursor_resume = "off"
    with pytest.raises(ValueError, match="cursor_resume"):
        rl.__post_init__()


def test_entry_objective_binds_behavior_and_tokenizer_identity() -> None:
    from cosmos_framework.posttrain.entrypoints.language_nft import build_objective

    class Tokenizer:
        pad_token_id: int = 0
        chat_template: str = "fixture"

        def get_vocab(self) -> dict[str, int]:
            return {"pad": 0, "yes": 1}

    packer = DecoderOnlyLLMDataPacker()
    packer.tokenizer = Tokenizer()
    config = LanguageNFTConfig()
    model = SimpleNamespace(
        name_or_path="frozen-artifact", rollout_sampling={"temperature": 1.0}, rollout_seed=42, max_response_length=512
    )
    baseline = build_objective(config, model, packer).identity
    model.rollout_seed = 43
    assert build_objective(config, model, packer).identity != baseline
    model.rollout_seed = 42
    model.max_response_length = 1024
    assert build_objective(config, model, packer).identity != baseline
    model.max_response_length = 512
    packer.tokenizer.chat_template = "changed"
    assert build_objective(config, model, packer).identity != baseline

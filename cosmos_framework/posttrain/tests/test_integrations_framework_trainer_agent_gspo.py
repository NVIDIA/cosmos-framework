# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Agent GSPO with the LEGO recipe's verl settings updates identically on the framework Trainer backend.

A real tiny Qwen3.5-MoE policy under routing replay and its frozen natural-routing reference, the recipe's objective
(sequence-level ratio, seq-mean-token-mean over B, π_old from the current forward, k3 KL with a value clamp) over rows
admitted by production with the longest-root-segment selection, the timeout / env-setup filter and sample-std
advantages: rows of unequal length, an episode without a row and a probe chunk, two update windows. Each backend gives
the same metrics at every micro-batch and the same weights, optimizer, scheduler and clocks after each window.
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("transformers", minversion="5.8.1")
from transformers import AutoModelForImageTextToText
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

from cosmos_framework.posttrain.algorithm.agent_grpo import make_recorded_objective
from cosmos_framework.posttrain.data.packer.agent_episode import UPDATE_ROW_WEIGHT, load_segment
from cosmos_framework.posttrain.integrations.framework_trainer.trainer import FrameworkTrainer
from cosmos_framework.posttrain.model.qwen3_5_moe import Qwen35MoePolicy
from cosmos_framework.posttrain.roles.env.agent_episodes import AgentEpisodeRole, AttemptRecord, SamplingContract
from cosmos_framework.posttrain.roles.trainer.factory import causal_trainer_type
from cosmos_framework.posttrain.roles.trainer.llm import CausalPolicyTrainer
from cosmos_framework.posttrain.schema import Trajectory
from cosmos_framework.posttrain.tests.helpers.agent_episode_trace import SegmentPlan, write_episode
from cosmos_framework.posttrain.tests.helpers.qwen3_5_sft import tiny_qwen3_5_moe_config

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# Self-contained Qwen3.5 GSPO settings with routing replay.
LEGO_GSPO = SimpleNamespace(
    loss_type="seq-mean-token-mean",
    trajectory_selection="longest",
    trajectory_filter=["timeout", "env_setup_failed"],
    advantage_std_correction=1,
    temperature=1.0,
    use_rollout_logprobs_for_loss=False,
    importance_sampling_level="sequence",
    epsilon_low=3e-4,
    epsilon_high=4e-4,
    lower_bound_ratio=0.0,
    kl_beta=0.001,
    kl_coeff_clamp=None,
    kl_value_clamp=10.0,
    routing_replay="rollout",
)


@pytest.fixture
def cpu_qwen35(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    # The CUDA image installs these optional kernels; select their native Torch CPU references.
    for name in ("causal_conv1d_fn", "torch_chunk_gated_delta_rule"):
        monkeypatch.setattr(modeling_qwen3_5_moe, name, inspect.unwrap(getattr(modeling_qwen3_5_moe, name)))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(threads)


def _admitted_rows(path: Path) -> list[Trajectory]:
    attempts = []
    for index in range(8):
        directory = None
        if index != 7:
            directory = str(
                write_episode(
                    path / str(index),
                    [SegmentPlan([([1, 2, 3], list(range(4, 13 + index)))])],
                    weight_version=36,
                    session_id=str(index),
                    routing=(2, 2),
                )
            )
        attempts.append(
            AttemptRecord(
                episode_id=str(index),
                group_id="one-group",
                status="completed",
                directory=directory,
                reward=float(index % 2) if directory else None,
            )
        )
    role = AgentEpisodeRole(
        SamplingContract(temperature=1.0),
        200000,
        8,
        routing=True,
        selection="longest",
        trajectory_filter=("timeout", "env_setup_failed"),
        correction=1,
    )
    verdicts = role.admit(attempts, 36)
    assert all(verdict.admitted for verdict in verdicts)
    rows = role.rows(attempts)
    assert len(rows) == 7
    return rows


def _policy(checkpoint: Path) -> Qwen35MoePolicy:
    model = Qwen35MoePolicy(
        str(checkpoint),
        dtype=torch.float32,
        master_dtype=torch.float32,
        mixed_precision_mode="fsdp",
        attn_implementation="sdpa",
        grad_ckpt=True,
        policy_projection_backend="tiled",
    )
    model.setup(None)
    return model


def _trainer(backend: str, checkpoint: Path, *, grad_accum: int, staged: bool = False) -> CausalPolicyTrainer:
    policy, reference = _policy(checkpoint), _policy(checkpoint)
    with torch.no_grad():
        # Away from the reference, so the KL term and its gradient are not zero.
        for parameter in policy.net.parameters():
            parameter.mul_(1.03)
    objective = make_recorded_objective(LEGO_GSPO, precompute_reference=staged)
    objective.reference_scorer.attach(reference)
    optimizer = torch.optim.AdamW(policy.net.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 / (step + 1))
    return causal_trainer_type(backend)(
        policy,
        objective,
        optimizer,
        lr_scheduler=scheduler,
        grad_accum=grad_accum,
        max_grad_norm=1.0,
        forward_replay="rollout",
        auxiliary_models=[reference],
    )


def _equal_metrics(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if key.startswith("timer"):
            continue
        if isinstance(value, str):
            assert actual[key] == value, key
        else:
            torch.testing.assert_close(actual[key], value, msg=lambda details, key=key: f"{key}\n{details}")


def _equal_state(actual: CausalPolicyTrainer, expected: CausalPolicyTrainer) -> None:
    torch.testing.assert_close(actual._net().state_dict(), expected._net().state_dict())
    torch.testing.assert_close(actual.opt.state_dict(), expected.opt.state_dict())
    assert actual.lr_scheduler.state_dict() == expected.lr_scheduler.state_dict()
    assert actual.iteration() == expected.iteration()


@pytest.mark.parametrize("staged", [False, True], ids=["inline", "precomputed"])
def test_agent_gspo_windows_match_the_existing_engine(
    tmp_path: Path, cpu_qwen35: None, staged: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tiny_qwen3_5_moe_config()
    # The trace fixture records distinct expert IDs across the full uint8 range.
    config.get_text_config().num_experts = 256
    model = AutoModelForImageTextToText.from_config(config, attn_implementation="sdpa", dtype=torch.float32)
    model.config.save_pretrained(tmp_path / "model")
    save_file(
        {name: value.contiguous() for name, value in model.state_dict().items()}, tmp_path / "model/model.safetensors"
    )
    rows = _admitted_rows(tmp_path / "traces")
    # Seven rows of unequal length from eight episodes: the one without a row still counts in B (weight B/R = 8/7).
    assert len({load_segment(row.transitions[0].recorded).token_ids.numel() for row in rows}) == len(rows) == 7
    assert {row.transitions[0].algo_extra[UPDATE_ROW_WEIGHT] for row in rows} == {8 / 7}
    chunks = [[row] for row in rows] + [[]]  # the last micro-batch is a rank's probe forward
    baseline = _trainer("posttrain", tmp_path / "model", grad_accum=len(chunks))
    candidate = _trainer("framework", tmp_path / "model", grad_accum=len(chunks), staged=staged)
    assert isinstance(candidate, FrameworkTrainer)
    _equal_state(candidate, baseline)
    for window in range(2):
        if staged:
            monkeypatch.setenv("POSTTRAIN_PERF_DIR", str(tmp_path / "perf"))
            candidate.begin_reference_window(len(chunks))
            for chunk in chunks:
                candidate.compute_reference_logprobs(copy.deepcopy(chunk))
            candidate.begin_policy_replay()
        else:
            candidate.set_accumulation_window(len(chunks))
        baseline.set_accumulation_window(len(chunks))
        results = []
        for chunk in chunks:
            expected = baseline.train(copy.deepcopy(chunk))
            actual = candidate.train(copy.deepcopy(chunk))
            if staged and expected["optim/update_outcome"] == "applied":
                assert actual.pop("_posttrain_perf") == window + 1
                perf = candidate.training_performance()
                assert perf is not None
                assert perf["step"] == window + 1 and perf["rank"] == 0
                records = [r.transitions[0].recorded for r in rows]
                assert perf["input_tokens"] == sum(r.tokens for r in records if r is not None)
                assert perf["scored_tokens"] == sum(r.trained_tokens for r in records if r is not None)
                assert perf["optimizer_s"] > 0 and perf["phases_s"]["policy_backward"] > 0
                assert perf["phases_s"]["reference_forward"] > 0 and perf["phases_s"]["r3_read"] > 0
            _equal_metrics(actual, expected)
            results.append(expected)
        assert results[-1]["optim/update_outcome"] == "applied"
        # The rows carry a KL term and pinned routing (the probe, last, neither).
        assert all(result["train/kl_mean"] > 0 for result in results[:-1])
        assert all(result["train/routing_replay_pinned_tokens"] > 0 for result in results[:-1])
        _equal_state(candidate, baseline)
        assert candidate.iteration() == window + 1 == candidate.execution.optimizer_steps
    assert candidate.objective_identity == {**baseline.objective_identity, "trainer_backend": "framework-v1"}

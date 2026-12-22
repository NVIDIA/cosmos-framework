# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The framework trainer backend executes the OPD and language-NFT objectives exactly like the existing engine.

Both algorithms reach ``rl.trainer_backend`` through the shared GRPO builder (``OPDConfig`` and
``LanguageNFTConfig`` extend ``GRPOConfig``); until now nothing exercised that route, so a change in either
objective's reduction contract could break the framework backend silently.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.posttrain.algorithm.annotators.binary_outcome import binary_outcomes
from cosmos_framework.posttrain.algorithm.language_nft import make_objective as language_nft_objective
from cosmos_framework.posttrain.algorithm.opd import make_direct_objective
from cosmos_framework.posttrain.algorithm.primitives.objective import Objective
from cosmos_framework.posttrain.config.language_nft import LanguageNFTConfig
from cosmos_framework.posttrain.config.rl import OPDConfig
from cosmos_framework.posttrain.data.packer.decoder_only_llm import DecoderOnlyLLMDataPacker, shape_policy_input
from cosmos_framework.posttrain.integrations.framework_trainer.trainer import FrameworkTrainer
from cosmos_framework.posttrain.roles.trainer.factory import causal_trainer_type
from cosmos_framework.posttrain.roles.trainer.llm import CausalPolicyTrainer
from cosmos_framework.posttrain.schema import ObsBundle, Status, TeacherSignal, Trajectory, Transition

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

TOP_K = 5
# A sharpening temperature keeps the tiny random student from being near-uniform, so the OPD divergence and its
# gradients are well away from zero (the same device as tests/test_algorithm_opd_objective.py).
SHARPEN_TEMPERATURE = 0.01


def _trainer(
    backend: str, policy: torch.nn.Module, objective: Objective, *, grad_accum: int, **kwargs: Any
) -> CausalPolicyTrainer:
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.03)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 / (step + 1))
    return causal_trainer_type(backend)(
        policy, objective, optimizer, lr_scheduler=scheduler, grad_accum=grad_accum, max_grad_norm=0.7, **kwargs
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


def _run_window(
    backend: str, policy: torch.nn.Module, objective: Objective, chunks: list[list[Trajectory]]
) -> tuple[CausalPolicyTrainer, list[dict[str, Any]]]:
    trainer = _trainer(backend, policy, objective, grad_accum=len(chunks))
    results = [trainer.train(copy.deepcopy(chunk)) for chunk in chunks]
    assert results[-1]["optim/update_outcome"] == "applied"
    assert trainer.iteration() == 1
    return trainer, results


# ── OPD: direct top-k divergence against a teacher signal ─────────────────────────────────────────────────────


def _tiny_gpt2() -> tuple[torch.nn.Module, Any]:
    from transformers import GPT2Config, GPT2LMHeadModel

    from cosmos_framework.posttrain.data.packer import init_data_packer

    torch.manual_seed(11)
    # Dropout off: the trainers put the net in train mode, and two trainers consuming RNG differently would
    # otherwise see different forwards before any update.
    model = GPT2LMHeadModel(
        GPT2Config(
            n_layer=2,
            n_head=2,
            n_embd=32,
            vocab_size=50257,
            n_positions=64,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
        )
    )
    return model, init_data_packer("gpt2")


def _opd_trajectory(packer: Any, text: str, completion: str, index: int) -> Trajectory:
    ids = torch.tensor(packer.tokenizer(completion, add_special_tokens=False).input_ids, dtype=torch.long)  # [T]
    transition = Transition(
        obs=ObsBundle(representations={"prompt": text}, id=f"p{index}"),
        action=ids,
        policy_info={"completion_text": completion},
        done=True,
    )
    return Trajectory(transitions=[transition], id=f"g0_k{index}", group_id="g0", status=Status.COMPLETED)


def _attach_teacher(model: torch.nn.Module, packer: Any, trajectory: Trajectory, *, flip: bool) -> Trajectory:
    """A teacher drawn from the student's own top-k, reversed in rank order so the divergence is nonzero."""
    policy_input = shape_policy_input(trajectory.transitions[0], packer, 0)
    ids, mask = policy_input.input_ids, policy_input.logprob_masks
    with torch.no_grad():
        logits = model(torch.tensor(ids).unsqueeze(0)).logits[0] / SHARPEN_TEMPERATURE  # [L,V]
    scored = torch.log_softmax(logits[:-1], dim=-1)[torch.tensor(mask[:-1], dtype=torch.bool)]  # [n_scored,V]
    top = scored.topk(TOP_K, dim=-1)
    logprobs = top.values.flip(-1) if flip else top.values
    trajectory.transitions[0].targets = TeacherSignal(
        topk_ids=top.indices.contiguous(), topk_logprobs=logprobs.contiguous()
    )
    return trajectory


def _opd_chunks(model: torch.nn.Module, packer: Any) -> list[list[Trajectory]]:
    specs = [("3+4=", " seven exactly"), ("100+200=", " three hundred exactly now"), ("1+1=", " two")]
    rows = [
        _attach_teacher(model, packer, _opd_trajectory(packer, text, completion, i), flip=True)
        for i, (text, completion) in enumerate(specs)
    ]
    return [rows[:2], rows[2:]]


def test_opd_direct_objective_matches_existing_engine() -> None:
    model, packer = _tiny_gpt2()
    chunks = _opd_chunks(model, packer)
    objective = make_direct_objective(packer, temperature=SHARPEN_TEMPERATURE)
    baseline, expected = _run_window("posttrain", copy.deepcopy(model), objective, chunks)
    candidate, actual = _run_window("framework", model, objective, chunks)
    assert isinstance(candidate, FrameworkTrainer)
    for got, want in zip(actual, expected, strict=True):
        _equal_metrics(got, want)
    _equal_state(candidate, baseline)
    assert candidate.execution.optimizer_steps == candidate.iteration()


# ── language NFT: fixed global SUM/1000 over a complete mixed binary group ────────────────────────────────────


def _nft_packer() -> DecoderOnlyLLMDataPacker:
    packer = DecoderOnlyLLMDataPacker()
    packer.tokenizer = SimpleNamespace(pad_token_id=0)
    return packer


def _nft_model() -> torch.nn.Module:
    torch.manual_seed(17)
    return torch.nn.Sequential(torch.nn.Embedding(8, 4), torch.nn.Linear(4, 8))


def _nft_rows() -> list[Trajectory]:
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


def test_language_nft_objective_matches_existing_engine() -> None:
    config = LanguageNFTConfig(group_size=4, batch_per_replica=4, micro_batch_per_replica=1)
    chunks = [[row] for row in _nft_rows()]
    assert config.n_micro == len(chunks)
    model = _nft_model()
    baseline, expected = _run_window(
        "posttrain", copy.deepcopy(model), language_nft_objective(_nft_packer(), config), chunks
    )
    candidate, actual = _run_window("framework", model, language_nft_objective(_nft_packer(), config), chunks)
    assert isinstance(candidate, FrameworkTrainer)
    for got, want in zip(actual, expected, strict=True):
        _equal_metrics(got, want)
    _equal_state(candidate, baseline)
    assert baseline._denom_at_last_step == pytest.approx(1000.0)


def test_opd_and_language_nft_configs_accept_the_framework_backend() -> None:
    assert OPDConfig(trainer_backend="framework").trainer_backend == "framework"
    assert LanguageNFTConfig(trainer_backend="framework").trainer_backend == "framework"
    with pytest.raises(ValueError, match="trainer_backend"):
        OPDConfig(trainer_backend="other")

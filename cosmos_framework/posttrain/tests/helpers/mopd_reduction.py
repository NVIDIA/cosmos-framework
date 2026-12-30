# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Reference for the L0 accumulation and L1 Gloo tests: MOPD's ``seq-mean-token-mean`` reduction composes with the trainer's accumulation and DP.

The target is ``L = mean over non-empty episodes of (mean over that episode's scored tokens of the
per-token loss)``. The reference below computes it with one unbatched full-vocabulary forward per
episode and shares no reduction code with ``algorithm/opd.py``. Production runs (a) the whole batch
in one call, (b) uneven micro-batches folded the way ``LLMTrainer`` folds them (each chunk's
``loss * OBJECTIVE_WEIGHT_SUM`` backpropagated, one division by the summed weight), and (c) two gloo
ranks holding uneven shards, including a rank whose only row is an empty completion, with gradients
averaged as FSDP averages them. Every path must reproduce the reference gradient, and the reported
``OBJECTIVE_WEIGHT_SUM`` must be the DP-mean episode count, not a numerator.
"""

from __future__ import annotations

from typing import Any

import torch

from cosmos_framework.posttrain.config.mopd import ResolvedObjective
from cosmos_framework.posttrain.data.packer.decoder_only_llm import shape_policy_input
from cosmos_framework.posttrain.schema import ObsBundle, Status, TeacherSignal, Trajectory, Transition

K = 4
OBJECTIVES = {
    "sampled_token_pg": ResolvedObjective("sampled_token_pg", student_logprob_source="trainer", advantage_clip=5.0),
    "corrected_topk": ResolvedObjective("corrected_topk", top_k=K),
}
# Completions of different token lengths, plus one empty completion that no denominator may count.
_SPECS = [("1+1=", " two"), ("12+30=", " forty two exactly"), ("7*8=", " fifty six"), ("9-4=", ""), ("2^5=", " 32 ok")]


def tiny() -> tuple[Any, Any]:
    from transformers import GPT2Config, GPT2LMHeadModel

    from cosmos_framework.posttrain.data.packer import init_data_packer

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=50257, n_positions=64)).eval()
    return model, init_data_packer("gpt2")


def batch(packer: Any, name: str) -> list[Trajectory]:
    """Trajectories with a deterministic teacher signal of the payload ``name`` consumes."""
    generator = torch.Generator().manual_seed(1)
    out = []
    for index, (prompt, completion) in enumerate(_SPECS):
        ids = torch.tensor(packer.tokenizer(completion, add_special_tokens=False).input_ids, dtype=torch.long)
        transition = Transition(
            obs=ObsBundle(representations={"prompt": prompt}, id=f"p{index}"),
            action=ids,
            policy_info={"completion_text": completion},
            done=True,
        )
        n = len(ids)
        if n:
            if name == "sampled_token_pg":
                transition.targets = TeacherSignal(sampled_logprobs=-9.0 - 4.0 * torch.rand(n, generator=generator))
            else:
                support = torch.stack([torch.randperm(50257, generator=generator)[:K] for _ in range(n)])  # [n,K]
                teacher = torch.log_softmax(torch.randn(n, K + 1, generator=generator), dim=-1)[:, :K]  # mass < 1
                transition.targets = TeacherSignal(topk_ids=support, topk_logprobs=teacher)
        out.append(Trajectory(transitions=[transition], id=f"t{index}", group_id=f"g{index}", status=Status.COMPLETED))
    return out


def reference_loss(model: Any, packer: Any, trajectories: list[Trajectory], name: str) -> torch.Tensor:
    episode_losses = []
    for trajectory in trajectories:
        signal = trajectory.transitions[0].targets
        if signal is None:
            continue
        policy_input = shape_policy_input(trajectory.transitions[0], packer, 0)
        ids = torch.tensor(policy_input.input_ids)
        scored = torch.tensor(policy_input.logprob_masks[:-1], dtype=torch.bool)
        logprobs = torch.log_softmax(model(ids.unsqueeze(0)).logits[0, :-1].double(), dim=-1)[scored]  # [n,V]
        if name == "sampled_token_pg":
            current = logprobs.gather(-1, ids[1:][scored].unsqueeze(-1))[:, 0]  # [n]
            advantage = (signal.sampled_logprobs.double() - current.detach()).clamp(-5.0, 5.0)
            per_token = -advantage * current
        else:
            p = logprobs.gather(-1, signal.topk_ids).exp()  # [n,K]
            q = signal.topk_logprobs.double()
            per_token = (p * (p.log() - q) - p + q.exp()).sum(-1)
        episode_losses.append(per_token.mean())
    return torch.stack(episode_losses).mean()


def grads(model: Any) -> list[torch.Tensor]:
    return [parameter.grad.detach().clone() for parameter in model.parameters() if parameter.grad is not None]


def assert_grads_close(actual: list[torch.Tensor], expected: list[torch.Tensor]) -> None:
    assert len(actual) == len(expected) and expected
    scale = max(float(want.abs().max()) for want in expected)
    for got, want in zip(actual, expected, strict=True):
        # fp32 production against the fp64 reference: tolerance relative to the gradient's scale.
        torch.testing.assert_close(got.double(), want.double(), rtol=2e-4, atol=1e-5 * scale)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Single-process MOPD gradient checks against the independent full-vocabulary reference."""

from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from cosmos_framework.posttrain.algorithm.mopd.objectives import (  # noqa: E402
    CHUNK_ROWS,
    chunked_support_logprobs,
    make_mopd_objective,
    make_sampled_pg_per_token,
)
from cosmos_framework.posttrain.algorithm.opd import ScoredBatch  # noqa: E402
from cosmos_framework.posttrain.algorithm.primitives.objective import (  # noqa: E402
    OBJECTIVE_WEIGHT_SUM,
    Reduction,
    normalization_scale,
)
from cosmos_framework.posttrain.algorithm.primitives.objective import backward as trainer_backward  # noqa: E402
from cosmos_framework.posttrain.schema import TeacherSignal  # noqa: E402
from cosmos_framework.posttrain.tests.helpers import mopd_reduction as reference  # noqa: E402


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("name", sorted(reference.OBJECTIVES))
def test_whole_batch_and_uneven_microbatches_match_the_episode_mean_reference(name: str) -> None:
    pytest.importorskip("transformers")
    model, packer = reference.tiny()
    batch = reference.batch(packer, name)
    objective = make_mopd_objective(packer, reference.OBJECTIVES[name], temperature=1.0)
    assert objective.reduction is Reduction.TOKEN_SUM

    model.zero_grad()
    expected_loss = reference.reference_loss(model, packer, batch, name)
    expected_loss.backward()
    expected = reference.grads(model)

    model.zero_grad()
    loss, metrics = objective.fn(model, batch)
    assert metrics[OBJECTIVE_WEIGHT_SUM] == 4.0  # four non-empty episodes on the one rank
    assert metrics["opd_n"] == 4
    assert loss.item() == pytest.approx(expected_loss.item(), rel=2e-5, abs=1e-6)
    loss.backward()
    reference.assert_grads_close(reference.grads(model), expected)

    for chunks in ([batch[:1], batch[1:]], [batch[:3], batch[3:]]):  # the second chunk of the latter is 1 empty + 1
        model.zero_grad()
        weight = 0.0
        for chunk in chunks:
            loss, metrics = objective.fn(model, chunk)
            trainer_backward(loss, objective.reduction, len(chunks), metrics[OBJECTIVE_WEIGHT_SUM])
            weight += float(metrics[OBJECTIVE_WEIGHT_SUM])
        assert weight == 4.0
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(normalization_scale(weight))
        reference.assert_grads_close(reference.grads(model), expected)


@pytest.mark.L0
@pytest.mark.CPU
def test_rollout_source_replaces_only_the_score_inside_the_advantage() -> None:
    # Span two chunks. A trainer-sourced advantage here would vanish because q equals the student.
    n = CHUNK_ROWS + 1
    logits = torch.randn(n, 9, generator=torch.Generator().manual_seed(3), requires_grad=True)  # [N,V]
    sampled = logits.detach().argmax(-1)  # [N]
    current = logits.log_softmax(-1).gather(-1, sampled[:, None])[:, 0]  # [N]
    teacher = current.detach()
    gap = torch.linspace(0.0, 2.0, n)
    scored = ScoredBatch(logits, sampled, [TeacherSignal(sampled_logprobs=teacher)], [n], teacher - gap, logits.device)
    objective = make_sampled_pg_per_token(1.0, "rollout")
    values, _ = objective(scored)
    expected = -gap.clamp_max(1.0) * current
    torch.testing.assert_close(values, expected)
    torch.testing.assert_close(torch.autograd.grad(values.sum(), logits), torch.autograd.grad(expected.sum(), logits))
    with pytest.raises(ValueError, match="rollout_logprobs"):
        objective(replace(scored, rollout_logprobs=None))


@pytest.mark.L0
@pytest.mark.CPU
def test_fp32_support_gradient_crosses_chunks_and_accumulates_repeated_ids() -> None:
    rng = torch.Generator().manual_seed(73)
    logits = (82 + torch.randn(CHUNK_ROWS + 1, 41, generator=rng)).requires_grad_()
    ids = torch.randint(logits.size(1), (len(logits), 6), generator=rng)
    ids[:, -1] = ids[:, 0]
    for support in (ids[:, :1], ids):
        selected = chunked_support_logprobs(logits, support)
        expected = logits.gather(1, support) - logits.logsumexp(1, keepdim=True)
        grad = torch.randn(selected.shape, generator=rng)
        torch.testing.assert_close(selected, expected)
        torch.testing.assert_close(
            torch.autograd.grad(selected, logits, grad), torch.autograd.grad(expected, logits, grad)
        )

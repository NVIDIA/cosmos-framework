# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""``train_order="lpt_token_budget"`` changes per-microstep composition, never the optimizer-step gradient.

Under ``Reduction.TOKEN_SUM`` with deferred normalisation, microstep ``j`` on rank ``r`` returns
``N_rj / D_j`` with ``D_j`` the DP mean of the unit counts; ``objective.backward`` recovers ``N_rj``,
the trainer divides once by ``Σ_j D_j`` and FSDP averages over ranks, so the step gradient is
``Σ ∇N / Σ n`` over the step's rows whatever the (micro, rank) placement. ``Reduction.MEAN`` does not
compose that way, which is why ``require_composition_invariant_reduction`` refuses it.
"""

from __future__ import annotations

import itertools
import random
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.posttrain.algorithm.primitives.objective import (
    OBJECTIVE_WEIGHT_SUM,
    Objective,
    Reduction,
    backward,
    normalization_scale,
)
from cosmos_framework.posttrain.algorithm.primitives.policy_gradient import (
    FIXED_RESPONSE_POLICY_GRADIENT_LOSS_TYPE,
    POLICY_GRADIENT_LOSS_TYPES,
    reduce_policy_gradient_loss,
)
from cosmos_framework.posttrain.entrypoints.grpo import require_composition_invariant_reduction
from cosmos_framework.posttrain.roles.trainer import LLMTrainer
from cosmos_framework.posttrain.workers.dispatch import partition_train_rows

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_ORDERS: tuple[str, ...] = ("canonical", "length_snake", "lpt_token_budget")
_LOSS_TYPES: tuple[str, ...] = (*POLICY_GRADIENT_LOSS_TYPES, FIXED_RESPONSE_POLICY_GRADIENT_LOSS_TYPE)
_N_MINI = 2
_MAX_RESPONSE_LENGTH = 64


def _rows(n: int, seed: int) -> list[SimpleNamespace]:
    """Single-turn rows with a boundary token count and a per-row scalar feature."""
    rng = random.Random(seed)
    return [
        SimpleNamespace(
            id=f"t{i:03d}",
            group_id=f"p{i // 4:04d}",
            feature=rng.uniform(0.5, 1.5),
            transitions=[
                SimpleNamespace(
                    policy_info={"completion_boundary": {"full_sequence_token_count": rng.randint(1, 40)}},
                    recorded=None,
                )
            ],
        )
        for i in range(n)
    ]


def _tokens(row: SimpleNamespace) -> int:
    return int(row.transitions[0].policy_info["completion_boundary"]["full_sequence_token_count"])


def _chunk_loss(theta: torch.Tensor, rows: list[SimpleNamespace], loss_type: str) -> tuple[torch.Tensor, int]:
    """One rank's microstep numerator and unit count through the real ``reduce_policy_gradient_loss``.

    Row ``i`` contributes ``θ·feature_i`` on each of its ``tok_i`` tokens. An empty bin mirrors the
    GRPO empty-shard path (``algorithm/grpo.py``): a zero-weight loss and zero units.
    """
    if not rows:
        return theta.sum() * 0.0, 0  # []
    counts = torch.tensor([_tokens(row) for row in rows], dtype=torch.long)  # [B]
    per_token = torch.cat(
        [theta * torch.full((_tokens(row),), row.feature, dtype=torch.float64) for row in rows]
    )  # [N]
    return reduce_policy_gradient_loss(per_token, counts, loss_type, max_response_length=_MAX_RESPONSE_LENGTH)


def _step_gradients(
    rows: list[SimpleNamespace],
    *,
    order: str,
    dp_world: int,
    n_micro: int,
    loss_type: str,
    reduction: Reduction,
) -> list[torch.Tensor]:
    """The FSDP-averaged gradient of each optimizer step, simulating ``dp_world`` ranks in one process.

    Each simulated rank holds its own leaf ``θ``; ``D_j`` is the mean of the ranks' unit counts
    (``rank_mean_count``); ``objective.backward`` and the trainer's one ``normalization_scale`` over the
    accumulated divisor (``roles/trainer/llm.py``) run as in production; the rank gradients are then
    averaged, as FSDP's reduce-scatter does. A microstep with no row on any rank fails the
    simulation instead of contributing zero: every production objective raises "got an empty batch"
    there (``algorithm/grpo.py``, ``algorithm/opd.py``, ``algorithm/language_nft.py``).
    """
    slots = partition_train_rows(rows, dp_world=dp_world, n_mini=_N_MINI, n_micro=n_micro, train_order=order)
    gradients: list[torch.Tensor] = []
    for mini in range(_N_MINI):
        thetas = [torch.tensor([0.7], dtype=torch.float64, requires_grad=True) for _ in range(dp_world)]
        denom_accum = 0.0
        for micro in range(n_micro):
            step = mini * n_micro + micro
            if not any(slots[step * dp_world + rank] for rank in range(dp_world)):
                raise AssertionError(
                    f"{order}: microstep {micro} of optimizer step {mini} is empty on every rank "
                    f"(dp_world={dp_world}, n_micro={n_micro}); production objectives raise on it"
                )
            chunks = [_chunk_loss(thetas[rank], slots[step * dp_world + rank], loss_type) for rank in range(dp_world)]
            denom = sum(units for _, units in chunks) / dp_world
            for numerator, _ in chunks:
                backward(numerator * normalization_scale(denom), reduction, n_micro, denom)
            denom_accum += denom
        rank_gradients = []
        for theta in thetas:
            assert theta.grad is not None
            grad = theta.grad.detach().clone()  # [1]
            if n_micro > 1 and reduction is Reduction.TOKEN_SUM:
                grad.mul_(normalization_scale(denom_accum))
            rank_gradients.append(grad)
        gradients.append(torch.stack(rank_gradients).mean(dim=0))  # [1]
    return gradients


def _configs() -> list[tuple[int, int, int]]:
    """(dp_world, n_micro, n_rows): an even batch, and one that leaves some canonical ranks short or empty."""
    return [
        (dp_world, n_micro, n_rows)
        for dp_world, n_micro in itertools.product((1, 2, 3, 4), (1, 2, 4))
        for n_rows in (_N_MINI * n_micro * dp_world * 2, _N_MINI * n_micro * 3)
    ]


def test_lpt_token_budget_step_gradient_matches_canonical() -> None:
    max_rel = 0.0
    for (dp_world, n_micro, n_rows), loss_type in itertools.product(_configs(), _LOSS_TYPES):
        rows = _rows(n_rows, seed=dp_world * 100 + n_micro * 10 + n_rows)
        by_order = {
            order: _step_gradients(
                rows,
                order=order,
                dp_world=dp_world,
                n_micro=n_micro,
                loss_type=loss_type,
                reduction=Reduction.TOKEN_SUM,
            )
            for order in _ORDERS
        }
        for order in ("length_snake", "lpt_token_budget"):
            for mini, (got, want) in enumerate(zip(by_order[order], by_order["canonical"], strict=True)):
                assert want.abs().item() > 0.0
                max_rel = max(max_rel, ((got - want).abs() / want.abs()).item())
                assert torch.allclose(got, want, rtol=1e-12, atol=0.0), (
                    f"{order} step {mini} gradient {got.item()!r} != canonical {want.item()!r} "
                    f"(dp_world={dp_world}, n_micro={n_micro}, n_rows={n_rows}, loss_type={loss_type})"
                )


def test_simulation_rejects_an_all_rank_empty_microstep(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _rows(4, seed=0)

    def front_to_back(items: list[SimpleNamespace], **_: object) -> list[list[SimpleNamespace]]:
        # The pre-fix layout at dp_world=2, n_micro=2: each step's rows fill microstep 0 first.
        return [[items[0]], [items[1]], [], [], [items[2]], [items[3]], [], []]

    monkeypatch.setattr(
        "cosmos_framework.posttrain.tests.test_algorithm_train_order_invariance.partition_train_rows", front_to_back
    )
    with pytest.raises(AssertionError, match="microstep 1 of optimizer step 0 is empty on every rank"):
        _step_gradients(
            rows,
            order="lpt_token_budget",
            dp_world=2,
            n_micro=2,
            loss_type=_LOSS_TYPES[0],
            reduction=Reduction.TOKEN_SUM,
        )


def test_composition_sensitive_reduction_is_refused() -> None:
    differing: list[tuple[int, int, int, str]] = []
    for (dp_world, n_micro, n_rows), loss_type in itertools.product(_configs(), _LOSS_TYPES):
        rows = _rows(n_rows, seed=dp_world * 100 + n_micro * 10 + n_rows)
        canonical, lpt = (
            _step_gradients(
                rows, order=order, dp_world=dp_world, n_micro=n_micro, loss_type=loss_type, reduction=Reduction.MEAN
            )
            for order in ("canonical", "lpt_token_budget")
        )
        if not all(torch.allclose(a, b, rtol=1e-12, atol=0.0) for a, b in zip(canonical, lpt, strict=True)):
            differing.append((dp_world, n_micro, n_rows, loss_type))
    # MEAN divides each microstep by its own composition-dependent divisor, so moving rows between
    # microsteps moves the gradient.
    assert differing
    with pytest.raises(RuntimeError, match="token_sum"):
        require_composition_invariant_reduction("lpt_token_budget", ["token_sum", "mean"])
    require_composition_invariant_reduction("lpt_token_budget", ["token_sum", "token_sum"])
    require_composition_invariant_reduction("canonical", ["mean"])
    require_composition_invariant_reduction("length_snake", ["mean"])
    # Token-budget packing regroups rows into microsteps the same way, so it needs the same reduction.
    with pytest.raises(RuntimeError, match="token_pack.*requires"):
        require_composition_invariant_reduction("token_pack", ["token_sum", "mean"])
    require_composition_invariant_reduction("token_pack", ["token_sum", "token_sum"])


def _row_objective(model: torch.nn.Module, batch: list[tuple[list[float], int]]) -> tuple[torch.Tensor, dict]:
    """A TOKEN_SUM objective whose rows differ in input and token count: ``N = Σ tok·model(x)``, ``n = Σ tok``."""
    weight = float(sum(tokens for _, tokens in batch))
    if not batch:
        numerator = model(torch.zeros(1, 2)).sum() * 0.0  # []
    else:
        inputs = torch.tensor([features for features, _ in batch])  # [B, 2]
        tokens = torch.tensor([float(tokens) for _, tokens in batch])  # [B]
        numerator = (model(inputs).squeeze(-1) * tokens).sum()  # []
    return numerator / max(weight, 1.0), {"loss": float(numerator.detach()), OBJECTIVE_WEIGHT_SUM: weight}


def _trainer(grad_accum: int) -> tuple[LLMTrainer, torch.nn.Module]:
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 1)
    trainer = LLMTrainer(
        model,
        Objective(_row_objective, reduction=Reduction.TOKEN_SUM),
        torch.optim.SGD(model.parameters(), lr=0.5),
        grad_accum=grad_accum,
    )
    return trainer, model


def test_llm_trainer_step_is_microstep_composition_invariant() -> None:
    a: tuple[list[float], int] = ([1.0, -0.5], 7)
    b: tuple[list[float], int] = ([0.25, 2.0], 3)
    c: tuple[list[float], int] = ([-1.5, 0.75], 11)
    d: tuple[list[float], int] = ([0.5, 0.5], 2)
    results: list[list[torch.Tensor]] = []
    for chunks in ([[a, b], [c, d]], [[a, d], [b, c]]):
        trainer, model = _trainer(grad_accum=2)
        before = [parameter.detach().clone() for parameter in model.parameters()]
        outcomes = [trainer.train(chunk)["optim/update_outcome"] for chunk in chunks]
        assert outcomes == ["accumulating", "applied"]
        after = [parameter.detach().clone() for parameter in model.parameters()]
        assert any(not torch.equal(x, y) for x, y in zip(before, after, strict=True))
        results.append(after)
    canonical, lpt = results
    for x, y in zip(canonical, lpt, strict=True):
        torch.testing.assert_close(x, y)

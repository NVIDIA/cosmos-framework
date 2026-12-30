# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""``GRPOConfig.train_order``, its deprecated ``balance_train_samples`` spelling, and the dispatch
arguments the GRPO loop derives from them."""

from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.posttrain.config.rl import GRPOConfig
from cosmos_framework.posttrain.entrypoints.grpo import train_dispatch_kwargs
from cosmos_framework.posttrain.tests.test_workers_train_order import _a25_partition_train_rows
from cosmos_framework.posttrain.workers.dispatch import partition_train_rows, select_chunk


@pytest.mark.L0
@pytest.mark.CPU
def test_grpo_train_order_resolution() -> None:
    assert GRPOConfig().resolved_train_order == "length_snake"
    assert GRPOConfig(balance_train_samples=False).resolved_train_order == "canonical"
    assert GRPOConfig(train_order="canonical").resolved_train_order == "canonical"
    assert GRPOConfig(balance_train_samples=False, train_order="length_snake").resolved_train_order == "length_snake"
    with pytest.raises(ValueError, match="rl.train_order"):
        GRPOConfig(train_order="episode_shuffle")
    with pytest.raises(ValueError, match="rl.train_order"):
        GRPOConfig(train_order=3)  # type: ignore[arg-type]
    budgeted = GRPOConfig(train_order="lpt_token_budget", train_token_budget=8192)
    assert budgeted.resolved_train_order == "lpt_token_budget"
    assert budgeted.train_token_budget == 8192
    assert GRPOConfig(train_order="lpt_token_budget").train_token_budget is None
    for bad in (0, -1, True, 8192.0):
        with pytest.raises(ValueError, match="rl.train_token_budget"):
            GRPOConfig(train_order="lpt_token_budget", train_token_budget=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rl.train_token_budget"):
        GRPOConfig(train_token_budget=8192)
    with pytest.raises(ValueError, match="rl.train_token_budget"):
        GRPOConfig(train_order="length_snake", train_token_budget=8192)


def _boundary_rows(n: int) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            id=f"t{i:03d}",
            group_id=f"p{i // 4:04d}",
            transitions=[
                SimpleNamespace(
                    policy_info={"completion_boundary": {"full_sequence_token_count": (i * 37) % 23 + 1}},
                    recorded=None,
                )
            ],
        )
        for i in range(n)
    ]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("balance", [True, False])
def test_train_dispatch_kwargs_select_the_legacy_rows(balance: bool) -> None:
    rl = GRPOConfig(
        batch_per_replica=16,
        mini_batch_per_replica=8,
        micro_batch_per_replica=4,
        certified_deterministic_forward=True,
        balance_train_samples=balance,
    )
    assert (rl.n_mini, rl.n_micro) == (2, 2)
    kwargs = train_dispatch_kwargs(rl)
    expected: dict[str, Any] = {"n_mini": 2, "n_micro": 2}
    if balance:
        expected["train_order"] = "length_snake"
    assert kwargs == expected

    rows = _boundary_rows(16)
    dp_world = 2
    frozen = _a25_partition_train_rows(
        rows, dp_world=dp_world, n_mini=2, n_micro=2, balance_train_samples=rl.balance_train_samples
    )
    for mini in range(2):
        for micro in range(2):
            for dp_rank in range(dp_world):
                got = select_chunk(rows, mini=mini, micro=micro, dp_rank=dp_rank, dp_world=dp_world, **kwargs)
                assert got == frozen[(mini * 2 + micro) * dp_world + dp_rank]


@pytest.mark.L0
@pytest.mark.CPU
def test_train_dispatch_kwargs_carry_the_token_budget() -> None:
    shape: dict[str, Any] = dict(
        batch_per_replica=16, mini_batch_per_replica=8, micro_batch_per_replica=4, certified_deterministic_forward=True
    )
    rl = GRPOConfig(**shape, train_order="lpt_token_budget", train_token_budget=8192)
    assert train_dispatch_kwargs(rl) == {
        "n_mini": 2,
        "n_micro": 2,
        "train_order": "lpt_token_budget",
        "train_token_budget": 8192,
        "expected_rows": 16,
    }
    assert train_dispatch_kwargs(GRPOConfig(**shape, train_order="lpt_token_budget")) == {
        "n_mini": 2,
        "n_micro": 2,
        "train_order": "lpt_token_budget",
        "expected_rows": 16,
    }
    rows = _boundary_rows(16)
    kwargs = train_dispatch_kwargs(rl)
    slots = partition_train_rows(
        rows, dp_world=2, n_mini=2, n_micro=2, train_order="lpt_token_budget", train_token_budget=8192
    )
    for mini in range(2):
        for micro in range(2):
            for dp_rank in range(2):
                got = select_chunk(rows, mini=mini, micro=micro, dp_rank=dp_rank, dp_world=2, **kwargs)
                assert got == slots[(mini * 2 + micro) * 2 + dp_rank]


@pytest.mark.L0
@pytest.mark.CPU
def test_train_dispatch_kwargs_explicit_train_order_wins_over_the_deprecated_flag() -> None:
    rl = GRPOConfig(
        batch_per_replica=16,
        mini_batch_per_replica=8,
        micro_batch_per_replica=4,
        certified_deterministic_forward=True,
        train_order="canonical",
        balance_train_samples=True,
    )
    assert train_dispatch_kwargs(rl) == {"n_mini": 2, "n_micro": 2}


@pytest.mark.L0
@pytest.mark.CPU
def test_train_dispatch_kwargs_refuse_a_short_lpt_token_budget_batch() -> None:
    # Eight trajectories configured, one aborted: the GRPO loop hands the train edge seven rows.
    rl = GRPOConfig(
        group_size=4,
        batch_per_replica=8,
        micro_batch_per_replica=2,
        certified_deterministic_forward=True,
        train_order="lpt_token_budget",
    )
    assert (rl.n_mini, rl.n_micro) == (1, 4)
    kwargs = train_dispatch_kwargs(rl)
    assert kwargs["expected_rows"] == 8
    rows = _boundary_rows(8)
    for micro in range(4):
        for dp_rank in range(2):
            with pytest.raises(ValueError, match="got 7 rows, but the configured batch holds 8"):
                select_chunk(rows[:7], mini=0, micro=micro, dp_rank=dp_rank, dp_world=2, **kwargs)
    with pytest.raises(ValueError, match="got 7 rows, but the configured batch holds 8"):
        partition_train_rows(rows[:7], dp_world=2, **kwargs)
    assert len(partition_train_rows(rows, dp_world=2, **kwargs)) == 8
    # The orders that already refuse by shape do not receive the count.
    for order in ("canonical", "length_snake"):
        other = GRPOConfig(group_size=4, batch_per_replica=8, micro_batch_per_replica=2, train_order=order)
        assert "expected_rows" not in train_dispatch_kwargs(other)

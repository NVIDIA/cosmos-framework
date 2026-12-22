# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Token-budget planning preserves updates and coordinates the work of data lanes."""

import random
from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.posttrain.workers.token_batching import (
    TokenBatchDescriptor,
    partition_token_rows,
    select_token_chunk,
    token_batch_plan,
    token_partition_slot,
    token_partition_slots,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _rows(lengths: list[int]) -> list[Any]:
    return [
        SimpleNamespace(
            id=f"{i:04d}",
            group_id="g",
            length=length,
            transitions=[SimpleNamespace(policy_info={"completion_boundary": {"full_sequence_token_count": length}})],
        )
        for i, length in enumerate(lengths)
    ]


def test_two_pointer_rounds_have_independent_snake_directions() -> None:
    rows = _rows(list(range(20, 8, -1)))
    (steps,) = token_batch_plan(rows, n_mini=1, dp_world=2, token_budget=60)
    assert [[[row.length for row in pack] for pack in step] for step in steps] == [
        [[20, 10, 17, 11], [19, 9, 18, 12]],
        [[16, 13], [15, 14]],
    ]


@pytest.mark.parametrize("lanes", [1, 2, 8])
def test_budget_coverage_optimizer_membership_and_dispatch(lanes: int) -> None:
    rng = random.Random(42)
    # The second optimizer mini needs more microsteps than the first.
    rows = _rows([rng.randint(1, 12) for _ in range(24)] + [rng.randint(40, 64) for _ in range(24)])
    shuffled = list(rows)
    rng.shuffle(shuffled)
    plan = token_batch_plan(shuffled, n_mini=2, dp_world=lanes, token_budget=64)
    assert plan == token_batch_plan(rows, n_mini=2, dp_world=lanes, token_budget=64)
    assert len(plan[1]) > len(plan[0])
    counts = tuple(len(steps) for steps in plan)
    slots = partition_token_rows(rows, n_mini=2, dp_world=lanes, train_token_budget=64)
    for mini, steps in enumerate(plan):
        seen = []
        for micro, packs in enumerate(steps):
            assert len(packs) == lanes
            assert any(packs)
            for rank, pack in enumerate(packs):
                assert sum(row.length for row in pack) <= 64
                selected = select_token_chunk(
                    shuffled,
                    mini=mini,
                    micro=micro,
                    n_mini=2,
                    n_micro=len(steps),
                    dp_rank=rank,
                    dp_world=lanes,
                    train_token_budget=64,
                    packing_micro_counts=counts,
                )
                assert selected == pack
                assert token_partition_slots(
                    packing_micro_counts=counts, n_mini=2, n_micro=len(steps), mini=mini, micro=micro
                ) == sum(counts)
                slot = token_partition_slot(packing_micro_counts=counts, mini=mini, micro=micro)
                assert slots[slot * lanes + rank] == pack
                seen.extend(row.id for row in pack)
        assert sorted(seen) == [row.id for row in rows[mini * 24 : (mini + 1) * 24]]


def test_partial_microstep_preserves_empty_lanes() -> None:
    (steps,) = token_batch_plan(_rows([32, 32, 32]), n_mini=1, dp_world=2, token_budget=32)
    assert sorted(len(pack) for pack in steps[-1]) == [0, 1]


@pytest.mark.parametrize("lengths", [[33], [40, 35, 33], [40, 35, 33, 32, 16, 8, 1]])
@pytest.mark.parametrize("lanes", [1, 2, 4])
def test_oversized_samples_run_alone_without_losing_rows(lengths: list[int], lanes: int) -> None:
    rows = _rows(lengths)
    (steps,) = token_batch_plan(rows, n_mini=1, dp_world=lanes, token_budget=32)
    seen = []
    for packs in steps:
        assert len(packs) == lanes and any(packs)
        for pack in packs:
            if sum(row.length for row in pack) > 32:
                assert len(pack) == 1 and pack[0].length > 32
            seen.extend(row.id for row in pack)
    assert sorted(seen) == [row.id for row in rows]
    assert steps[0][0] == [rows[0]]


def test_token_budget_config_requires_packing_and_owns_micro_sizing() -> None:
    from cosmos_framework.posttrain.config.rl import GRPOConfig

    config = GRPOConfig(train_order="token_pack", sequence_packing=True, train_token_budget=32768)
    assert config.resolved_train_order == "token_pack" and config.train_token_budget == 32768
    for packing, micro in ((False, 0), (True, 2)):
        with pytest.raises(ValueError, match="requires sequence_packing"):
            GRPOConfig(
                train_order="token_pack",
                train_token_budget=32768,
                sequence_packing=packing,
                micro_batch_per_replica=micro,
            )
    with pytest.raises(ValueError, match="requires a positive train_token_budget"):
        GRPOConfig(train_order="token_pack", sequence_packing=True)
    for budget in (0, -1, True):
        with pytest.raises(ValueError, match="positive int"):
            GRPOConfig(train_order="token_pack", sequence_packing=True, train_token_budget=budget)
    with pytest.raises(ValueError, match="train_token_budget requires"):
        GRPOConfig(train_order="canonical", train_token_budget=32768)


def test_leader_plan_counts_and_slices_match_selection() -> None:
    from cosmos_framework.posttrain.workers.ray import _HostImpl

    host = _HostImpl.__new__(_HostImpl)
    rows = _rows([2] * 8 + [31] * 8)
    descriptors = [TokenBatchDescriptor(row.id, row.group_id, row.length, i) for i, row in enumerate(rows)]
    counts, slots = host.plan_token_metadata(2, 2, 32, descriptors[1::2], descriptors[::2])
    assert counts == (1, 4)
    expected = [
        select_token_chunk(
            rows, mini=mini, micro=micro, n_mini=2, n_micro=count, dp_rank=rank, dp_world=2, train_token_budget=32
        )
        for mini, count in enumerate(counts)
        for micro in range(count)
        for rank in range(2)
    ]
    assert [[rows[row.row_ref] for row in pack] for pack in slots] == expected
    assert host.partition_token_metadata(slots) == slots
    assert host.partition_token_metadata([rows]) == rows


def test_token_partition_rejects_mismatched_windows_and_agent_modes() -> None:
    kw: dict[str, Any] = dict(packing_micro_counts=(1, 2), n_mini=2, n_micro=2, mini=1, micro=0)
    with pytest.raises(ValueError, match="microstep count"):
        token_partition_slots(**{**kw, "n_micro": 1})
    for option in ("balance", "shuffle"):
        with pytest.raises(ValueError, match="agent balancing"):
            invalid: dict[str, Any] = {**kw, option: True}
            token_partition_slots(**invalid)


@pytest.mark.parametrize("method", ["train", "compute_old_logprobs"])
@pytest.mark.parametrize("context_parallel", [1, 2])
def test_local_token_profile_selects_packs_and_consumes_routing_kwargs(
    monkeypatch: pytest.MonkeyPatch, method: str, context_parallel: int
) -> None:
    import torch.distributed as dist

    from cosmos_framework.posttrain.workers.worker_group import WorkerGroup

    class BatchReceiver:
        def train(self, batch: list[Any]) -> list[Any]:
            return batch

        def compute_old_logprobs(self, batch: list[Any]) -> list[Any]:
            return batch

    # CP1 exercises eager execution; CP2 models two torchrun data lanes sharing
    # each pack between adjacent CP ranks.
    monkeypatch.setattr(dist, "is_initialized", lambda: context_parallel > 1)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    worker = WorkerGroup(
        "policy",
        "trainer",
        body=BatchReceiver(),
        ranks=4 if context_parallel > 1 else 1,
        model_parallelism=(1, 4) if context_parallel > 1 else None,
        context_parallel=context_parallel,
        dispatch_profile="grpo_token_packing",
    )
    rows = _rows([2] * 8 + [31] * 8)
    counts = worker.plan_token_batches(rows, n_mini=2, token_budget=32)
    lanes = 2 if context_parallel > 1 else 1
    assert counts == (1, 8 // lanes)
    expected = token_batch_plan(rows, n_mini=2, dp_world=lanes, token_budget=32)
    for rank in range(lanes * context_parallel):
        monkeypatch.setattr(dist, "get_rank", lambda: rank)
        for mini, count in enumerate(counts):
            for micro in range(count):
                result = getattr(worker, method)(
                    rows,
                    mini=mini,
                    micro=micro,
                    n_mini=2,
                    n_micro=count,
                    train_token_budget=32,
                    packing_micro_counts=counts,
                    ahead_pass=method == "compute_old_logprobs",
                ).result()
                assert result == expected[mini][micro][rank // context_parallel]

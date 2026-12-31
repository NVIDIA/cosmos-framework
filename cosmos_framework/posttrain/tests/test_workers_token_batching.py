# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Token-budget planning preserves updates and coordinates the work of data lanes."""

import random
from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.posttrain.workers.token_batching import (
    TokenBatchDescriptor,
    agent_slots,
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


@pytest.mark.parametrize("method", ["train", "compute_old_logprobs", "compute_reference_logprobs"])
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

        def compute_reference_logprobs(self, batch: list[Any]) -> list[Any]:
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
                    ahead_pass=method != "train",
                ).result()
                assert result == expected[mini][micro][rank // context_parallel]


def test_ffd_preserves_mini_membership_budget_and_deterministic_ties() -> None:
    from cosmos_framework.posttrain.config.rl import GRPOConfig

    with pytest.raises(ValueError, match="token_pack_strategy"):
        GRPOConfig(
            train_order="token_pack", sequence_packing=True, train_token_budget=12, token_pack_strategy="unknown"
        )
    rows = _rows([13, 8, 7, 5, 4, 4, 6, 6, 6, 6, 6, 6])
    for world in (1, 2, 4, 8):
        packed = token_batch_plan(rows[::-1], 2, world, 12, strategy="ffd")
        assert packed == token_batch_plan(rows, 2, world, 12, strategy="ffd")
        for mini, steps in enumerate(packed):
            expected = rows[mini * 6 : (mini + 1) * 6]
            contents = []
            for step in steps:
                assert len(step) == world and any(step)
                for pack in step:
                    assert len(pack) <= 1 or sum(row.length for row in pack) <= 12
                    contents.extend(pack)
            assert sorted(row.id for row in contents) == [row.id for row in expected]
    first, _ = token_batch_plan(rows, 2, 1, 12, strategy="ffd")
    assert [[r.length for r in step[0]] for step in first] == [[13], [8, 4], [7, 5], [4]]
    # One large bin is split twice to fill three lanes, not padded while splits are possible.
    (split,) = token_batch_plan(_rows([5, 4, 3, 2, 1]), 1, 3, 16, strategy="ffd")
    assert len(split) == 1 and all(split[0])
    (balanced,) = token_batch_plan(_rows([10, 9, 8, 7]), 1, 2, 10, strategy="ffd")
    assert [sum(pack[0].length for pack in lane) for lane in zip(*balanced, strict=True)] == [17, 17]


def test_ffd_flops_groups_intact_packs_by_unpadded_document_work() -> None:
    rows = _rows([16, 13, 12, 10, 7, 6, 5, 4, 3, 2, 1, 1] * 2)
    for lanes in (2, 3, 16):
        plan = token_batch_plan(rows, 2, lanes, 16, strategy="ffd_flops", alignment=4)
        assert plan == token_batch_plan(rows[::-1], 2, lanes, 16, strategy="ffd_flops", alignment=4)
        baseline = token_batch_plan(rows, 2, lanes, 16, strategy="ffd", alignment=4)
        for steps, original in zip(plan, baseline, strict=True):
            assert sorted(tuple(r.id for r in p) for step in steps for p in step) == sorted(
                tuple(r.id for r in p) for step in original for p in step
            )
            costs = [[sum(r.length**2 for r in p) for p in step] for step in steps]
            assert all(len(step) == lanes and any(step) for step in costs)
            assert all(min(prev) >= max(nxt) for prev, nxt in zip(costs, costs[1:], strict=False))


def test_recorded_plan_joins_reordered_teacher_rows_once_and_rejects_drift() -> None:
    rows = _rows([33, 21, 14, 10, 9, 8, 4])
    for strategy in ("long_short", "ffd", "ffd_flops"):
        (steps,) = token_batch_plan(rows, 1, 3, 32, strategy=strategy)
        params: dict[str, Any] = dict(
            n_mini=1, dp_world=3, train_token_budget=32, token_pack_strategy=strategy, recorded_slots=agent_slots(steps)
        )
        expected = [p for step in steps for p in step]
        assert partition_token_rows(rows[::-1], **params) == expected
        for micro, step in enumerate(steps):
            for lane, pack in enumerate(step):
                assert (
                    select_token_chunk(
                        rows[::-1],
                        mini=0,
                        micro=micro,
                        n_micro=len(steps),
                        dp_rank=lane,
                        packing_micro_counts=(len(steps),),
                        **params,
                    )
                    == pack
                )
        for invalid in (rows[1:], rows + rows[:1], rows + [_rows([1] * 8)[-1]], _rows([1] * len(rows))):
            with pytest.raises(ValueError, match="agent"):
                partition_token_rows(invalid, **params)


def test_document_alignment_preserves_raw_lengths_and_charges_physical_slots() -> None:
    # A real 164149 pack fits the logical budget but would exceed it after boundary alignment.
    rows = _rows([112385, 74773, 74837])
    budget = 262144
    for strategy in ("long_short", "ffd", "ffd_flops"):
        (logical,) = token_batch_plan(rows, 1, 1, budget, strategy=strategy)
        assert len(logical) == 1
        (steps,) = token_batch_plan(rows, 1, 1, budget, strategy=strategy, alignment=256)
        assert len(steps) == 2
        for (pack,) in steps:
            physical = sum((row.length + 255) // 256 * 256 for row in pack[:-1]) + pack[-1].length
            assert physical <= budget
        assert sum(r.length for step in steps for pack in step for r in pack) == 261995
    with pytest.raises(ValueError, match="alignment"):
        token_batch_plan(rows, 1, 1, budget, alignment=0)

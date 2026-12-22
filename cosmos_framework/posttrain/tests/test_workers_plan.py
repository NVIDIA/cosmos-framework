# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""@L0 @CPU: Pure driver-side sample routing and GRPO batch splitting tests."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from cosmos_framework.posttrain.control.placement import ActorGroup, DeviceGroup, bind_device_groups
from cosmos_framework.posttrain.schema import ObsBundle, RecordedSegment, Trajectory, Transition
from cosmos_framework.posttrain.workers.dispatch import partition_train_rows
from cosmos_framework.posttrain.workers.plan import (
    PerCell,
    RefList,
    SampleRef,
    gather_samples,
    gather_shards,
    plan_rollout_chunks,
    plan_shards,
    plan_train_batches,
    route_samples,
)
from cosmos_framework.posttrain.workers.train_order import row_token_count, try_row_token_count
from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle, WorkerGroup

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _make_trajectory(
    sample_id: str,
    group_id: str | None,
    tokens: int | None,
    *,
    recorded_tokens: int | None = None,
    session: str | None = None,
) -> Trajectory:
    policy_info = {}
    if tokens is not None:
        policy_info["completion_boundary"] = {"full_sequence_token_count": tokens}
    recorded = (
        RecordedSegment(
            directory="/tmp",
            index=0,
            sha256="0" * 64,
            last_request_id="req",
            session_id="sess",
            segment_id="seg",
            tokens=recorded_tokens,
            trained_tokens=recorded_tokens,
            weight_version=0,
        )
        if recorded_tokens is not None
        else None
    )
    transition = Transition(
        obs=ObsBundle(id=group_id or sample_id),
        policy_info=policy_info,
        recorded=recorded,
    )
    return Trajectory(transitions=[transition], id=sample_id, group_id=group_id, session=session)


def _to_sample_ref(traj: Trajectory) -> SampleRef:
    return SampleRef(
        ref=f"ref:{traj.id}",
        id=traj.id,
        group_id=traj.group_id,
        session=traj.session,
        tokens=try_row_token_count(traj),
    )


def test_plan_module_imports_without_ray_or_torch() -> None:
    code = (
        "import sys; "
        "import cosmos_framework.posttrain.workers.plan; "
        "assert 'ray' not in sys.modules; "
        "assert 'torch' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=os.environ.copy(),
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"


def test_plan_shards_and_gather_helpers() -> None:
    refs = [SampleRef(ref=f"obj_{i}", id=f"s{i}", group_id=f"g{i // 2}") for i in range(6)]

    # Matching replica count preserves shard boundaries and mirrors across TP lanes.
    same = plan_shards([refs[:2], refs[2:]], (2, 2))
    assert same.cells == {
        (0, 0): ["obj_0", "obj_1"],
        (0, 1): ["obj_0", "obj_1"],
        (1, 0): ["obj_2", "obj_3", "obj_4", "obj_5"],
        (1, 1): ["obj_2", "obj_3", "obj_4", "obj_5"],
    }

    # Asymmetric replica count flattens and splits across consumer replicas.
    split_out = plan_shards([refs[:5]], (4, 1))
    assert split_out.cells == {
        (0, 0): ["obj_0"],
        (1, 0): ["obj_1"],
        (2, 0): ["obj_2"],
        (3, 0): ["obj_3", "obj_4"],
    }

    # gather_shards / gather_samples / route_samples over a CollectiveHandle.
    handle = CollectiveHandle(
        {(0, 0): refs[:3], (0, 1): [], (1, 0): refs[3:], (1, 1): []},
        (2, 2),
        getter=lambda x: x,
    )
    assert gather_shards(handle) == [refs[:3], refs[3:]]
    assert gather_samples(handle) == refs
    routed = route_samples(handle, (1, 2))
    assert routed.cells == {
        (0, 0): [f"obj_{i}" for i in range(6)],
        (0, 1): [f"obj_{i}" for i in range(6)],
    }

    assert RefList(("obj_0", "obj_1")).refs == ("obj_0", "obj_1")
    with pytest.raises(ValueError, match="consumer shape"):
        plan_shards([refs], (0, 1))


def test_try_row_token_count_and_sample_ref_support() -> None:
    traj_boundary = _make_trajectory("t1", "g1", tokens=120)
    assert try_row_token_count(traj_boundary) == 120
    assert row_token_count(traj_boundary) == 120

    traj_recorded = _make_trajectory("t2", "g1", tokens=None, recorded_tokens=77)
    assert try_row_token_count(traj_recorded) == 77
    assert row_token_count(traj_recorded) == 77

    traj_none = _make_trajectory("t3", "g1", tokens=None)
    assert try_row_token_count(traj_none) is None
    with pytest.raises(ValueError, match="has no token length"):
        row_token_count(traj_none)

    traj_conflict = _make_trajectory("t4", "g1", tokens=120, recorded_tokens=77)
    with pytest.raises(ValueError, match="contradictory row length"):
        try_row_token_count(traj_conflict)

    ref_with_tokens = SampleRef(ref="r1", id="t1", group_id="g1", tokens=55)
    assert try_row_token_count(ref_with_tokens) == 55
    assert row_token_count(ref_with_tokens) == 55

    ref_no_tokens = SampleRef(ref="r2", id="t2", group_id="g1", tokens=None)
    assert try_row_token_count(ref_no_tokens) is None
    with pytest.raises(ValueError, match="has no token length"):
        row_token_count(ref_no_tokens)


@pytest.mark.parametrize("train_order", ["canonical", "length_snake", "lpt_token_budget"])
@pytest.mark.parametrize("n_mini", [1, 3])
@pytest.mark.parametrize("dp_world", [1, 4])
def test_plan_train_batches_matches_partition_train_rows_slot_for_slot(
    train_order: str,
    n_mini: int,
    dp_world: int,
) -> None:
    n_micro = 2
    n_rows = 24
    lengths = [512, 96, 384, 160, 768, 224, 128, 640, 320, 448, 192, 576] * 2
    trajectories = [
        _make_trajectory(f"g{(i * 7) % 6}_k{i}", f"g{(i * 7) % 6}", tokens=lengths[i]) for i in range(n_rows)
    ]
    sample_refs = [_to_sample_ref(t) for t in trajectories]

    expected_slots = partition_train_rows(
        trajectories,
        dp_world=dp_world,
        n_mini=n_mini,
        n_micro=n_micro,
        train_order=train_order,  # type: ignore[arg-type]
        expected_rows=n_rows if train_order == "lpt_token_budget" else None,
    )

    cp = 2 if dp_world == 4 else 1
    consumer = SimpleNamespace(replicas=1, ranks=dp_world * cp, context_parallel=cp)
    plans = plan_train_batches(
        sample_refs,
        consumer,
        n_mini=n_mini,
        n_micro=n_micro,
        train_order=train_order,
        expected_rows=n_rows if train_order == "lpt_token_budget" else None,
    )
    assert len(plans) == n_mini * n_micro

    for step in range(n_mini * n_micro):
        per_cell = plans[step]
        assert isinstance(per_cell, PerCell)
        for rank in range(dp_world):
            expected_refs = [f"ref:{row.id}" for row in expected_slots[step * dp_world + rank]]
            for cp_lane in range(cp):
                assert per_cell.cells[(0, rank * cp + cp_lane)] == expected_refs


def test_plan_train_batches_tp_dp_coords_and_validation() -> None:
    trajs = [_make_trajectory(f"g0_k{i}", "g0", tokens=(i + 1) * 100) for i in range(8)]
    refs = [_to_sample_ref(t) for t in trajs]

    # TP=2, DP=2 over 4 trainer ranks: ranks (0, 1) share DP 0, ranks (2, 3) share DP 1.
    tp_consumer = SimpleNamespace(
        name="policy",
        replicas=1,
        ranks=4,
        _backend=SimpleNamespace(
            wg_shapes={"policy": (1, 4)},
            dp_coords={(0, 0): (0, 2), (0, 1): (0, 2), (0, 2): (1, 2), (0, 3): (1, 2)},
        ),
    )
    tp_plans = plan_train_batches(refs, tp_consumer, n_mini=1, n_micro=2, train_order="length_snake")
    assert len(tp_plans) == 2
    for per_cell in tp_plans:
        assert per_cell.cells[(0, 0)] == per_cell.cells[(0, 1)]
        assert per_cell.cells[(0, 2)] == per_cell.cells[(0, 3)]

    with pytest.raises(ValueError, match="train_token_budget"):
        plan_train_batches(
            refs,
            (1, 2),
            n_mini=1,
            n_micro=2,
            train_order="lpt_token_budget",
            train_token_budget=500,
        )

    with pytest.raises(ValueError, match="configured batch holds 10"):
        plan_train_batches(
            refs,
            (1, 2),
            n_mini=1,
            n_micro=2,
            train_order="lpt_token_budget",
            expected_rows=10,
        )

    no_tok_refs = [SampleRef(ref=f"r{i}", id=f"id{i}", group_id="g0", tokens=None) for i in range(4)]
    assert len(plan_train_batches(no_tok_refs, (1, 2), n_mini=1, n_micro=2, train_order="canonical")) == 2
    with pytest.raises(ValueError, match="has no token length"):
        plan_train_batches(no_tok_refs, (1, 2), n_mini=1, n_micro=2, train_order="length_snake")

    local_wg = WorkerGroup("env", "env")
    with pytest.raises(ValueError, match="requires backend='ray'"):
        bind_device_groups(
            [
                DeviceGroup(
                    actor_groups=(ActorGroup(members=(local_wg,), setup=lambda: {"env": object()}),), device="cpu"
                )
            ],
            backend="local",
            data_plane="driver_planned",
        )


def test_plan_rollout_chunks_and_cross_shard_group_routing() -> None:
    prompt_shards = [
        [SampleRef(ref="obj_p0", id="p0"), SampleRef(ref="obj_p1", id="p1")],
        [SampleRef(ref="obj_p2", id="p2")],
    ]

    # Grouped fallbacks: chunk_size=0, single engine, group=1, or chunk_size >= group.
    for rollout_shape, group, chunk_size in [((2, 2), 4, 0), ((1, 2), 4, None), ((2, 2), 1, None), ((2, 2), 4, 4)]:
        per_cell, chunks = plan_rollout_chunks(
            prompt_shards[: rollout_shape[0]], rollout_shape, group=group, chunk_size=chunk_size, version=0
        )
        assert chunks is None
        assert isinstance(per_cell, PerCell)

    # Automatic even spread (chunk_size=None) across (2, 2) rollout mesh.
    per_cell, engine_chunks = plan_rollout_chunks(prompt_shards, (2, 2), group=4, chunk_size=None, version=3)
    assert engine_chunks is not None
    assert len(engine_chunks) == 2
    assert per_cell.cells[(0, 0)] == per_cell.cells[(0, 1)]
    assert per_cell.cells[(1, 0)] == per_cell.cells[(1, 1)]

    # Scattered trajectories across engines are automatically regrouped into complete groups by route_samples.
    engine_outputs = {
        (r, 0): [
            SampleRef(
                ref=f"traj:{chunk.prompt_id}_k{chunk.start + off}",
                id=f"{chunk.prompt_id}_k{chunk.start + off}",
                group_id=chunk.prompt_id,
            )
            for chunk in engine_chunks[r]
            for off in range(chunk.count)
        ]
        for r in range(2)
    }
    engine_outputs[(0, 1)] = []
    engine_outputs[(1, 1)] = []
    traj_handle = CollectiveHandle(engine_outputs, (2, 2), getter=lambda x: x)

    rm_plan = route_samples(traj_handle, (2, 1), group=4)
    assert rm_plan.cells == {
        (0, 0): [f"traj:p0_k{k}" for k in range(4)],
        (1, 0): [f"traj:p1_k{k}" for k in range(4)] + [f"traj:p2_k{k}" for k in range(4)],
    }

    # Numeric _k suffix ordering (_k2 before _k10).
    wide_refs = [SampleRef(ref=f"r:{k}", id=f"g0_k{k}", group_id="g0") for k in (10, 2, 0, 1, 3, 4, 5, 6, 7, 8, 9, 11)]
    wide_handle = CollectiveHandle({(0, 0): wide_refs[:6], (1, 0): wide_refs[6:]}, (2, 1), getter=lambda x: x)
    wide_plan = route_samples(wide_handle, (1, 1), group=12)
    assert wide_plan.cells == {(0, 0): [f"r:{k}" for k in range(12)]}

    # Incomplete group or unexpected sibling IDs (e.g. p_k0 + p_k9 with group=2) raise ValueError.
    broken = dict(engine_outputs)
    broken[(1, 0)] = broken[(1, 0)][:-1]
    with pytest.raises(ValueError, match="expected sibling IDs"):
        route_samples(CollectiveHandle(broken, (2, 2), getter=lambda x: x), (2, 1), group=4)

    gapped = [[SampleRef(ref="r0", id="p_k0", group_id="p"), SampleRef(ref="r9", id="p_k9", group_id="p")]]
    with pytest.raises(ValueError, match="expected sibling IDs"):
        plan_shards(gapped, (1, 1), group=2)

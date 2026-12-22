# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""MOPD frozen FSDP teachers taking turns on shared cards, on a two-GPU Ray/NCCL grid.

Checks the stage-level lifecycle contract: one teacher on the cards at a time and released after its
turn, lanes in forward lockstep when the routing leaves some lanes short or a teacher idle, the
student's parameters and optimizer state untouched by scoring, and the cards released when a
teacher's scoring fails on one rank.
"""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("ray")

from cosmos_framework.posttrain.tests.helpers.mopd_fsdp_lifecycle import make_lifecycle_grid  # noqa: E402


def _assert_turns_released(report: dict[str, Any]) -> None:
    for turn in report["turns"]:
        assert turn["other_offloaded_during_turn"], turn
        assert turn["offloaded_after"] and not turn["on_card_after"], turn
    assert report["student_unchanged"]


@pytest.mark.L0
@pytest.mark.GPU
def test_fsdp_teachers_take_turns_in_lockstep_and_release_on_failure(ray_two_gpu_hosts: list[Any]) -> None:
    group = make_lifecycle_grid(ray_two_gpu_hosts)

    # Every row goes to teacher a: five rows split 3/2 across the lanes, and teacher b stays idle.
    skewed = group.run_turns(["a"] * 5).all()
    for report in skewed.values():
        _assert_turns_released(report)
        assert all(turn["error"] is None for turn in report["turns"])
        assert report["signed"] == ["t0", "t1", "t2", "t3", "t4"]
        assert report["forwards"]["b"] == 0  # an idle teacher never reaches its model
    assert len({report["forwards"]["a"] for report in skewed.values()}) == 1  # probes keep lanes in lockstep

    mixed = group.run_turns(["a", "b", "b", "a", "b"]).all()
    for report in mixed.values():
        _assert_turns_released(report)
        assert report["signed"] == ["t0", "t1", "t2", "t3", "t4"]

    failed = group.run_turns(["a", "b", "a"], fail_teacher="a").all()
    for report in failed.values():
        _assert_turns_released(report)  # released although scoring failed
        assert "injected teacher failure" in report["turns"][0]["error"]  # converged: both ranks raise
        assert report["turns"][1]["error"] is None
        assert report["signed"] == ["t1"]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Overlap one fixed-version rollout draw with independent MOPD teachers."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from cosmos_framework.posttrain.utils.entry import resolve_all
from cosmos_framework.posttrain.workers.worker_group import Handle, WorkerGroup, release_result_handles

if TYPE_CHECKING:
    from cosmos_framework.posttrain.workers.teacher_pipeline import TeacherStep


def _receipts(handle: Handle) -> list[Any]:
    try:
        return resolve_all(handle)
    finally:
        release_result_handles(handle)


def collect_for_scoring(
    rollout: WorkerGroup,
    prompts: Handle,
    *,
    group: int,
    version: int,
    scoring: TeacherStep,
) -> Handle:
    """Hand off ready rows immediately; return a separately packed, source-ordered draw for reward.

    Only status receipts cross the controller. ``scoring.submit`` owns each ready handle even on failure.
    A synchronous draw commits at the normal optimizer boundary, including on preemption.
    """
    scoring.own(prompts)
    try:
        _receipts(rollout.start_single_turn(prompts, group=group, version=version))
        while True:
            scoring.check()
            status = _receipts(rollout.poll_single_turn())
            ready = any(available for available, _ in status)
            if ready:
                scoring.submit(rollout.take_ready_single_turn())
            if all(done for _, done in status):
                return rollout.collect_single_turn()
            if not ready:
                time.sleep(0.01)
    except BaseException as error:
        try:
            _receipts(rollout.cancel_single_turn())
        except BaseException as cleanup_error:
            raise error from cleanup_error
        raise

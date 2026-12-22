# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


"""Saved teacher-forcing replay policies that carry the removed ``deduplicate_cross_view`` key."""

from typing import Any

import pytest

from cosmos_framework.configs.base.defaults.interactive_replay_attention import (
    TeacherForcingReplayPolicyConfig,
    upgrade_saved_replay_policy,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(
    "saved",
    [
        # Production Sim-Auto profiles and the published release: the behavior replay now always has.
        {"multiview_attention_scope": "decomposed", "deduplicate_cross_view": True},
        # The field's old default, saved by older single-view students; no cross-view partition to count twice.
        {"multiview_attention_scope": "all_views", "deduplicate_cross_view": False},
        {"deduplicate_cross_view": False},
        {"multiview_attention_scope": "same_view"},
    ],
)
def test_saved_policies_whose_flag_matches_replay_still_load(saved: dict[str, Any]) -> None:
    upgraded = upgrade_saved_replay_policy(
        {**saved, "_type": "teacher_forcing_replay_policy_config"}, implementation="multiview_maskless_kv"
    )
    assert "deduplicate_cross_view" not in upgraded and "_type" not in upgraded
    policy = TeacherForcingReplayPolicyConfig(**upgraded)
    assert policy.multiview_attention_scope == saved.get("multiview_attention_scope", "all_views")


@pytest.mark.parametrize("value", [False, 0, None])
def test_a_decomposed_policy_that_double_counted_cross_view_keys_is_refused(value: Any) -> None:
    with pytest.raises(ValueError, match="deduplicate_cross_view=False is no longer supported"):
        upgrade_saved_replay_policy(
            {"multiview_attention_scope": "decomposed", "deduplicate_cross_view": value},
            implementation="multiview_maskless_kv",
        )

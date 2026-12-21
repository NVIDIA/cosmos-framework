# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Canonical config identities."""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from cosmos_framework.posttrain.utils.identity import (
    canonical_config_value,
    json_identity_differences,
    json_identity_drift,
)


@pytest.mark.L0
@pytest.mark.CPU
def test_canonical_config_value_tags_non_string_keys_without_changing_string_keyed_identity() -> None:
    assert canonical_config_value({"b": 1, "a": {"c": 2}}) == {"a": {"c": 2}, "b": 1}

    frame_weights = canonical_config_value({1: 0.25, 0: 0.75})
    assert frame_weights == canonical_config_value({0: 0.75, 1: 0.25})
    assert frame_weights != canonical_config_value({"0": 0.75, "1": 0.25})
    assert canonical_config_value(OmegaConf.create({0: 0.75, 1: 0.25})) == frame_weights
    # A string-keyed config spelling out the typed projection must not share its identity.
    with pytest.raises(TypeError, match="reserved"):
        canonical_config_value(frame_weights)


@pytest.mark.L0
@pytest.mark.CPU
def test_json_identity_differences_lists_changed_and_one_sided_leaves() -> None:
    saved = {"objective": {"beta": 1.0, "r_map": "linear"}, "reward": {"revision": "v1"}, "flag": True}
    configured = {"objective": {"beta": 0.75, "r_map": "linear"}, "reward": {}, "flag": 1, "extra": [1]}

    assert json_identity_differences(saved, saved, context="identity") == []
    assert json_identity_differences(saved, configured, context="identity") == [
        {"path": "extra", "configured": [1]},
        {"path": "flag", "saved": True, "configured": 1},
        {"path": "objective.beta", "saved": 1.0, "configured": 0.75},
        {"path": "reward.revision", "saved": "v1"},
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_json_identity_drift_ignores_one_sided_keys_at_every_level() -> None:
    saved = {"a": 1, "model": {"backend": "hf", "retired": True, "deep": {"x": 1, "old": 0}}, "gone": 1}
    configured = {"a": 1, "model": {"backend": "hf", "added": False, "deep": {"x": 1, "new": 2}}, "fresh": 2}
    assert json_identity_drift(saved, configured, context="t") == []
    changed = {"a": 1, "model": {"backend": "i4", "deep": {"x": 2}}}
    assert [item["path"] for item in json_identity_drift(saved, changed, context="t")] == [
        "model.backend",
        "model.deep.x",
    ]
    # A list is one leaf, as in the strict comparison.
    assert json_identity_drift({"p": [1, 2]}, {"p": [1, 3]}, context="t") == [
        {"path": "p", "saved": [1, 2], "configured": [1, 3]}
    ]

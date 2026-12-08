# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The published multiview backbone row and the saved ``multiview_attention`` upgrade over explicit HF metadata."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import attrs
import pytest

from cosmos_framework.configs.base.defaults.multiview_attention import MultiviewAttentionConfig
from cosmos_framework.runtime.manifests.mot_hf import (
    published_model_family,
    published_multiview_attention,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_SOURCE = {"model_type": "cosmos3_omni", "text_config": {"model_type": "qwen3_vl_text"}}

# The public b8dcc2f7 form, with the exporter's ``_type`` aliases, reduced to the keys that differ from the schema defaults.
_PUBLISHED: dict[str, Any] = {
    "_type": "flex_attention_config",
    "backend": "maskless",
    "mask": {
        "_type": "flex_attention_mask_config",
        "attention_scope": "decomposed",
        "control_attends_sensor": True,
        "cross_view_temporal_window": {
            "_type": "cross_view_temporal_window_config",
            "bounds": [-0.4, 0.0],
            "includes_first_frame": False,
        },
        "same_view_temporal_window": {
            "_type": "same_view_temporal_window_config",
            "control_to_control_bounds": None,
            "control_to_sensor_bounds": None,
            "sensor_to_control_bounds": None,
            "sensor_to_sensor_bounds": None,
        },
    },
}

# The deleted revision's (da7c96b8) earlier form: the scalar-or-pair ``decomposed_temporal_window_seconds`` key, the
# frame-count same-view windows and ``deduplicate_cross_view``, which the upgrade drops.
_SAVED: dict[str, Any] = {
    "_type": "flex_attention_config",
    "backend": "maskless",
    "deduplicate_cross_view": True,
    "mask": {
        "_type": "flex_attention_mask_config",
        "attention_scope": "decomposed",
        "control_attends_sensor": True,
        "control_to_control_window": None,
        "control_to_sensor_window": None,
        "decomposed_temporal_window_seconds": [-0.4, 0.0],
        "sensor_to_control_window": None,
        "sensor_to_sensor_window": None,
    },
}


def test_multiview_backbone_resolves_to_the_qwen3_vl_family() -> None:
    assert published_model_family(_SOURCE, {"backbone_type": "cosmos3_multiview"}) == "qwen3_vl"


def test_unknown_backbone_is_still_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported published architecture"):
        published_model_family(_SOURCE, {"backbone_type": "cosmos3_multiview_v2"})


def test_published_and_saved_forms_upgrade_to_the_same_schema() -> None:
    published, saved = deepcopy(_PUBLISHED), deepcopy(_SAVED)
    current = published_multiview_attention(published)
    upgraded = published_multiview_attention(saved)
    assert (published, saved) == (_PUBLISHED, _SAVED)
    assert isinstance(current, MultiviewAttentionConfig)
    assert attrs.asdict(upgraded) == attrs.asdict(current)
    assert current.backend == "maskless"
    assert current.mask.attention_scope == "decomposed"
    # The publication sets the removed control_attends_sensor switch; the upgrade drops it, the edge being always on.
    assert not hasattr(current.mask, "control_attends_sensor")
    assert current.mask.cross_view.temporal_window_bounds == (-0.4, 0.0)
    assert current.mask.cross_view.attends_first_frame is False
    assert not hasattr(current.mask, "same_view_temporal_window")
    # Fields the publication does not spell out keep the schema defaults, as the original's wholesale instantiation does.
    defaults = MultiviewAttentionConfig()
    assert current.geometry_position_encoding == defaults.geometry_position_encoding == "baseline"
    # RF-056 sync 4: main 4eb6d6044f6 removed the maskless band settings (maskless_cross_view_band_keys among them) and
    # added the cross-view action rules to the mask; the publication spells out neither, so they keep the defaults.
    assert current.mask.cross_view.sensor_attends_action is defaults.mask.cross_view.sensor_attends_action is False
    assert current.mask.cross_view.action_attends_action is defaults.mask.cross_view.action_attends_action is False
    assert current.mask.lidar_attends_captions is defaults.mask.lidar_attends_captions is True


def test_saved_frame_count_windows_are_refused_as_the_original_refuses_them() -> None:
    saved = deepcopy(_SAVED)
    saved["mask"]["sensor_to_sensor_window"] = 3
    with pytest.raises(ValueError, match="same-view temporal windows"):
        published_multiview_attention(saved)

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

from typing import Any

import pytest
from omegaconf import OmegaConf

from cosmos_framework.configs.base.defaults.multiview_attention import (
    FRONT_RADAR,
    RADAR_VISIBLE_CAMERAS,
    AttentionScope,
    CrossViewAttentionMaskConfig,
    MultiviewAttentionConfig,
    MultiviewAttentionMaskConfig,
    TemporalWindow,
)
from cosmos_framework.configs.core import LazyCall, instantiate

pytestmark = pytest.mark.CPU


def _config(scope: AttentionScope, **mask_kwargs: Any) -> MultiviewAttentionConfig:
    """A config "maskless" can serve, unless a keyword here takes that away.

    Whether multiview attention runs at all is the pathway's business, not this config's, so
    there is nothing here to turn on -- only the description of how its GEN pass runs.
    """
    return MultiviewAttentionConfig(mask=MultiviewAttentionMaskConfig(attention_scope=scope, **mask_kwargs))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("window", [None, (0.0, 0.0), (-0.4, 0.0), (-0.4, 0.4), (-0.4, 0.2)])
def test_temporal_window_config_roundtrips_through_yaml(window: TemporalWindow | None) -> None:
    # Spell out nested config nodes for YAML without resolving arbitrary attrs factories.
    config = LazyCall(MultiviewAttentionMaskConfig)(
        cross_view=LazyCall(CrossViewAttentionMaskConfig)(temporal_window_bounds=window),
    )
    restored = instantiate(OmegaConf.create(OmegaConf.to_yaml(config)))
    assert restored.cross_view.temporal_window_bounds == window


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("window", [None, (0.0, 0.0), (-0.4, 0.0), (-0.2, 0.2), (-0.4, 0.2)])
def test_temporal_window_structured_config_roundtrips(window: TemporalWindow | None) -> None:
    # Production configs embed attrs instances, not only LazyCall dictionaries.
    # OmegaConf validates every field annotation here, including unused defaults.
    config = OmegaConf.structured(MultiviewAttentionConfig(), flags={"allow_objects": True})
    config = OmegaConf.merge(config, {"mask": {"cross_view": {"temporal_window_bounds": window}}})
    restored = OmegaConf.to_object(OmegaConf.merge(config, OmegaConf.create(OmegaConf.to_yaml(config))))
    # Reassigning restored bounds must not accumulate the runtime comparison tolerance.
    restored.mask.cross_view.temporal_window_bounds = restored.mask.cross_view.temporal_window_bounds
    assert restored.mask.cross_view.temporal_window_bounds == window


@pytest.mark.L0
def test_nested_temporal_windows_roundtrip_fractional_seconds() -> None:
    config = OmegaConf.structured(MultiviewAttentionConfig(), flags={"allow_objects": True})
    cross_view = {"temporal_window_bounds": [-0.25, 0.125], "attends_first_frame": True}
    config = OmegaConf.merge(config, {"mask": {"cross_view": cross_view}})
    restored = OmegaConf.to_object(OmegaConf.merge(config, OmegaConf.create(OmegaConf.to_yaml(config))))

    assert isinstance(restored.mask.cross_view, CrossViewAttentionMaskConfig)
    assert restored.mask.cross_view.temporal_window_bounds == (-0.25, 0.125)
    assert restored.mask.cross_view.attends_first_frame


@pytest.mark.L0
def test_nested_temporal_window_defaults_are_independent() -> None:
    first = MultiviewAttentionConfig()
    second = MultiviewAttentionConfig()
    first.mask.cross_view.temporal_window_bounds = (-0.25, 0.0)
    first.mask.cross_view.attends_first_frame = True

    assert second.mask.cross_view.temporal_window_bounds is None
    assert not second.mask.cross_view.attends_first_frame


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("window", [(0.1, -0.1), (-0.4, float("nan")), (-float("inf"), 0.0), (-0.4,), (-0.4, 0.0, 0.4)])
def test_temporal_window_rejects_invalid_bounds(window: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="Temporal window"):
        _config("decomposed", cross_view=CrossViewAttentionMaskConfig(temporal_window_bounds=window))


@pytest.mark.L0
@pytest.mark.CPU
def test_cross_view_temporal_window_rejects_scalar_duration() -> None:
    with pytest.raises(ValueError, match="requires two finite bounds"):
        CrossViewAttentionMaskConfig(temporal_window_bounds=0.4)


@pytest.mark.L0
@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("-0.8:+0.8", "two finite bounds"),  # String instead of a sequence.
        ("full", "two finite bounds"),  # String instead of None.
        ([-0.8], "two finite bounds"),  # Missing the upper bound.
        ([-0.8, float("inf")], "two finite bounds"),  # Non-finite upper bound.
        ([0.8, -0.8], "start <= end"),  # Reversed interval.
    ],
)
def test_temporal_window_experiment_overrides_reject_malformed_values(value: object, message: str) -> None:
    """Malformed values fail with an error that identifies the violated contract."""
    with pytest.raises((TypeError, ValueError), match=message):
        CrossViewAttentionMaskConfig(temporal_window_bounds=value)


@pytest.mark.L0
def test_radar_visible_cameras_defaults_off_and_reads_a_serialized_mapping() -> None:
    assert MultiviewAttentionMaskConfig().radar_visible_cameras is None
    serialized = {radar: list(cameras) for radar, cameras in RADAR_VISIBLE_CAMERAS.items()}
    config = OmegaConf.structured(MultiviewAttentionConfig(), flags={"allow_objects": True})
    config = OmegaConf.merge(config, {"mask": {"radar_visible_cameras": serialized}})
    restored = OmegaConf.to_object(OmegaConf.merge(config, OmegaConf.create(OmegaConf.to_yaml(config))))
    assert restored.mask.radar_visible_cameras == serialized


@pytest.mark.L0
@pytest.mark.parametrize(
    ("radar_visible_cameras", "message"),
    [
        ({}, "at least one radar"),
        ({"rear_radar": ("camera_front_wide_120fov",)}, "the radar stream carries"),
        ({FRONT_RADAR: ()}, "at least one camera"),
        ({FRONT_RADAR: ("camera_front_wide_120fov", "camera_front_wide_120fov")}, "repeats a camera"),
        (["camera_front_wide_120fov"], "maps each radar to the cameras it may see"),
    ],
)
def test_radar_visible_cameras_rejects_malformed_mappings(radar_visible_cameras: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        MultiviewAttentionMaskConfig(radar_visible_cameras=radar_visible_cameras)

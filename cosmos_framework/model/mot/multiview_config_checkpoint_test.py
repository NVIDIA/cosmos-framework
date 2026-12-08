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

"""Current temporal-window configs restored from checkpoint dictionaries."""

from copy import deepcopy
from typing import Any

import attrs
import pytest
from omegaconf import OmegaConf

from cosmos_framework.configs.base.defaults.interactive_flex_attention import (
    CausalFlexAttentionConfig,
    upgrade_saved_model_flex_attention,
)
from cosmos_framework.configs.base.defaults.multiview_attention import (
    CrossViewAttentionMaskConfig,
    MultiviewAttentionConfig,
    MultiviewAttentionMaskConfig,
    upgrade_saved_model_multiview_attention,
    upgrade_saved_multiview_attention,
)
from cosmos_framework.model.mot.network import Cosmos3VFMNetworkConfig

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _restore_saved_mask(saved_mask: dict[str, Any]) -> Cosmos3VFMNetworkConfig:
    # Exported checkpoint JSON need not carry the attrs object metadata.
    config = OmegaConf.create({"backend": "maskless", "mask": saved_mask})
    return Cosmos3VFMNetworkConfig(multiview_attention_config=config)


def test_nested_temporal_windows_survive_checkpoint_roundtrip() -> None:
    mask = MultiviewAttentionMaskConfig(
        cross_view=CrossViewAttentionMaskConfig(
            temporal_window_bounds=(-0.25, 0.125), attends_first_frame=True, action_attends_sensor=True
        ),
    )
    saved_mask = attrs.asdict(mask)
    restored = _restore_saved_mask(saved_mask).multiview_attention_config.mask

    assert OmegaConf.to_container(restored) == OmegaConf.to_container(OmegaConf.create(saved_mask))


@pytest.mark.parametrize(
    ("window_config", "field"),
    [
        ("cross_view", "temporal_window_bounds"),
    ],
)
def test_saved_temporal_window_rejects_invalid_bounds(window_config: str, field: str) -> None:
    saved_mask = attrs.asdict(MultiviewAttentionMaskConfig())
    saved_mask[window_config][field] = [0.25, -0.25]

    with pytest.raises(ValueError, match="start <= end"):
        _restore_saved_mask(saved_mask)


def _saved_before_temporal_window_configs(**mask_overrides: Any) -> Any:
    """``model.config.multiview_attention`` as exported before the temporal-window configs."""
    mask = {
        "attention_scope": "all_views",
        "control_attends_sensor": False,
        "control_to_control_window": None,
        "control_to_sensor_window": None,
        "decomposed_temporal_window_includes_first_frame": False,
        "decomposed_temporal_window_seconds": None,
        "lidar_attends_captions": True,
        "radar_attends_captions": True,
        "sensor_to_control_window": None,
        "sensor_to_sensor_window": None,
    }
    return OmegaConf.create({"backend": "auto", "deduplicate_cross_view": False, "mask": mask | mask_overrides})


@pytest.mark.parametrize(("saved_window", "bounds"), [(None, None), (0.4, [-0.4, 0.0]), ([-0.2, 0.2], [-0.2, 0.2])])
def test_mask_saved_before_temporal_window_configs_is_upgraded(saved_window: Any, bounds: Any) -> None:
    config = _saved_before_temporal_window_configs(decomposed_temporal_window_seconds=saved_window)
    upgrade_saved_multiview_attention(config)
    upgrade_saved_multiview_attention(config)  # Idempotent: the model and its network both upgrade.

    expected_mask = attrs.asdict(MultiviewAttentionMaskConfig()) | {
        "cross_view": attrs.asdict(CrossViewAttentionMaskConfig(temporal_window_bounds=bounds))
    }
    assert OmegaConf.to_container(config.mask) == OmegaConf.to_container(OmegaConf.create(expected_mask))
    assert "deduplicate_cross_view" not in config
    assert Cosmos3VFMNetworkConfig(multiview_attention_config=config).multiview_attention_config is config


@pytest.mark.parametrize(
    ("mask_overrides", "message"),
    [
        ({"sensor_to_control_window": [-2, 0]}, "same-view temporal windows"),
        ({"decomposed_temporal_window_seconds": -1}, "non-negative"),
    ],
)
def test_saved_config_that_cannot_be_upgraded_is_left_unchanged(mask_overrides: dict[str, Any], message: str) -> None:
    config = _saved_before_temporal_window_configs(**mask_overrides)
    saved = OmegaConf.to_container(config)

    for _ in range(2):  # A retry must fail the same way rather than find the windows deleted.
        with pytest.raises(ValueError, match=message):
            upgrade_saved_multiview_attention(config)
        assert OmegaConf.to_container(config) == saved


@pytest.mark.parametrize("control_attends_sensor", [False, True])
def test_saved_control_attends_sensor_is_dropped_whatever_its_value(control_attends_sensor: bool) -> None:
    """A control query always attends its own view's sensor tokens now, so the removed switch is dropped.

    Off as well as on: a checkpoint trained with the edge off loads and runs with it on.
    """
    current = attrs.asdict(MultiviewAttentionConfig())
    saved = OmegaConf.create(current)
    saved.mask.control_attends_sensor = control_attends_sensor
    upgrade_saved_multiview_attention(saved)
    upgrade_saved_multiview_attention(saved)  # Idempotent: the model and its network both upgrade.

    assert "control_attends_sensor" not in saved.mask
    assert OmegaConf.to_container(saved) == OmegaConf.to_container(OmegaConf.create(current))
    assert Cosmos3VFMNetworkConfig(multiview_attention_config=saved).multiview_attention_config is saved
    mask = OmegaConf.to_container(saved.mask)
    assert isinstance(mask, dict)
    assert (
        MultiviewAttentionMaskConfig(**{str(key): value for key, value in mask.items()})
        == MultiviewAttentionMaskConfig()
    )

    # A plain-data document (a saved ``config.yaml``) is upgraded the same way, its input left unchanged.
    document = {"config": {"multiview_attention": attrs.asdict(MultiviewAttentionConfig())}}
    document["config"]["multiview_attention"]["mask"]["control_attends_sensor"] = control_attends_sensor
    before = deepcopy(document)
    upgraded = upgrade_saved_model_multiview_attention(document)
    assert document == before
    assert "control_attends_sensor" not in upgraded["config"]["multiview_attention"]["mask"]


# The ``_type`` an exported mask carried for its same-view window block before the block was removed.
_SAVED_SAME_VIEW_TYPE = (
    "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention.SameViewTemporalWindowConfig"
)
_SAVED_SAME_VIEW_BOUNDS = (
    "sensor_to_sensor_bounds",
    "sensor_to_control_bounds",
    "control_to_control_bounds",
    "control_to_sensor_bounds",
)


def _saved_with_same_view_temporal_window(**bounds: Any) -> Any:
    """``model.config.multiview_attention`` as exported while the mask had a same-view window block."""
    config = attrs.asdict(MultiviewAttentionConfig())
    config["mask"]["same_view_temporal_window"] = (
        {"_type": _SAVED_SAME_VIEW_TYPE} | dict.fromkeys(_SAVED_SAME_VIEW_BOUNDS) | bounds
    )
    return OmegaConf.create(config)


def test_saved_unset_same_view_temporal_window_is_dropped() -> None:
    config = _saved_with_same_view_temporal_window()
    upgrade_saved_multiview_attention(config)
    upgrade_saved_multiview_attention(config)  # Idempotent: the model and its network both upgrade.

    assert OmegaConf.to_container(config) == attrs.asdict(MultiviewAttentionConfig())
    assert Cosmos3VFMNetworkConfig(multiview_attention_config=config).multiview_attention_config is config


@pytest.mark.parametrize("name", _SAVED_SAME_VIEW_BOUNDS)
def test_saved_same_view_temporal_window_bounds_are_refused(name: str) -> None:
    config = _saved_with_same_view_temporal_window(**{name: [-0.4, 0.0]})
    saved = OmegaConf.to_container(config)

    with pytest.raises(ValueError, match=rf"same-view temporal windows \['same_view_temporal_window\.{name}'\]"):
        upgrade_saved_multiview_attention(config)
    assert OmegaConf.to_container(config) == saved


def test_saved_model_mapping_drops_an_unset_same_view_temporal_window_without_mutating_it() -> None:
    attention = OmegaConf.to_container(_saved_with_same_view_temporal_window())
    model = {"_target_": "pipeline", "config": {"multiview_attention": attention, "precision": "bfloat16"}}
    saved = deepcopy(model)

    upgraded = upgrade_saved_model_multiview_attention(model)

    assert model == saved
    assert upgraded["config"]["multiview_attention"] == attrs.asdict(MultiviewAttentionConfig())
    assert upgraded["_target_"] == "pipeline" and upgraded["config"]["precision"] == "bfloat16"


def test_saved_model_mapping_refuses_a_set_same_view_temporal_window() -> None:
    attention = OmegaConf.to_container(_saved_with_same_view_temporal_window(sensor_to_sensor_bounds=[-0.4, 0.0]))
    model = {"config": {"multiview_attention": attention}}
    saved = deepcopy(model)

    with pytest.raises(ValueError, match="same-view temporal windows"):
        upgrade_saved_model_multiview_attention(model)
    assert model == saved


@pytest.mark.parametrize("model", [{}, {"config": {}}, {"config": {"multiview_attention": None}}])
def test_saved_model_mapping_without_multiview_attention_is_copied_unchanged(model: dict[str, Any]) -> None:
    upgraded = upgrade_saved_model_multiview_attention(model)
    assert upgraded == model and upgraded is not model


def test_saved_model_mapping_upgrades_a_causal_flex_attention_block_without_mutating_it() -> None:
    """A causal document repeats the mask schema in ``config.flex_attention``, with the removed band settings beside it."""
    attention = attrs.asdict(CausalFlexAttentionConfig())
    attention["mask"]["same_view_temporal_window"] = {"_type": _SAVED_SAME_VIEW_TYPE} | dict.fromkeys(
        _SAVED_SAME_VIEW_BOUNDS
    )
    attention |= {"maskless_cross_view_band_keys": ["sensor"], "maskless_cross_view_band_radius": 1}
    model = {"_target_": "pipeline", "config": {"flex_attention": attention, "precision": "bfloat16"}}
    saved = deepcopy(model)

    upgraded = upgrade_saved_model_flex_attention(model)

    assert model == saved
    assert upgraded["config"]["flex_attention"] == attrs.asdict(CausalFlexAttentionConfig())
    assert upgraded["_target_"] == "pipeline" and upgraded["config"]["precision"] == "bfloat16"


@pytest.mark.parametrize("model", [{}, {"config": {}}, {"config": {"flex_attention": None}}])
def test_saved_model_mapping_without_flex_attention_is_copied_unchanged(model: dict[str, Any]) -> None:
    upgraded = upgrade_saved_model_flex_attention(model)
    assert upgraded == model and upgraded is not model


def _saved_before_cross_view_action_rules(**saved: Any) -> Any:
    """``model.config.multiview_attention`` as exported when the action flags and bands were maskless settings."""
    config = attrs.asdict(MultiviewAttentionConfig(mask=MultiviewAttentionMaskConfig(attention_scope="decomposed")))
    # The mask then carried the window block alone; the action flags were top-level settings.
    del config["mask"]["cross_view"]
    config["mask"]["cross_view_temporal_window"] = {"bounds": None, "includes_first_frame": False}
    band = {
        "maskless_cross_view_band_radius": 0,
        "maskless_cross_view_include_frame_zero": False,
        "maskless_cross_view_band_keys": "other_views",
    }
    return OmegaConf.create(config | band | saved)


@pytest.mark.parametrize(("sensor", "action"), [(False, False), (True, False), (False, True), (True, True)])
def test_saved_cross_view_action_flags_move_into_the_mask(sensor: bool, action: bool) -> None:
    config = _saved_before_cross_view_action_rules(
        maskless_cross_view_attends_action=sensor, maskless_cross_view_action_attends_action=action
    )
    upgrade_saved_multiview_attention(config)
    upgrade_saved_multiview_attention(config)  # Idempotent: the model and its network both upgrade.

    current = MultiviewAttentionConfig(
        mask=MultiviewAttentionMaskConfig(
            attention_scope="decomposed",
            cross_view=CrossViewAttentionMaskConfig(sensor_attends_action=sensor, action_attends_action=action),
        )
    )
    assert OmegaConf.to_container(config) == OmegaConf.to_container(OmegaConf.create(attrs.asdict(current)))


@pytest.mark.parametrize(("sensor", "action"), [(False, False), (True, False), (False, True), (True, True)])
def test_saved_cross_view_temporal_window_and_mask_action_flags_move_into_cross_view(
    sensor: bool, action: bool
) -> None:
    """The ``cross_view_temporal_window`` block and mask-level action flags saved before ``mask.cross_view``."""
    config = attrs.asdict(MultiviewAttentionConfig(mask=MultiviewAttentionMaskConfig(attention_scope="decomposed")))
    del config["mask"]["cross_view"]
    config["mask"] |= {
        "cross_view_temporal_window": {
            "_type": "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention.CrossViewTemporalWindowConfig",
            "bounds": [-0.4, 0.0],
            "includes_first_frame": True,
        },
        "sensor_attends_cross_view_action": sensor,
        "action_attends_cross_view_action": action,
    }
    config = OmegaConf.create(config)
    upgrade_saved_multiview_attention(config)
    upgrade_saved_multiview_attention(config)  # Idempotent: the model and its network both upgrade.

    current = MultiviewAttentionConfig(
        mask=MultiviewAttentionMaskConfig(
            attention_scope="decomposed",
            cross_view=CrossViewAttentionMaskConfig(
                temporal_window_bounds=(-0.4, 0.0),
                attends_first_frame=True,
                sensor_attends_action=sensor,
                action_attends_action=action,
            ),
        )
    )
    assert OmegaConf.to_container(config) == OmegaConf.to_container(OmegaConf.create(attrs.asdict(current)))


def test_saved_cross_view_block_takes_defaults_for_fields_added_after_it() -> None:
    config = attrs.asdict(MultiviewAttentionConfig(mask=MultiviewAttentionMaskConfig(attention_scope="decomposed")))
    del config["mask"]["cross_view"]["action_attends_sensor"]
    config = OmegaConf.create(config)
    upgrade_saved_multiview_attention(config)

    assert config.mask.cross_view.action_attends_sensor is False


@pytest.mark.parametrize(
    "band", [{"maskless_cross_view_band_radius": 2}, {"maskless_cross_view_include_frame_zero": True}]
)
def test_saved_cross_view_band_expansion_is_refused_and_left_unchanged(band: dict[str, Any]) -> None:
    config = _saved_before_cross_view_action_rules(maskless_cross_view_attends_action=True, **band)
    saved = OmegaConf.to_container(config)

    with pytest.raises(ValueError, match="removed cross-view band"):
        upgrade_saved_multiview_attention(config)
    assert OmegaConf.to_container(config) == saved


@pytest.mark.parametrize("geometry_mode", ["baseline", "rotary_cape"])
def test_saved_current_geometry_drops_unused_retired_options(geometry_mode: str) -> None:
    # Historical baseline checkpoints serialized these options even though they were unused.
    saved = OmegaConf.create(
        {
            "geometry_position_encoding": geometry_mode,
            "prope_intrinsics": True,
            "rigrope_head_fraction": 0.5,
            "rigrope_missing_geometry": "error",
            "mask": {"attention_scope": "decomposed", "cross_view": {"temporal_window_bounds": [-0.4, 0.0]}},
        }
    )
    upgrade_saved_multiview_attention(saved)
    upgrade_saved_multiview_attention(saved)
    assert saved.geometry_position_encoding == geometry_mode
    assert saved.mask.cross_view.temporal_window_bounds == [-0.4, 0.0]
    assert not any(key.startswith(("rigrope_", "prope_")) for key in saved)
    assert set(saved) == {field.name for field in attrs.fields(MultiviewAttentionConfig)}


@pytest.mark.parametrize("geometry_mode", ["prope", "prope_cross_view", "rigrope_cross_view"])
def test_retired_geometry_is_rejected_without_reinterpreting_checkpoint(geometry_mode: str) -> None:
    saved = OmegaConf.create({"geometry_position_encoding": geometry_mode, "rigrope_head_fraction": 0.5})
    original = OmegaConf.to_container(saved)
    with pytest.raises(ValueError, match="no longer supported"):
        upgrade_saved_multiview_attention(saved)
    assert OmegaConf.to_container(saved) == original
    with pytest.raises(ValueError, match="geometry_position_encoding"):
        MultiviewAttentionConfig(geometry_position_encoding=geometry_mode)  # type: ignore[arg-type]

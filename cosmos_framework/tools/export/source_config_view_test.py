# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""``source_config_view``: absent document fields read as the configuration class's defaults, as legacy's instantiated config did."""

from __future__ import annotations

import pytest

from cosmos_framework.checkpoint.formats.diffusers_export import _get_config_value
from cosmos_framework.tools.export.source_config_view import LegacyDefaultsView
from cosmos_framework.trainer.pipelines.mot.config import DiffusionExpertConfig, MoTPipelineConfig

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_absent_fields_read_as_the_class_defaults_and_present_fields_as_the_document_values() -> None:
    view = LegacyDefaultsView({"state_ch": 48, "max_action_dim": 7}, MoTPipelineConfig)
    assert view.lidar_state_ch is None  # model_config.py:247 (legacy) / MoTPipelineConfig default
    assert view.max_action_dim == 7
    assert view.state_ch == 48
    assert view.sound_gen is False


def test_nested_attrs_blocks_are_viewed_with_their_own_defaults() -> None:
    view = LegacyDefaultsView({"diffusion_expert_config": {"patch_spatial": 4}}, MoTPipelineConfig)
    assert view.diffusion_expert_config.patch_spatial == 4
    assert (
        view.diffusion_expert_config.unified_3d_mrope_reset_spatial_ids
        is DiffusionExpertConfig().unified_3d_mrope_reset_spatial_ids
    )
    assert view.diffusion_expert_config.unified_3d_mrope_temporal_modality_margin == 0
    absent = LegacyDefaultsView({}, MoTPipelineConfig)
    assert isinstance(absent.diffusion_expert_config, DiffusionExpertConfig)


def test_unknown_names_raise_and_the_converter_s_accessor_falls_back_to_its_default() -> None:
    view = LegacyDefaultsView({}, MoTPipelineConfig)
    with pytest.raises(AttributeError):
        _ = view.not_a_configuration_field
    assert _get_config_value(view, name="not_a_configuration_field", default="fallback") == "fallback"
    # the class default (False) wins over the accessor's own fallback, as legacy's instantiated config did
    assert _get_config_value(view, name="exclude_reasoner_weights_from_checkpoint", default=True) is False
    assert _get_config_value(view, name="max_action_dim", default=None) == 32
    with pytest.raises(AttributeError):
        view.state_ch = 1
    with pytest.raises(TypeError):
        LegacyDefaultsView({}, dict)

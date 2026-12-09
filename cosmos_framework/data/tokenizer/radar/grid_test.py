# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""The radar grid's sensor key, as the attention config names the radar."""

from __future__ import annotations

import pytest

from cosmos_framework.configs.base.defaults.multiview_attention import FRONT_RADAR
from cosmos_framework.data.tokenizer.radar.grid import SENSOR_KEY


@pytest.mark.L0
@pytest.mark.CPU
def test_attention_config_names_the_front_radar_by_the_grid_sensor_key() -> None:
    # The config spells the key out so it ships without the radar tokenizer; this keeps the two in step.
    assert FRONT_RADAR == SENSOR_KEY

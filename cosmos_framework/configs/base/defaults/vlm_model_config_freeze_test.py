# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Smoke tests for the ``VLMModelConfig.freeze`` field wiring."""

import pytest

from cosmos_framework.configs.base.defaults.reasoner_policy import VLMFreezeConfig, VLMModelConfig


@pytest.mark.L0
@pytest.mark.CPU
def test_freeze_field_propagates_mutual_exclusivity():
    """``VLMFreezeConfig`` validator must fire when constructed inside ``VLMModelConfig``."""
    with pytest.raises(ValueError, match="at most one of"):
        VLMModelConfig(
            freeze=VLMFreezeConfig(
                trainable_params=["foo"],
                frozen_params=["bar"],
            ),
        )

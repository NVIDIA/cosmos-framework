# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Unit tests for ``VLMFreezeConfig``."""

import pytest

from cosmos_framework.configs.base.defaults.reasoner_policy import VLMFreezeConfig

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_trainable_and_frozen_params_are_mutually_exclusive() -> None:
    """Setting both regex fields must raise at construction time."""
    with pytest.raises(ValueError, match="at most one of trainable_params or frozen_params"):
        VLMFreezeConfig(trainable_params=["foo"], frozen_params=["bar"])

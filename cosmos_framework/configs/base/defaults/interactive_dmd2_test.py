# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest

import cosmos_framework.configs.base.defaults.interactive_dmd2 as dmd2_config_module


@pytest.mark.L0
@pytest.mark.CPU
def test_public_config_exports_are_explicit() -> None:
    assert dmd2_config_module.__all__ == (
        "DMD2OptimizerConfig",
        "DMD2RFConfig",
        "register_dmd2_optimizer",
    )

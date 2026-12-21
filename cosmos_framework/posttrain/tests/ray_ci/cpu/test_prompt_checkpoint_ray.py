# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Real Ray source-replica -> model-rank checkpoint handoff with fresh actor recovery."""

from __future__ import annotations

from pathlib import Path

import pytest
import ray

from cosmos_framework.posttrain.tests.helpers.prompt_checkpoint import assert_prompt_checkpoint_restart


@pytest.mark.L0
@pytest.mark.CPU
def test_asymmetric_prompt_source_checkpoint_survives_actor_restart(tmp_path: Path) -> None:
    ray.init(address="local", num_cpus=4, include_dashboard=False)
    try:
        assert_prompt_checkpoint_restart(str(tmp_path))
    finally:
        ray.shutdown()

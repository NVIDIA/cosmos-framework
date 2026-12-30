# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import dataclasses

import pytest

torch = pytest.importorskip("torch")
from cosmos_framework.posttrain.model.specs import ShardPlan


@pytest.mark.L0
@pytest.mark.CPU
def test_shard_plan_fields_and_frozen():
    import torch.nn as nn

    p = ShardPlan(block_types=(nn.Linear,), param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.param_dtype = torch.float16  # type: ignore[misc]

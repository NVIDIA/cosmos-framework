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

"""
Unit tests for the dtype-derived ``master_weights`` decision in the optimizer factory.

Run with:
    python -m pytest projects/cosmos3/cosmos3/unit_tests/test_optimizer_master_weights.py -v
"""

from typing import Any

import pytest
import torch
import torch.nn as nn

from cosmos_framework.trainer.optimization.optimizer_factory import _needs_master_weights

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _param(dtype: torch.dtype) -> nn.Parameter:
    return nn.Parameter(torch.zeros(4, 4, dtype=dtype))


def _groups(*dtypes: torch.dtype) -> list[dict[str, Any]]:
    return [{"params": [_param(dtype)], "lr": 1e-4} for dtype in dtypes]


def test_fp32_params_do_not_need_master_weights() -> None:
    # VLM layout: FSDP shards are stored in fsdp_master_dtype (fp32), so an
    # optimizer-side master copy would just duplicate them.
    assert not _needs_master_weights(_groups(torch.float32, torch.float32))


def test_low_precision_params_need_master_weights() -> None:
    # VFM layout: params live in bf16, so the fp32 masters are the only
    # full-precision copy of the weights.
    assert _needs_master_weights(_groups(torch.bfloat16, torch.bfloat16))


def test_mixed_precision_params_need_master_weights() -> None:
    assert _needs_master_weights(_groups(torch.float32, torch.bfloat16))


def test_flat_parameter_list_is_supported() -> None:
    assert not _needs_master_weights([_param(torch.float32)])
    assert _needs_master_weights([_param(torch.float16)])


def test_empty_params_do_not_need_master_weights() -> None:
    assert not _needs_master_weights([])

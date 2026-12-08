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

"""Tests for evaluation module.

Verifies that:
1. Metric computation functions work correctly
2. FIDComputer accumulates features properly
"""

from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_loaded_model_state_sha256_binds_tensor_names_shapes_dtypes_and_values() -> None:
    """The distributed loader digest must change for any material model-state difference."""
    from cosmos_framework.evaluation.tokenizer.model_runners import compute_loaded_model_state_sha256

    first = torch.nn.Linear(2, 2, bias=False)
    second = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        first.weight.fill_(1.0)
        second.weight.fill_(1.0)
    first_digest = compute_loaded_model_state_sha256(first)
    second_digest = compute_loaded_model_state_sha256(second)
    assert first_digest == second_digest

    with torch.no_grad():
        second.weight[0, 0] = 2.0
    delattr(second, "_offline_eval_loaded_state_sha256")
    assert compute_loaded_model_state_sha256(second) != first_digest


def test_wan_runner_reports_native_temporal_chunk_frames() -> None:
    """Wan's ActivityNet schedule should come from the loaded encoder."""
    from cosmos_framework.evaluation.tokenizer.model_runners import Wan2pt2EvalRunner

    runner = Wan2pt2EvalRunner(SimpleNamespace(model=SimpleNamespace(temporal_window=4)))

    assert runner.temporal_chunk_frames == 4

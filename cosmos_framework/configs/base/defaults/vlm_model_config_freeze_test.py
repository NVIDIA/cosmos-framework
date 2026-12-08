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

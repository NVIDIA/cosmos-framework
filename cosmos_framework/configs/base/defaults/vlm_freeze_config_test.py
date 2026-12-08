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

"""Unit tests for ``VLMFreezeConfig``."""

import pytest

from cosmos_framework.configs.base.defaults.reasoner_policy import VLMFreezeConfig

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_trainable_and_frozen_params_are_mutually_exclusive() -> None:
    """Setting both regex fields must raise at construction time."""
    with pytest.raises(ValueError, match="at most one of trainable_params or frozen_params"):
        VLMFreezeConfig(trainable_params=["foo"], frozen_params=["bar"])

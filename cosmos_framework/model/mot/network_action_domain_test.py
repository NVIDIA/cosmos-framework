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

"""Tests for scalar and framewise action-domain routing in Cosmos3 VFM."""

# isort: off
import pytest
import torch

from cosmos_framework.model.mot.network import Cosmos3VFMNetwork, log as network_log
from cosmos_framework.runtime.logging import log
# isort: on


@pytest.mark.L0
@pytest.mark.CPU
def test_network_uses_canonical_logger_object() -> None:
    assert network_log is log
    assert callable(log.info)


@pytest.mark.L0
@pytest.mark.CPU
def test_select_action_domain_ids_expands_scalar_metadata() -> None:
    domain_ids = Cosmos3VFMNetwork._select_action_domain_ids(
        torch.tensor(22, dtype=torch.long),
        token_count=4,
    )

    torch.testing.assert_close(domain_ids, torch.tensor([22, 22, 22, 22], dtype=torch.long))


@pytest.mark.L0
@pytest.mark.CPU
def test_select_action_domain_ids_indexes_framewise_metadata() -> None:
    domain_ids = Cosmos3VFMNetwork._select_action_domain_ids(
        torch.tensor([2, 2, 22, 22], dtype=torch.long),
        token_count=4,
        token_indexes=torch.tensor([1, 3], dtype=torch.long),
    )

    torch.testing.assert_close(domain_ids, torch.tensor([2, 22], dtype=torch.long))


@pytest.mark.L0
@pytest.mark.CPU
def test_select_action_domain_ids_rejects_misaligned_metadata() -> None:
    with pytest.raises(ValueError, match="one ID per action token"):
        Cosmos3VFMNetwork._select_action_domain_ids(
            torch.tensor([2, 22], dtype=torch.long),
            token_count=4,
        )

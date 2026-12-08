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

"""The public multiview publication is selectable by its alias, like the other published artifacts."""

import pytest

from cosmos_framework.inference.loading.catalog import PUBLIC_MODELS, resolve_public_model

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_transfer_auto_alias_selects_its_published_repository() -> None:
    assert PUBLIC_MODELS["Cosmos3-Nano-Transfer-Auto"] == "nvidia/Cosmos3-Nano-Transfer-Auto"
    assert resolve_public_model("Cosmos3-Nano-Transfer-Auto") == "nvidia/Cosmos3-Nano-Transfer-Auto"

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The public multiview publication is selectable by its alias, like the other published artifacts."""

import pytest

from cosmos_framework.inference.loading.catalog import PUBLIC_MODELS, resolve_public_model

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_transfer_auto_alias_selects_its_published_repository() -> None:
    assert PUBLIC_MODELS["Cosmos3-Nano-Transfer-Auto"] == "nvidia/Cosmos3-Nano-Transfer-Auto"
    assert resolve_public_model("Cosmos3-Nano-Transfer-Auto") == "nvidia/Cosmos3-Nano-Transfer-Auto"

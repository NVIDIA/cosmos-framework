# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

from __future__ import annotations  # noqa: I001

import pytest
from cosmos_framework.tools.tokenizer.radar.republish_shards_in_order import ordered_stems

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_ordered_stems_keeps_reference_order_including_placeholders() -> None:
    assert ordered_stems(["b", "a", "c"], ["a", "b", "c"], rel_path="p/s.tar") == ["a", "b", "c"]


def test_ordered_stems_rejects_missing_reference_clips() -> None:
    with pytest.raises(ValueError, match="missing"):
        ordered_stems(["a", "b"], ["a", "b", "c"], rel_path="p/s.tar")


def test_ordered_stems_rejects_unknown_members() -> None:
    with pytest.raises(ValueError, match="absent"):
        ordered_stems(["a", "extra"], ["a"], rel_path="p/s.tar")

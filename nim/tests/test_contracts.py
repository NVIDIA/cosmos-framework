# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Host-side tests for the Reasoner compilation contract."""

import pytest

from cosmos3_serving.model.contracts import reasoner_compilation_config


def test_all_custom_ops_already_covers_rotary():
    config = reasoner_compilation_config("bf16", {"custom_ops": ["all"]})
    assert config["custom_ops"] == ["all"]


def test_nvfp4_does_not_duplicate_existing_silu():
    config = reasoner_compilation_config("nvfp4", {"custom_ops": ["+silu_and_mul"]})
    assert config["custom_ops"] == ["+silu_and_mul", "+rotary_embedding"]


def test_non_list_custom_ops_is_rejected():
    with pytest.raises(ValueError, match="custom_ops must be a list"):
        reasoner_compilation_config("bf16", {"custom_ops": "all"})

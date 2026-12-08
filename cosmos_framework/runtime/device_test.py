# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""
Usage:
    pytest -v -s imaginaire/utils/misc_test.py
"""

import pytest
import torch

from cosmos_framework.runtime.device import get_data_batch_size, to


@pytest.mark.L0
def test_get_data_batch_size():
    """
    Test get_data_batch_size function.

    This test verifies that the function returns the correct data batch size for various inputs.
    """
    data_batch = {"images": torch.zeros(1, 3, 16, 16), "tokens": torch.zeros(1, 16)}
    assert get_data_batch_size(data_batch) == 1

    data_batch = {"images": torch.zeros(2, 3, 16, 16), "tokens": torch.zeros(2, 16)}
    assert get_data_batch_size(data_batch) == 2

    # Nested dictionary "__url__" without torch tensors - should be skipped
    data_batch = {
        "__key__": "value",
        "__url__": {"k1": "v1", "k2": "v2"},
        "images": torch.zeros(2, 3, 16, 16),
        "tokens": torch.zeros(2, 16),
    }

    assert get_data_batch_size(data_batch) == 2

    # Nested dictionary "image_dict" with torch tensors - should be counted
    data_batch = {
        "__key__": "value",
        "__url__": {"k1": "v1", "k2": "v2"},
        "image_dict": {"images": torch.zeros(2, 3, 16, 16)},
    }
    assert get_data_batch_size(data_batch) == 2

    # Invalid data_batch that should raise ValueError
    invalid_data_batch = {"__key__": "value", "__url__": {"k1": "v1", "k2": "v2"}, "tokens": [0, 1, 2]}
    with pytest.raises(ValueError):
        get_data_batch_size(invalid_data_batch)


@pytest.mark.L0
@pytest.mark.CPU
def test_to_cpu_copy_detaches_tensors_already_on_cpu():
    """``copy=True`` must give CPU tensors their own storage; the default keeps them by reference."""
    step = torch.tensor(1.0)
    state = {"state": {0: {"step": step}}, "param_groups": [{"lr": 0.1, "params": [0]}]}

    by_reference = to(state, device="cpu")
    snapshot = to(state, device="cpu", copy=True)
    step.add_(1)

    assert by_reference["state"][0]["step"] is step
    assert snapshot["state"][0]["step"].item() == 1.0
    assert snapshot["param_groups"] == [{"lr": 0.1, "params": [0]}]

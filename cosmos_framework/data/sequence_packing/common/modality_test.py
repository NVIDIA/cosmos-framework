# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Conditioning metadata matches masks without reading device values."""

import pytest
import torch

from cosmos_framework.data.sequence_packing.common.modality import ModalityData


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("fully_conditioned", [False, True])
def test_conditioning_metadata_matches_manual_masks_without_reading_device_values(fully_conditioned: bool) -> None:
    mask = torch.tensor([[1.0], [1.0 if fully_conditioned else 0.0]])  # [T,1]
    noisy = torch.tensor([] if fully_conditioned else [1], dtype=torch.int64)  # [N_noisy_frames]
    packed = ModalityData(
        condition_mask=[torch.empty_like(mask, device="meta")],  # list[[T,1]]: value reads are forbidden
        noisy_frame_indexes=[noisy],
    )
    manual = ModalityData(condition_mask=[mask])
    assert packed.is_fully_conditioned() == manual.is_fully_conditioned() == fully_conditioned

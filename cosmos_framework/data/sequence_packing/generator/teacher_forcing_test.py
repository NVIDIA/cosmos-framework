# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


import pytest
import torch

from cosmos_framework.data.sequence_packing import ModalityData, PackedSequence
from cosmos_framework.data.sequence_packing.generator.packers import make_teacher_forcing_clean_pack


@pytest.mark.L0
class TestTeacherForcingCleanPack:
    def test_clean_pack_metadata_is_conditioning_only(self) -> None:
        modality = ModalityData(
            sequence_indexes=torch.arange(4, dtype=torch.long),  # [N]
            mse_loss_indexes=torch.arange(4, dtype=torch.long),  # [N]
            timesteps=torch.ones(4, dtype=torch.float32),  # [N]
            condition_mask=[torch.zeros(2, 1, 1)],  # list of [T,H,W]
            noisy_frame_indexes=[torch.arange(2, dtype=torch.long)],  # list of [T]
        )
        packed = PackedSequence(vision=modality)

        clean_pack = make_teacher_forcing_clean_pack(packed)

        assert isinstance(clean_pack, PackedSequence)
        assert isinstance(clean_pack.vision, ModalityData)
        assert isinstance(clean_pack.vision.mse_loss_indexes, torch.Tensor)
        assert isinstance(clean_pack.vision.timesteps, torch.Tensor)
        assert torch.equal(clean_pack.vision.condition_mask[0], torch.ones_like(modality.condition_mask[0]))
        assert clean_pack.vision.mse_loss_indexes.numel() == 0
        assert clean_pack.vision.timesteps.numel() == 0
        assert clean_pack.vision.noisy_frame_indexes[0].numel() == 0
        assert modality.mse_loss_indexes.numel() == 4

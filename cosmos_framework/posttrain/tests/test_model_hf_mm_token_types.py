# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Processed-media batches get the per-token modality ids Transformers' processors would have returned."""

from __future__ import annotations

import pytest
import torch

from cosmos_framework.posttrain.model.hf import mm_token_type_ids

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_image_and_video_placeholders_get_their_modality_ids() -> None:
    ids = torch.tensor([[1, 9, 9, 2, 7, 7, 7, 3]])  # [1,8]: image placeholders 9, video placeholders 7
    types = mm_token_type_ids(ids, image_token_id=9, video_token_id=7)
    assert types.dtype == torch.int32
    assert types.tolist() == [[0, 1, 1, 0, 2, 2, 2, 0]]
    assert mm_token_type_ids(ids, image_token_id=9, video_token_id=None).tolist() == [[0, 1, 1, 0, 0, 0, 0, 0]]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The request facade retains one frame-math implementation and identity."""

import pytest

from cosmos_framework.model.tokenizer.visual.uniae import adapters, frame_math

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_frame_rounding_facade_preserves_canonical_identity() -> None:
    assert adapters.ceil_uniae_num_video_frames is frame_math.ceil_uniae_num_video_frames

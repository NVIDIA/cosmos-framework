# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest
import torch

from cosmos_framework.data.generator.conditioning.action_stream_views import stream_views_from_batch
from cosmos_framework.data.sequence_packing.generator.packing_test_utils import make_packer

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_stream_views_are_read_per_sample_or_not_at_all() -> None:
    assert stream_views_from_batch({"video": [None]}, 1) is None
    batch = {"action_stream_view_index": [torch.tensor([2, 2]), None, torch.tensor([[0], [1]])]}
    assert stream_views_from_batch(batch, 3) == [(2, 2), (), (0, 1)]
    with pytest.raises(ValueError, match="2 entries for 3 samples"):
        stream_views_from_batch({"action_stream_view_index": [torch.tensor([0]), None]}, 3)


def test_the_packed_sequence_carries_the_views_and_physical_action_times() -> None:
    pack, data = make_packer("mixed")
    data.action_stream_views = [(), (0,)]
    packed = pack(torch.zeros(2))  # the per-sample input timesteps

    assert packed.action_stream_views == [(), (0,)]
    # The packer keeps each action item's physical clock: (step + start offset) / action fps.
    offset = pack.args[0][1].action_start_frame_offset  # the plan's own start (1 by default)
    assert torch.allclose(packed.action.frame_timestamps[0], (torch.arange(3, dtype=torch.float32) + offset) / 24.0)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Parity contracts for owner packing and cached layouts."""

import pytest
import torch

from cosmos_framework.data.sequence_packing.generator.packing_test_utils import (
    assert_packing_equal,
    make_packer,
)
from cosmos_framework.data.sequence_packing.generator.training_template import (
    TrainingPackingTemplate,
    prepare_host_metadata,
)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("kind,frames", [("vision", 1), ("mixed", 1), ("multiview", 1), ("causal", 3)])
def test_template_matches_live_packing_and_keeps_cache_immutable(kind: str, frames: int) -> None:
    pack, data = make_packer(kind)
    prepare_host_metadata(data)
    template = TrainingPackingTemplate.build(pack, 2, frames)
    template.packed.prepare_sequence_pack_metadata()
    cached = template.packed.vision.timesteps.clone()  # [N_noisy_tokens]
    for uniform in (True, False):
        schedule = torch.full((2, frames), 0.7) if uniform else torch.arange(2 * frames).reshape(2, frames) / 7  # [B,T]
        actual = template.bind(schedule)
        expected = pack(schedule)
        expected.prepare_sequence_pack_metadata()
        assert_packing_equal(actual, expected)
        assert_packing_equal(actual.get_sequence_pack_metadata(), expected.get_sequence_pack_metadata())
        assert actual.vision is not template.packed.vision
        actual.vision.tokens = []
        assert template.packed.vision.tokens
        torch.testing.assert_close(template.packed.vision.timesteps, cached)
    with pytest.raises(ValueError, match="Schedule shape"):
        template.bind(torch.zeros(1, frames))  # [1,T]

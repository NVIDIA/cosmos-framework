# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch

from cosmos_framework.model.attention.natten import (
    NATTEN_VARLEN_MULTI_DIM_VERSION,
    natten_version_satisfies,
)
from cosmos_framework.model.attention.natten_metadata import generate_temporal_causal_natten_metadata

_NATTEN_VARLEN = natten_version_satisfies(NATTEN_VARLEN_MULTI_DIM_VERSION)
_requires_natten_varlen = pytest.mark.skipif(
    not _NATTEN_VARLEN, reason=f"requires natten >= {NATTEN_VARLEN_MULTI_DIM_VERSION}"
)


# =============================================================================
# P. generate_temporal_causal_natten_metadata
# =============================================================================


@pytest.mark.L0
@_requires_natten_varlen
class TestGenerateTemporalCausalNattenMetadata:
    """Tests for generate_temporal_causal_natten_metadata."""

    def test_metadata_uniform(self):
        """Uniform shapes → list of num_layers dicts, each not None."""
        num_layers = 4
        metadata_list = generate_temporal_causal_natten_metadata(
            vision_token_shapes=[(3, 4, 4)],
            num_action_tokens_per_supertoken=4,
            num_layers=num_layers,
            head_dim=64,
            device=torch.device("cuda"),
            dtype=torch.bfloat16,
            requires_grad=False,
        )
        assert len(metadata_list) == num_layers
        for m in metadata_list:
            assert m is not None
        # All layers share the same metadata object
        assert metadata_list[0] is metadata_list[1]

    def test_metadata_variable_t(self):
        """Variable T per sample → list of dicts encoding different layouts."""
        metadata_list = generate_temporal_causal_natten_metadata(
            vision_token_shapes=[(2, 4, 4), (5, 4, 4)],
            num_action_tokens_per_supertoken=4,
            num_layers=2,
            head_dim=64,
            device=torch.device("cuda"),
            dtype=torch.bfloat16,
            requires_grad=False,
        )
        assert len(metadata_list) == 2
        assert metadata_list[0] is not None

    def test_metadata_variable_hw(self):
        """Same T, variable (H, W) per sample → different S per sample."""
        metadata_list = generate_temporal_causal_natten_metadata(
            vision_token_shapes=[(3, 2, 2), (3, 4, 4)],
            num_action_tokens_per_supertoken=4,
            num_layers=1,
            head_dim=64,
            device=torch.device("cuda"),
            dtype=torch.bfloat16,
            requires_grad=False,
        )
        assert len(metadata_list) == 1
        assert metadata_list[0] is not None

    def test_metadata_variable_thw(self):
        """All three (T, H, W) vary per sample."""
        metadata_list = generate_temporal_causal_natten_metadata(
            vision_token_shapes=[(2, 2, 2), (4, 4, 4), (3, 2, 4)],
            num_action_tokens_per_supertoken=4,
            num_layers=3,
            head_dim=64,
            device=torch.device("cuda"),
            dtype=torch.bfloat16,
            requires_grad=False,
        )
        assert len(metadata_list) == 3
        assert metadata_list[0] is not None

    def test_metadata_t1(self):
        """T=1 (AR frame 0): metadata is None; falls back to dense attention (T=1 is unsupported by NATTEN)."""
        metadata_list = generate_temporal_causal_natten_metadata(
            vision_token_shapes=[(1, 4, 4)],
            num_action_tokens_per_supertoken=4,
            num_layers=1,
            head_dim=64,
            device=torch.device("cuda"),
            dtype=torch.bfloat16,
            requires_grad=False,
        )
        assert len(metadata_list) == 1
        assert metadata_list[0] is None

    def test_metadata_all_tgt1_returns_non_none(self):
        """All T≥2 → no fallback; every metadata entry is non-None."""
        metadata_list = generate_temporal_causal_natten_metadata(
            vision_token_shapes=[(2, 4, 4), (3, 4, 4)],
            num_action_tokens_per_supertoken=4,
            num_layers=2,
            head_dim=64,
            device=torch.device("cuda"),
            dtype=torch.bfloat16,
            requires_grad=False,
        )
        assert all(m is not None for m in metadata_list)


# These two tests exercise early-exit paths and do not require NATTEN.
@pytest.mark.L0
def test_natten_metadata_all_t1_returns_none_list():
    """All T=1 batch → [None] * num_layers (trivially causal, dense == causal)."""
    num_layers = 3
    metadata_list = generate_temporal_causal_natten_metadata(
        vision_token_shapes=[(1, 4, 4), (1, 4, 4)],
        num_action_tokens_per_supertoken=4,
        num_layers=num_layers,
        head_dim=64,
        device=torch.device("cpu"),
        dtype=torch.float32,
        requires_grad=False,
    )
    assert len(metadata_list) == num_layers
    assert all(m is None for m in metadata_list)


@pytest.mark.L0
def test_natten_metadata_mixed_t1_and_tgt1_raises():
    """Mixed T=1 and T>1 batch → ValueError (falling back to dense breaks temporal causality)."""
    with pytest.raises(ValueError, match="Mixed T=1 and T>1"):
        generate_temporal_causal_natten_metadata(
            vision_token_shapes=[(1, 4, 4), (3, 4, 4)],
            num_action_tokens_per_supertoken=4,
            num_layers=1,
            head_dim=64,
            device=torch.device("cpu"),
            dtype=torch.float32,
            requires_grad=False,
        )

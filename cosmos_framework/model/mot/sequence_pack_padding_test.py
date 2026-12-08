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

"""Preserve legacy CP token boundaries while keeping padding segments nonempty."""

import pytest
import torch

from cosmos_framework.data.sequence_packing.common.sequence_pack_metadata import (
    prepare_sequence_pack_metadata,
)
from cosmos_framework.model.mot.sequence_pack import _sequence_pack_from_prepared_metadata


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("causal", "gen", "cp", "padded_causal", "padded_gen"),
    [(2921, 12734, 4, 2928, 12740), (3, 7, 4, 8, 12), (4, 8, 4, 8, 12), (2, 3, 1, 3, 4)],
)
def test_cp_padding_preserves_legacy_shard_boundaries(
    causal: int, gen: int, cp: int, padded_causal: int, padded_gen: int
) -> None:
    # The large case is the saved parity batch; the others cover rounding edges.
    x = torch.arange(causal + gen, dtype=torch.float32).reshape(-1, 1).requires_grad_()
    metadata = prepare_sequence_pack_metadata(
        sample_lens=[causal + gen],
        split_lens=[causal, gen],
        attn_modes=["causal", "full"],
        packed_und_token_indexes=torch.arange(causal),
        device=x.device,
    )
    pack = _sequence_pack_from_prepared_metadata(
        packed_sequence=x,
        sample_lens=[causal + gen],
        prepared_metadata=metadata,
        is_image_batch=False,
        cp_world_size=cp,
        pad_for_cuda_graphs=False,
        full_seq_alignment=1,
        causal_seq_alignment=1,
    )
    assert pack["causal_seq"].shape == (padded_causal, 1)
    assert pack["full_only_seq"].shape == (padded_gen, 1)
    assert pack["_causal_seq_offsets"].tolist() == [0, causal, padded_causal]
    assert pack["_full_only_seq_offsets"].tolist() == [0, gen, padded_gen]
    assert torch.count_nonzero(pack["causal_seq"][causal:]) == 0
    assert torch.count_nonzero(pack["full_only_seq"][gen:]) == 0
    (pack["causal_seq"].sum() + pack["full_only_seq"].sum()).backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))

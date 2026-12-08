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

from typing import cast

import pytest
import torch

from cosmos_framework.data.sequence_packing.generator.sequence_packing_test import (
    _prepare_test_sequence_pack_fields,
)
from cosmos_framework.model.mot.sequence_pack import (
    from_mode_splits,
    get_all_seq_unpadded,
    get_num_real_samples,
    has_pad_segment,
)
from cosmos_framework.runtime.assembly_test import _two_way_pack
from cosmos_framework.runtime.manifests.mot import build_packed_sequence


@pytest.mark.L0
def test_get_all_seq_empty_causal_seq():
    """Regression test: get_all_seq_unpadded must not crash when causal_seq is empty [0, H].

    Bug: In the gen_only forward path (AR frame 1+), each decoder layer outputs causal_seq=[0,H]
    because und tokens are skipped (their KV is cached). get_all_seq_unpadded then tried to assign
    pack["causal_seq"][:N_causal] of shape [0,H] into N_causal positions → RuntimeError.
    Fix: guard assignments with shape[0] > 0 check.
    """
    H = 8
    n_causal = 90
    n_full = 30

    meta = _prepare_test_sequence_pack_fields(
        sample_lens=[n_causal + n_full],
        split_lens=[n_causal, n_full],
        attn_modes=["causal", "full"],
    )
    meta["is_sharded"] = False

    # Simulate gen_only path output: causal_seq is empty, full_only_seq has real values
    causal_seq = torch.empty(0, H)
    full_only_seq = torch.ones(n_full, H)
    pack = from_mode_splits(causal_seq, full_only_seq, meta)

    # Must not raise RuntimeError
    out = get_all_seq_unpadded(pack)

    assert out.shape == (n_causal + n_full, H)
    # gen (full_only) positions are filled correctly
    assert out[meta["_full_indices"]].equal(full_only_seq)
    # und (causal) positions are left as zeros
    assert out[meta["_causal_indices"]].equal(torch.zeros(n_causal, H))


@pytest.mark.L0
def test_get_all_seq_empty_full_only_seq():
    """Symmetry: get_all_seq_unpadded must not crash when full_only_seq is empty [0, H]."""
    H = 8
    n_causal = 90
    n_full = 30

    meta = _prepare_test_sequence_pack_fields(
        sample_lens=[n_causal + n_full],
        split_lens=[n_causal, n_full],
        attn_modes=["causal", "full"],
    )
    meta["is_sharded"] = False

    causal_seq = torch.ones(n_causal, H)
    full_only_seq = torch.empty(0, H)
    pack = from_mode_splits(causal_seq, full_only_seq, meta)

    out = get_all_seq_unpadded(pack)

    assert out.shape == (n_causal + n_full, H)
    assert out[meta["_causal_indices"]].equal(causal_seq)
    assert out[meta["_full_indices"]].equal(torch.zeros(n_full, H))


@pytest.mark.L0
@pytest.mark.CPU
def test_get_num_real_samples_excludes_the_pad_segment() -> None:
    """The pad segment is a pseudo-sample and must not be counted as one.

    ``sample_offsets`` describes it as a segment like any other, so the raw segment count is one
    too many on a padded pack. That difference is load-bearing: ``_use_varlen`` branches on this
    count, and counting the segment would take a one-sample pack to two and put it on the varlen
    path instead of the dense one.
    """
    device = torch.device("cpu")
    und_lens, gen_lens = (12, 20), (100, 140)
    x = torch.randn(sum(und_lens) + sum(gen_lens), 4, 64, device=device)
    pack = _two_way_pack(x, und_lens, gen_lens, full_seq_alignment=128, causal_seq_alignment=128)

    assert has_pad_segment(pack)
    assert pack["sample_offsets"].shape[0] - 1 == len(und_lens) + 1, (
        "the offsets should describe one segment per sample plus the pad segment"
    )
    assert get_num_real_samples(pack) == len(und_lens)


@pytest.mark.L0
@pytest.mark.CPU
def test_get_num_real_samples_counts_every_segment_without_a_pad_segment() -> None:
    """With no pad segment every segment is a real sample, so nothing is subtracted."""
    device = torch.device("cpu")
    gen_len = 100
    x = torch.randn(gen_len, 4, 64, device=device)
    pack = build_packed_sequence(
        "two_way",
        packed_sequence=x,
        attn_modes=["full"],
        split_lens=[gen_len],
        sample_lens=[gen_len],
        packed_und_token_indexes=cast(torch.LongTensor, torch.empty(0, dtype=torch.long, device=device)),
        packed_gen_token_indexes=cast(torch.LongTensor, torch.arange(gen_len, dtype=torch.long, device=device)),
        num_heads=x.shape[-2],
        head_dim=x.shape[-1],
        num_layers=1,
        full_seq_alignment=1,
        causal_seq_alignment=1,
    )[0]

    assert not has_pad_segment(pack)
    assert get_num_real_samples(pack) == 1

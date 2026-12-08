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

"""Offline parity tests for VLM true sequence packing.

GPU-free, data-free proofs of the three packed-vs-padded invariants that the on-cluster A/B
then confirms at scale:

  * Packer cost: with ``true_packing`` the batch cost is ``round16(Sum L_i)`` (no per-sample
    padding), so a length-varied stream packs strictly denser than the padded ``k*round16(max L)``.
  * Collate assembler: ``_collate_true_packing`` builds ONE ``B=1`` row, correct ``cu_seqlens``
    (one segment per sample + a masked FP8 pad tail), boundary-masked labels (the cross-sample
    next-token pairs are killed), and telemetry (``content_tokens`` / ``supervised_tokens``) that is
    byte-identical to the padded collate so the A/B columns are comparable.
  * Packed position ids: ``build_packed_position_ids`` equals the unmodified per-sample
    ``get_rope_index`` evaluated on each sample in isolation, concatenated -- the RoPE parity proof.
    Covered for text, image, video, and mixed image+video / multi-video / varied-T streams: packing is
    batching-only and introduces NO new temporal interpretation (the MoT generator-mRoPE lesson), and
    image/video grids are consumed strictly in sample order.

The full forward/loss parity ("the gate") needs a real qwen3_vl forward and is exercised by the
on-cluster parity A/B; these CPU tests prove the data-side construction it relies on.

Run inside the the internal repository container, e.g.::

    pytest projects/cosmos3/cosmos3/datasets/tests/test_true_packing.py
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

# Pure CPU constructions (no GPU, no dataset, <30s): mark L0+CPU so the collection hook keeps them
# (an unmarked test is skipped and auto-marked GPU). Mirrors test_packing_iterable_dataset.py.
pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_hf_forward_allowlist_carries_standard_varlen_protocol() -> None:
    import torch.nn as nn

    from cosmos_framework.model.reasoner.hf_model import HFModel

    assert {
        "cu_seq_lens_q",
        "cu_seq_lens_k",
        "max_length_q",
        "max_length_k",
    } <= HFModel._FORWARD_KWARGS_PASSTHROUGHS

    class _Backbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen: dict[str, object] = {}

        def forward(self, input_ids: torch.Tensor, **kwargs):
            self.seen = kwargs
            return SimpleNamespace(logits=input_ids.float())

    wrapper = HFModel.__new__(HFModel)
    nn.Module.__init__(wrapper)
    wrapper.model = _Backbone()
    wrapper.hf_config = SimpleNamespace(model_type="qwen3_vl")
    wrapper._forward_keys_cache = None
    wrapper._logged_dropped_forward_keys = False
    cu = torch.tensor([0, 4], dtype=torch.int32)
    wrapper(
        input_ids=torch.ones(1, 4, dtype=torch.long),
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=4,
        max_length_k=4,
        cu_seqlens=cu,
        max_seqlen=4,
    )
    assert wrapper.model.seen["cu_seq_lens_q"] is cu
    assert wrapper.model.seen["cu_seq_lens_k"] is cu
    assert wrapper.model.seen["max_length_q"] == wrapper.model.seen["max_length_k"] == 4
    assert "cu_seqlens" not in wrapper.model.seen and "max_seqlen" not in wrapper.model.seen

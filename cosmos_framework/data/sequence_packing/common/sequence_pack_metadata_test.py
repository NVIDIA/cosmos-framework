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

"""Behavior tests for prepared sequence-pack metadata."""

from typing import Any

import pytest
import torch

from cosmos_framework.contracts.representation import SequencePackMetadataPort
from cosmos_framework.data.sequence_packing.common.sequence import PackedSequence
from cosmos_framework.data.sequence_packing.common.sequence_pack_metadata import (
    _compute_mode_indices_and_offsets,
    _find_non_causal_text_token_idx,
    prepare_sequence_pack_metadata,
    to_device_nonblocking,
)


def _read_metadata(metadata: SequencePackMetadataPort) -> dict[str, Any]:
    assert metadata.matches_layout([5], [2, 3], ["causal", "full"], torch.device("cpu"))
    assert not metadata.matches_layout([6], [2, 3], ["causal", "full"], torch.device("cpu"))
    return metadata.as_sequence_pack_fields()


def test_packed_sequence_prepares_and_caches_layout_metadata() -> None:
    """Prepared metadata preserves the split layout and is cached on its data owner."""
    packed = PackedSequence(
        sample_lens=[5],
        split_lens=[2, 3],
        attn_modes=["causal", "full"],
        sequence_length=5,
        text_ids=torch.tensor([11, 12], dtype=torch.long),  # [N_text]
        text_indexes=torch.tensor([0, 1], dtype=torch.long),  # [N_text]
        position_ids=torch.zeros((3, 5), dtype=torch.long),  # [3,N_tokens]
    )

    assert packed.get_sequence_pack_metadata() is None
    packed.prepare_sequence_pack_metadata()
    metadata = packed.get_sequence_pack_metadata()
    assert metadata is not None
    assert packed.get_sequence_pack_metadata() is metadata

    fields = _read_metadata(metadata)
    assert set(fields) == {
        "sample_offsets",
        "max_sample_len",
        "max_causal_len",
        "max_full_len",
        "_causal_indices",
        "_full_indices",
        "_causal_seq_offsets",
        "_full_only_seq_offsets",
        "_causal_sample_ids",
        "_full_only_sample_ids",
        "_num_causal_tokens",
        "_num_full_tokens",
        "_caption_seq_offsets",
        "max_caption_len",
        "split_lens",
        "attn_modes",
    }
    assert fields["max_sample_len"] == 5
    assert fields["max_causal_len"] == 2
    assert fields["max_full_len"] == 3
    assert fields["_num_causal_tokens"] == 2
    assert fields["_num_full_tokens"] == 3
    assert fields["split_lens"] == [2, 3]
    assert fields["attn_modes"] == ["causal", "full"]
    torch.testing.assert_close(fields["sample_offsets"], torch.tensor([0, 5], dtype=torch.int32))
    torch.testing.assert_close(fields["_causal_indices"], torch.tensor([0, 1], dtype=torch.int32))
    torch.testing.assert_close(fields["_full_indices"], torch.tensor([2, 3, 4], dtype=torch.int32))
    torch.testing.assert_close(fields["_causal_seq_offsets"], torch.tensor([0, 2], dtype=torch.int32))
    torch.testing.assert_close(fields["_full_only_seq_offsets"], torch.tensor([0, 3], dtype=torch.int32))
    torch.testing.assert_close(fields["_causal_sample_ids"], torch.tensor([0, 0], dtype=torch.int64))
    torch.testing.assert_close(fields["_full_only_sample_ids"], torch.tensor([0, 0, 0], dtype=torch.int64))
    # One caption per sample: the caption offsets are the per-sample causal ones.
    torch.testing.assert_close(fields["_caption_seq_offsets"], torch.tensor([0, 2], dtype=torch.int32))
    assert fields["max_caption_len"] == 2


def _caption_metadata(text_caption_lens: list[list[int]] | None) -> object:
    """Metadata for one 100-token causal split, subdivided however the caller says."""
    return prepare_sequence_pack_metadata(
        sample_lens=[100 + 7],
        split_lens=[100, 7],
        attn_modes=["causal", "full"],
        packed_und_token_indexes=torch.empty(0, dtype=torch.long),  # [0]
        device=torch.device("cpu"),
        text_caption_lens=text_caption_lens,
    )


@pytest.mark.L0
def test_caption_offsets_subdivide_the_causal_stream_per_caption() -> None:
    """Requirement: each caption attends autoregressively over itself and no further.

    The causal self-attention pass is varlen over these offsets, so one range per caption is
    exactly "no caption sees another".
    """
    meta = prepare_sequence_pack_metadata(
        sample_lens=[5 + 7, 4 + 6],
        split_lens=[5, 7, 4, 6],
        attn_modes=["causal", "full", "causal", "full"],
        packed_und_token_indexes=torch.empty(0, dtype=torch.long),  # [0]
        device=torch.device("cpu"),
        text_caption_lens=[[3, 2], [1, 3]],
    )

    # Per-sample boundaries stay [0, 5, 9]; the caption ones cut inside each sample.
    assert torch.equal(meta.causal_seq_offsets, torch.tensor([0, 5, 9], dtype=torch.int32))
    assert meta.caption_seq_offsets is not None
    assert torch.equal(meta.caption_seq_offsets, torch.tensor([0, 3, 5, 6, 9], dtype=torch.int32))
    assert meta.max_caption_len == 3, "the varlen pass sizes on the longest caption, not the sample"


@pytest.mark.L0
@pytest.mark.parametrize("text_caption_lens", [[[5], [3]], None])
def test_caption_offsets_are_the_causal_offsets_when_every_sample_packs_one_caption(
    text_caption_lens: list[list[int]] | None,
) -> None:
    """One caption per sample is already what causal_seq_offsets says, so the caption field equals it.

    It stays a tensor rather than ``None`` so compiled layers see one input type for every pack.
    """
    meta = prepare_sequence_pack_metadata(
        sample_lens=[5 + 7, 3 + 4],
        split_lens=[5, 7, 3, 4],
        attn_modes=["causal", "full", "causal", "full"],
        packed_und_token_indexes=torch.empty(0, dtype=torch.long),  # [0]
        device=torch.device("cpu"),
        text_caption_lens=text_caption_lens,
    )

    assert torch.equal(meta.caption_seq_offsets, meta.causal_seq_offsets)
    assert meta.caption_seq_offsets.tolist() == [0, 5, 8]
    assert meta.max_caption_len == meta.max_causal_len == 5


@pytest.mark.L0
def test_compiled_caption_read_does_not_recompile_between_caption_layouts() -> None:
    """A compiled layer reading the caption offsets compiles once for both caption layouts.

    Packs with one caption per sample used to carry ``None`` here and packs with per-view
    captions a tensor, so a compiled layer guarded on the type and compiled once per layout.
    """
    import torch.fx.experimental._config
    from torch._dynamo.testing import CompileCounter

    def caption_boundaries(pack: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        # Reads both offsets, as the multiview causal-text pass does: the caption offsets replace the
        # per-sample ones when present. Reading both also guards on whether they are one tensor, so a
        # pack whose two offsets were the same object would recompile against one where they are not.
        causal_offsets = pack["_causal_seq_offsets"]
        caption_offsets = pack["_caption_seq_offsets"]
        if caption_offsets is None:
            caption_offsets = causal_offsets
        return caption_offsets * 2, causal_offsets * 2  # [N_captions+1], [N_samples+1]

    def pack_fields(text_caption_lens: list[list[int]]) -> dict[str, Any]:
        return prepare_sequence_pack_metadata(
            sample_lens=[5 + 7, 4 + 6],
            split_lens=[5, 7, 4, 6],
            attn_modes=["causal", "full", "causal", "full"],
            packed_und_token_indexes=torch.empty(0, dtype=torch.long),  # [0]
            device=torch.device("cpu"),
            text_caption_lens=text_caption_lens,
        ).as_sequence_pack_fields()

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(caption_boundaries, backend=counter, dynamic=True)
    # As the multiview recipes compile (trainer.compile_config.use_duck_shape=False): with duck shapes the
    # two offsets' equal lengths in a one-caption pack would share a symbol and recompile on their own.
    with torch.fx.experimental._config.patch(use_duck_shape=False):
        one_caption = compiled(pack_fields([[5], [4]]))
        per_view = compiled(pack_fields([[3, 2], [1, 3]]))
    torch._dynamo.reset()

    assert one_caption[0].tolist() == [0, 10, 18]
    assert per_view[0].tolist() == [0, 6, 10, 12, 18]
    assert per_view[1].tolist() == [0, 10, 18]
    assert counter.frame_count == 1


@pytest.mark.L0
def test_matches_layout_separates_two_subdivisions_of_one_split() -> None:
    """The caption layout is part of the layout: same splits, different caption boundaries.

    ``sample_lens``, ``split_lens`` and ``attn_modes`` are identical for both packs, so without
    the caption layout the guard would hand one pack's boundaries to the other.
    """
    meta = _caption_metadata([[50, 50]])
    args = ([100 + 7], [100, 7], ["causal", "full"], torch.device("cpu"))

    assert meta.matches_layout(*args, [[50, 50]])
    assert not meta.matches_layout(*args, [[30, 70]])
    assert not meta.matches_layout(*args, None), "a per-view pack must not match a caption-less one"


@pytest.mark.L0
def test_matches_layout_treats_one_caption_per_sample_as_no_caption_layout() -> None:
    """They build identical metadata, so the guard must not separate them."""
    args = ([100 + 7], [100, 7], ["causal", "full"], torch.device("cpu"))

    assert _caption_metadata(None).matches_layout(*args, [[100]])
    assert _caption_metadata([[100]]).matches_layout(*args, None)


@pytest.mark.L0
def test_caption_offsets_reject_a_layout_that_does_not_tile_its_causal_split() -> None:
    """The caption lengths and the split lengths come from different bookkeeping; cross-check."""
    with pytest.raises(ValueError, match="must tile the split exactly"):
        prepare_sequence_pack_metadata(
            sample_lens=[5 + 7],
            split_lens=[5, 7],
            attn_modes=["causal", "full"],
            packed_und_token_indexes=torch.empty(0, dtype=torch.long),  # [0]
            device=torch.device("cpu"),
            text_caption_lens=[[3, 3]],  # 6 tokens for a 5-token split
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_sequence_pack_sample_ids_follow_samples_across_multiple_splits() -> None:
    metadata = prepare_sequence_pack_metadata(
        sample_lens=[4, 3],
        split_lens=[1, 1, 2, 2, 1],
        attn_modes=["causal", "full", "causal", "causal", "full"],
        packed_und_token_indexes=torch.tensor([0, 2, 3, 4, 5]),  # [N_causal]
        device=torch.device("cpu"),
    ).as_sequence_pack_fields()

    torch.testing.assert_close(metadata["_causal_sample_ids"], torch.tensor([0, 0, 0, 1, 1]))  # [N_causal]
    torch.testing.assert_close(metadata["_full_only_sample_ids"], torch.tensor([0, 1]))  # [N_full]


@pytest.mark.L0
@pytest.mark.CPU
def test_to_device_nonblocking_is_identity_on_the_same_device() -> None:
    tensor = torch.arange(6, dtype=torch.int32)
    assert to_device_nonblocking(tensor, "cpu") is tensor
    assert to_device_nonblocking(tensor, torch.device("cpu")) is tensor
    empty = torch.empty(0, dtype=torch.int64)
    assert to_device_nonblocking(empty, "cpu").numel() == 0


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_to_device_nonblocking_is_identity_for_a_tensor_on_the_current_cuda_device() -> None:
    """``"cuda"`` names the current device, so a tensor already there is returned as it is."""
    tensor = torch.arange(6, dtype=torch.int32, device="cuda")
    assert to_device_nonblocking(tensor, "cuda") is tensor
    assert to_device_nonblocking(tensor, torch.device("cuda", torch.cuda.current_device())) is tensor
    moved = to_device_nonblocking(torch.arange(6, dtype=torch.int32), "cuda")
    assert moved.device == tensor.device and torch.equal(moved, tensor)


@pytest.mark.L0
@pytest.mark.CPU
def test_metadata_from_host_indexes_matches_metadata_from_device_indexes() -> None:
    """``PackedSequence.to_cuda`` validates the layout with the host copy of ``text_indexes``;
    the result must not depend on which copy is handed in."""
    sample_lens = [7, 5]
    split_lens = [3, 4, 2, 3]
    attn_modes = ["causal", "full", "causal", "full"]
    text_indexes = torch.tensor([0, 1, 2, 7, 8], dtype=torch.int64)
    reference = prepare_sequence_pack_metadata(
        sample_lens=sample_lens,
        split_lens=split_lens,
        attn_modes=attn_modes,
        packed_und_token_indexes=text_indexes,
        device=torch.device("cpu"),
    )
    other = prepare_sequence_pack_metadata(
        sample_lens=sample_lens,
        split_lens=split_lens,
        attn_modes=attn_modes,
        packed_und_token_indexes=text_indexes.clone(),
        device=torch.device("cpu"),
    )
    for name in vars(reference):
        a, b = getattr(reference, name), getattr(other, name)
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b), name
        else:
            assert a == b, name


@pytest.mark.L0
@pytest.mark.CPU
def test_interval_metadata_preserves_order_zero_splits_and_deduplication() -> None:
    modes = ["full", "causal", "full", "noise", "full"]
    lengths = [0, 3, 1000000, 2, 4]
    indexes = [1000007, 3, 3, 0, 1000005, -1, 1000009]
    assert _find_non_causal_text_token_idx(modes, lengths, indexes) == [0, 1000000, 1000002]
    for mode in ("causal", "full", "noise", "absent"):
        actual, offsets = _compute_mode_indices_and_offsets(lengths, modes, mode, torch.device("cpu"))
        expected: list[int] = []
        expected_offsets = [0]
        start = 0
        for length, attn in zip(lengths, modes):
            if attn == mode:
                expected.extend(range(start, start + length))
                expected_offsets.append(len(expected))
            start += length
        torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.int32))  # [N_mode]
        assert offsets.tolist() == expected_offsets

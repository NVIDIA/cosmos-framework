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

"""Prepared layout metadata for the canonical packed-sequence representation."""

from bisect import bisect_left
from dataclasses import dataclass
from typing import Any, List

import numpy as np
import torch


@dataclass(frozen=True)
class SequencePackMetadata:
    """Validated, device-specific metadata for one packed-sequence layout."""

    sample_lens: tuple[int, ...]
    split_lens: tuple[int, ...]
    attn_modes: tuple[str, ...]
    device: torch.device
    sample_offsets: torch.Tensor
    max_sample_len: int
    max_causal_len: int
    max_full_len: int
    causal_indices: torch.Tensor
    full_indices: torch.Tensor
    causal_seq_offsets: torch.Tensor
    full_only_seq_offsets: torch.Tensor
    causal_sample_ids: torch.Tensor  # [N_causal_tokens]
    full_only_sample_ids: torch.Tensor  # [N_full_tokens]
    num_causal_tokens: int
    num_full_tokens: int
    # Per-view captions: the causal stream's varlen boundaries subdivided one range per
    # caption instead of one per sample, so each caption attends causally over itself and no
    # further. When every sample packs a single caption this is a copy of causal_seq_offsets,
    # which leaves the causal pass on the per-sample boundaries exactly as before.
    caption_seq_offsets: torch.Tensor  # [N_captions+1]
    max_caption_len: int
    # The caption subdivision these offsets were built from, normalized so that "one caption per
    # sample" and "no caption layout" are the same value -- they produce identical metadata.
    # Kept alongside the offsets so ``matches_layout`` can compare a layout the offsets alone
    # cannot: two packs can agree on every split length and still subdivide a split differently.
    caption_lens: tuple[tuple[int, ...], ...] | None

    def matches_layout(
        self,
        sample_lens: list[int],
        split_lens: list[int],
        attn_modes: list[str],
        device: torch.device,
        text_caption_lens: list[list[int]] | None = None,
    ) -> bool:
        """Return whether this metadata describes the supplied layout.

        ``text_caption_lens`` is part of the layout, not a detail of it: a 100-token causal
        split subdivided ``[50, 50]`` and one subdivided ``[30, 70]`` agree on ``sample_lens``,
        ``split_lens`` and ``attn_modes`` while placing every caption boundary differently, so
        reusing one pack's metadata for the other would attend the wrong ranges.
        """
        return (
            self.sample_lens == tuple(sample_lens)
            and self.split_lens == tuple(split_lens)
            and self.attn_modes == tuple(attn_modes)
            and self.device == device
            and self.caption_lens == _normalize_caption_layout(text_caption_lens)
        )

    def as_sequence_pack_fields(self) -> dict[str, Any]:
        """Return the legacy SequencePack mapping backed by these tensors."""
        return {
            "sample_offsets": self.sample_offsets,
            "max_sample_len": self.max_sample_len,
            "max_causal_len": self.max_causal_len,
            "max_full_len": self.max_full_len,
            "_causal_indices": self.causal_indices,
            "_full_indices": self.full_indices,
            "_causal_seq_offsets": self.causal_seq_offsets,
            "_full_only_seq_offsets": self.full_only_seq_offsets,
            "_causal_sample_ids": self.causal_sample_ids,
            "_full_only_sample_ids": self.full_only_sample_ids,
            "_num_causal_tokens": self.num_causal_tokens,
            "_num_full_tokens": self.num_full_tokens,
            "split_lens": list(self.split_lens),
            "attn_modes": list(self.attn_modes),
            "_caption_seq_offsets": self.caption_seq_offsets,
            "max_caption_len": self.max_caption_len,
        }


def _find_non_causal_text_token_idx(
    attn_modes: List[str], split_lens: List[int], und_token_indexes: List[int]
) -> List[int]:
    """
    Find the indexes of the "und" tokens that are under the "full" mode.
    This are indices into the full_only_seq.
    """
    # Return indexes *into* full_only_seq, not into the original packed sequence.
    # The order within full_only_seq is the concatenation of each "full" split in order.
    out: list[int] = []
    full_offset = 0
    packed_idx = 0
    text_indexes = sorted(set(und_token_indexes))
    for attn_mode, split_len in zip(attn_modes, split_lens):
        if attn_mode == "full":
            left = bisect_left(text_indexes, packed_idx)
            right = bisect_left(text_indexes, packed_idx + split_len, lo=left)
            # For this "full" split, map only the intersecting text tokens into full_only_seq.
            out.extend(full_offset + index - packed_idx for index in text_indexes[left:right])
            full_offset += split_len
        packed_idx += split_len
    return out


def to_device_nonblocking(tensor: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    """Move ``tensor`` to ``device`` without stalling the host.

    A pageable host->device copy (``tensor.cuda()`` / ``torch.tensor(list, device="cuda")``)
    blocks the CPU until every kernel already queued on the device has finished, which keeps
    the CPU from running ahead of the GPU in per-frame inference loops.  Staging the bytes
    through pinned memory makes the same copy asynchronous; the values are identical and the
    caching host allocator keeps the staging block alive until the copy has completed.
    """
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        # "cuda" means the current device; resolved, a tensor already there compares equal
        # and returns without dispatching a no-op ``to`` (a pack makes thousands of these calls).
        target = torch.device("cuda", torch.cuda.current_device())
    if tensor.device == target:
        return tensor
    if tensor.numel() == 0:
        return tensor.to(target)
    if target.type == "cuda" and tensor.device.type == "cpu" and not tensor.is_pinned():
        tensor = tensor.pin_memory()
    return tensor.to(target, non_blocking=True)


def _compute_mode_indices_and_offsets(
    split_lens: torch.Tensor | List[int], attn_modes: List[str], mode: str, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute indices from a joint tensor that are in the given mode.
    """
    if isinstance(split_lens, torch.Tensor):
        split_lens = split_lens.tolist()
    lengths = np.asarray(split_lens, dtype=np.int64)  # [N_splits]
    selected = np.asarray([attn_mode == mode for attn_mode in attn_modes], dtype=np.bool_)  # [N_splits]
    starts = np.cumsum(lengths) - lengths  # [N_splits]
    selected_lengths = lengths[selected]  # [N_mode_splits]
    offsets = np.concatenate(([0], np.cumsum(selected_lengths)))  # [N_mode_splits+1]
    indices = np.arange(offsets[-1]) + np.repeat(starts[selected] - offsets[:-1], selected_lengths)  # [N_mode_tokens]
    return (
        to_device_nonblocking(torch.from_numpy(indices.astype(np.int32)), device),  # [N_mode_tokens]
        to_device_nonblocking(torch.from_numpy(offsets.astype(np.int32)), device),  # [N_mode_splits+1]
    )


def _normalize_caption_layout(
    text_caption_lens: list[list[int]] | None,
) -> tuple[tuple[int, ...], ...] | None:
    """The caption layout as a comparable value, or ``None`` when it subdivides nothing.

    One caption per sample subdivides the causal stream exactly as the per-sample offsets
    already do, so it and an absent layout describe the same pack and have to compare equal.
    """
    if not text_caption_lens or all(len(sample_lens) <= 1 for sample_lens in text_caption_lens):
        return None
    return tuple(tuple(sample_lens) for sample_lens in text_caption_lens)


def _build_caption_offsets(
    text_caption_lens: list[list[int]] | None,
    causal_seq_offsets: torch.Tensor,
    device: torch.device,
    causal_split_lens: list[int] | None = None,
) -> tuple[torch.Tensor, int]:
    """``(caption_seq_offsets, max_caption_len)`` subdividing the causal stream per caption.

    Unless some sample packs more than one caption, this is a copy of ``causal_seq_offsets`` and the
    longest causal split: one caption per sample subdivides the stream exactly as the per-sample
    offsets do. Returning a tensor, rather than ``None``, keeps the pack's caption field a tensor for
    every batch, so a compiled layer sees one input type instead of compiling once for ``None`` and
    again for the first pack with per-view captions. It is a copy, not the same tensor, because a
    compiled function guards on whether two of its inputs are one object; packs whose two offsets
    were sometimes one tensor and sometimes two would recompile on that instead.

    The lengths are checked against ``causal_seq_offsets`` rather than trusted: they come from
    the builder's own bookkeeping while the offsets come from ``split_lens``, and a caption
    layout that disagreed with the split it lives in would silently move every varlen boundary
    after the first mismatch.
    """
    if causal_split_lens is None:
        causal_split_lens = torch.diff(causal_seq_offsets).tolist()  # [N_causal_splits]
    if _normalize_caption_layout(text_caption_lens) is None:
        return causal_seq_offsets.clone(), max(causal_split_lens, default=0)
    assert text_caption_lens is not None  # narrowed by the normalization above

    if len(text_caption_lens) != len(causal_split_lens):
        raise ValueError(
            f"The caption layout describes {len(text_caption_lens)} causal splits but the pack holds "
            f"{len(causal_split_lens)}; every sample with text owns exactly one causal split."
        )
    for sample_idx, (caption_lens, split_len) in enumerate(zip(text_caption_lens, causal_split_lens)):
        if sum(caption_lens) != split_len:
            raise ValueError(
                f"Sample {sample_idx}'s captions cover {sum(caption_lens)} tokens but its causal split "
                f"holds {split_len}; the captions must tile the split exactly."
            )

    flat_caption_lens = [length for caption_lens in text_caption_lens for length in caption_lens]
    offsets = torch.tensor([0] + flat_caption_lens, device=device, dtype=torch.int32)  # [N_captions+1]
    return torch.cumsum(offsets, dim=0, dtype=torch.int32), max(flat_caption_lens)


def _build_sequence_pack_metadata(
    sample_lens: list[int],
    split_lens: list[int],
    attn_modes: list[str],
    device: torch.device,
    text_caption_lens: list[list[int]] | None = None,
) -> SequencePackMetadata:
    """Build device tensors and scalar metadata for one sequence layout."""
    _max_sample_len = max(sample_lens)
    _max_causal_len = max((split_lens[i] for i in range(len(split_lens)) if attn_modes[i] == "causal"), default=0)
    _max_full_len = max((split_lens[i] for i in range(len(split_lens)) if attn_modes[i] == "full"), default=0)

    sample_lens_cu = to_device_nonblocking(torch.tensor([0] + sample_lens, dtype=torch.int32), device)  # [N_samples+1]
    _sample_offsets = torch.cumsum(sample_lens_cu, dim=0, dtype=torch.int32)  # [N_samples+1]
    sample_lens_tensor = to_device_nonblocking(torch.tensor(sample_lens, dtype=torch.int64), device)  # [N_samples]
    sample_ids = torch.repeat_interleave(
        torch.arange(len(sample_lens), device=device, dtype=torch.int64),
        sample_lens_tensor,
        output_size=sum(sample_lens),
    )  # [N_tokens]

    _causal_indices, _causal_seq_offsets = _compute_mode_indices_and_offsets(split_lens, attn_modes, "causal", device)
    _full_indices, _full_only_seq_offsets = _compute_mode_indices_and_offsets(split_lens, attn_modes, "full", device)
    _causal_sample_ids = sample_ids[_causal_indices]  # [N_causal_tokens]
    _full_only_sample_ids = sample_ids[_full_indices]  # [N_full_tokens]
    _caption_seq_offsets, _max_caption_len = _build_caption_offsets(
        text_caption_lens,
        _causal_seq_offsets,
        device,
        [length for length, mode in zip(split_lens, attn_modes) if mode == "causal"],
    )

    return SequencePackMetadata(
        sample_lens=tuple(sample_lens),
        split_lens=tuple(split_lens),
        attn_modes=tuple(attn_modes),
        device=device,
        sample_offsets=_sample_offsets,
        max_sample_len=_max_sample_len,
        max_causal_len=_max_causal_len,
        max_full_len=_max_full_len,
        causal_indices=_causal_indices,
        full_indices=_full_indices,
        causal_seq_offsets=_causal_seq_offsets,
        full_only_seq_offsets=_full_only_seq_offsets,
        causal_sample_ids=_causal_sample_ids,
        full_only_sample_ids=_full_only_sample_ids,
        num_causal_tokens=len(_causal_indices),
        num_full_tokens=len(_full_indices),
        caption_seq_offsets=_caption_seq_offsets,
        max_caption_len=_max_caption_len,
        caption_lens=_normalize_caption_layout(text_caption_lens),
    )


def prepare_sequence_pack_metadata(
    sample_lens: list[int],
    split_lens: list[int],
    attn_modes: list[str],
    packed_und_token_indexes: torch.Tensor,
    device: torch.device,
    text_caption_lens: list[list[int]] | None = None,
) -> SequencePackMetadata:
    """Validate and prepare reusable metadata for one packed-sequence layout.

    ``text_caption_lens`` is the per-sample caption layout from
    ``PackedSequence.text_caption_lens``; supplying it is what subdivides the causal stream's
    varlen boundaries per caption. Omitting it (or passing a layout with one caption per
    sample) leaves the causal pass on the per-sample boundaries.
    """
    non_causal_text_idxs = _find_non_causal_text_token_idx(
        attn_modes,
        split_lens,
        packed_und_token_indexes.tolist(),
    )
    assert len(non_causal_text_idxs) == 0, "non_causal_text_idxs should be empty"
    return _build_sequence_pack_metadata(sample_lens, split_lens, attn_modes, device, text_caption_lens)

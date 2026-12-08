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

"""Runtime SequencePack helpers used by attention and context parallel paths."""

import math
from typing import Any, Tuple

import torch

from cosmos_framework.contracts.representation import SequencePackMetadataPort
from cosmos_framework.runtime.logging import log

MAX_CAUSAL_LEN_IMAGE_BATCH = 0
MAX_FULL_LEN_IMAGE_BATCH = 0
MAX_CAUSAL_LEN_VIDEO_BATCH = 0
MAX_FULL_LEN_VIDEO_BATCH = 0


def get_padding_stats() -> dict[str, int]:
    """Return the current runtime sequence-packing padding stats."""
    return {
        "MAX_CAUSAL_LEN_IMAGE_BATCH": MAX_CAUSAL_LEN_IMAGE_BATCH,
        "MAX_FULL_LEN_IMAGE_BATCH": MAX_FULL_LEN_IMAGE_BATCH,
        "MAX_CAUSAL_LEN_VIDEO_BATCH": MAX_CAUSAL_LEN_VIDEO_BATCH,
        "MAX_FULL_LEN_VIDEO_BATCH": MAX_FULL_LEN_VIDEO_BATCH,
    }


SequencePack = dict[str, Any]


# ------------------------------------
# SequencePack: internal helpers
# ------------------------------------


def _get_padded_size(n: int, cp_world_size: int = 1, pad_for_cuda_graphs: bool = False, alignment: int = 1) -> int:
    """Return the length a stream of ``n`` tokens has to be padded to.

    ``alignment`` is the caller's own requirement on the padded length (e.g. the
    FlexAttention block size for the GEN stream); CUDA-graph bucketing and CP
    divisibility are folded into it so the result satisfies all three at once.
    """
    if pad_for_cuda_graphs:
        # Reduce recompilations / CUDA graph re-captures by bucketing lengths.
        # <= 2K: 128,  <= 4K: 256,  <= 8K: 512,  <= 16K: 1024,  > 16K: 2048
        if n <= 2048:
            bucket = 128
        elif n <= 4096:
            bucket = 256
        elif n <= 8192:
            bucket = 512
        elif n <= 16384:
            bucket = 1024
        else:
            bucket = 2048
        alignment = math.lcm(alignment, bucket)

    # ensure it's divisible by cp_world_size
    if cp_world_size > 1:
        alignment = math.lcm(alignment, cp_world_size)

    if alignment > 1:
        n = ((n + alignment - 1) // alignment) * alignment

    return n


# The only place padding is materialised: _get_padded_size (plus _grow_cuda_graph_bounds
# under CUDA graphs) decides the target length, this zero-fills a stream up to it.
def _pad_to_size(size: int, x: torch.Tensor, pad_value: int | float = 0) -> torch.Tensor:
    assert x.shape[0] <= size
    padded = x.new_full((size, *x.shape[1:]), pad_value)  # [size,...]
    padded[: x.shape[0]] = x
    return padded


def _append_pad_segment(offsets: torch.Tensor, padded_len: int) -> torch.Tensor:
    """Return ``offsets`` with ``padded_len`` appended, adding a final segment for the padding.

    ``offsets`` ends at the real token count, so the appended entry describes exactly the rows
    that :func:`_pad_to_size` zero-filled.
    """
    return torch.cat((offsets, offsets.new_full((1,), padded_len)))


def _pad(
    causal_seq: torch.Tensor,
    full_only_seq: torch.Tensor,
    padded_causal_len: int,
    padded_full_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    causal_seq = _pad_to_size(padded_causal_len, causal_seq)
    full_only_seq = _pad_to_size(padded_full_len, full_only_seq)
    return causal_seq, full_only_seq


def _pad_sample_ids(
    causal_sample_ids: torch.Tensor,
    full_only_sample_ids: torch.Tensor,
    padded_causal_len: int,
    padded_full_len: int,
    padding_sample_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    causal_sample_ids = _pad_to_size(padded_causal_len, causal_sample_ids, pad_value=padding_sample_id)
    full_only_sample_ids = _pad_to_size(padded_full_len, full_only_sample_ids, pad_value=padding_sample_id)
    return causal_sample_ids, full_only_sample_ids


def _ensure_core_metadata(pack: SequencePack) -> None:
    required = [
        "sample_offsets",
        "max_sample_len",
        "max_causal_len",
        "max_full_len",
        "_causal_indices",
        "_full_indices",
        "_causal_seq_offsets",
        "_full_only_seq_offsets",
        "is_sharded",
    ]
    for key in required:
        if key not in pack:
            raise KeyError(f"Missing required pack field: {key}")


# ------------------------------------
# SequencePack constructors
# ------------------------------------


def _grow_cuda_graph_bounds(need_causal: int, need_full: int, is_image_batch: bool) -> tuple[int, int]:
    """Raise the per-batch-kind high-water marks to cover ``need_*`` and return them.

    CUDA graphs are captured per shape, so every step has to pad to the largest length
    seen so far rather than to its own length: the marks only ever grow.
    """
    global MAX_CAUSAL_LEN_IMAGE_BATCH, MAX_FULL_LEN_IMAGE_BATCH, MAX_CAUSAL_LEN_VIDEO_BATCH, MAX_FULL_LEN_VIDEO_BATCH
    if is_image_batch:
        if need_causal > MAX_CAUSAL_LEN_IMAGE_BATCH:
            MAX_CAUSAL_LEN_IMAGE_BATCH = need_causal
            log.info(f"Growing MAX_CAUSAL_LEN_IMAGE_BATCH to {MAX_CAUSAL_LEN_IMAGE_BATCH}", rank0_only=False)
        if need_full > MAX_FULL_LEN_IMAGE_BATCH:
            MAX_FULL_LEN_IMAGE_BATCH = need_full
            log.info(f"Growing MAX_FULL_LEN_IMAGE_BATCH to {MAX_FULL_LEN_IMAGE_BATCH}", rank0_only=False)
        return MAX_CAUSAL_LEN_IMAGE_BATCH, MAX_FULL_LEN_IMAGE_BATCH

    if need_causal > MAX_CAUSAL_LEN_VIDEO_BATCH:
        MAX_CAUSAL_LEN_VIDEO_BATCH = need_causal
        log.info(f"Growing MAX_CAUSAL_LEN_VIDEO_BATCH to {MAX_CAUSAL_LEN_VIDEO_BATCH}", rank0_only=False)
    if need_full > MAX_FULL_LEN_VIDEO_BATCH:
        MAX_FULL_LEN_VIDEO_BATCH = need_full
        log.info(f"Growing MAX_FULL_LEN_VIDEO_BATCH to {MAX_FULL_LEN_VIDEO_BATCH}", rank0_only=False)
    return MAX_CAUSAL_LEN_VIDEO_BATCH, MAX_FULL_LEN_VIDEO_BATCH


def _sequence_pack_from_prepared_metadata(
    packed_sequence: torch.Tensor,
    sample_lens: list[int],
    prepared_metadata: SequencePackMetadataPort,
    is_image_batch: bool,
    cp_world_size: int,
    pad_for_cuda_graphs: bool,
    full_seq_alignment: int,
    causal_seq_alignment: int,
) -> SequencePack:
    assert sum(sample_lens) == packed_sequence.shape[0], (
        "sum(sample_lens) must be equal to the length of the packed sequence"
    )

    meta = prepared_metadata.as_sequence_pack_fields()
    causal_seq = packed_sequence[meta["_causal_indices"]]  # [N_causal_tokens,D]
    full_only_seq = packed_sequence[meta["_full_indices"]]  # [N_full_tokens,D]
    causal_sample_ids = meta["_causal_sample_ids"]  # [N_causal_tokens]
    full_only_sample_ids = meta["_full_only_sample_ids"]  # [N_full_tokens]

    # The pad segment below pairs the two streams segment for segment, so it only applies when
    # they have the same, non-zero segment count, i.e. every sample contributes both a causal and
    # a full split. The AR no-text packs carry full splits only (see
    # test_init_sequence_pack_no_causal_splits), and keep the plain lengths and offsets.
    pad_segment_supported = (
        meta["_causal_seq_offsets"].shape[0] == meta["_full_only_seq_offsets"].shape[0]
        and meta["_causal_seq_offsets"].shape[0] > 1
    )

    # Attention sees the padding as a trailing segment of its own (see the offsets below), and
    # that segment has to be non-empty on both streams: the gen->und pass pairs GEN queries with
    # und keys, and an empty key range would turn those rows into an empty softmax. So once
    # either stream is padded, give both at least one padded row, re-rounded so the alignment
    # and CUDA-graph bucketing still hold.
    len_causal = int(causal_seq.shape[0])
    len_full = int(full_only_seq.shape[0])
    assert len_causal == meta["_num_causal_tokens"], "len_causal must be equal to the number of causal tokens"
    assert len_full == meta["_num_full_tokens"], "len_full must be equal to the number of full tokens"

    if pad_segment_supported:
        need_causal = len_causal + cp_world_size
        need_full = len_full + cp_world_size
    else:
        need_causal = len_causal
        need_full = len_full

    need_causal = _get_padded_size(need_causal, cp_world_size, pad_for_cuda_graphs, causal_seq_alignment)
    need_full = _get_padded_size(need_full, cp_world_size, pad_for_cuda_graphs, full_seq_alignment)
    if pad_for_cuda_graphs:
        need_causal, need_full = _grow_cuda_graph_bounds(need_causal, need_full, is_image_batch)

    pad_causal = need_causal - len_causal
    pad_full = need_full - len_full

    if pad_causal > 0 or pad_full > 0:
        padding_sample_id = meta["sample_offsets"].shape[0] - 1
        causal_seq, full_only_seq = _pad(
            causal_seq=causal_seq,
            full_only_seq=full_only_seq,
            padded_causal_len=need_causal,
            padded_full_len=need_full,
        )
        causal_sample_ids, full_only_sample_ids = _pad_sample_ids(
            causal_sample_ids=causal_sample_ids,
            full_only_sample_ids=full_only_sample_ids,
            padded_causal_len=need_causal,
            padded_full_len=need_full,
            padding_sample_id=padding_sample_id,
        )

    # Trailing padding rows belong to no sample, and varlen attention leaves rows outside its
    # cumulative ranges unwritten in both directions: the forward output rows keep whatever was
    # in the buffer, and the backward skips the matching dq/dk/dv rows, which then reach the
    # projection weight gradients with no zero factor to cancel them. So describe the padding as
    # one extra trailing segment per stream -- the offsets already end at the real token count,
    # so appending the padded length is enough. Padding then attends only to padding, every real
    # query keeps its exact range, and both streams gain the same one extra segment, which keeps
    # the query and key segment counts equal for the gen->und pass. No real sample grows, so each
    # maximum is whichever is longer, the longest real sample or the padding itself.
    pad_segment_fields: SequencePack = {}
    if pad_segment_supported and (pad_causal > 0 or pad_full > 0):
        assert pad_causal > 0 and pad_full > 0, (
            "Padding must land on both streams so the pad segment is non-empty on every side, "
            f"got pad_causal={pad_causal}, pad_full={pad_full}."
        )
        # The tower offsets/lengths replace the ones ``meta`` carries rather than sitting beside
        # them under a second name. Both describe the same tensor -- ``causal_seq``/``full_only_seq``
        # are already padded above -- so a second copy would only ever differ in whether it fenced
        # the padding off, and every attention pass over these streams wants it fenced. The handful
        # of callers that need the real-sample boundaries take them off the end instead: the padding
        # is one trailing segment, so ``offsets[:-2]`` is the real-sample starts and
        # ``offsets[-2]`` the real token count.
        pad_segment_fields["_causal_seq_offsets"] = _append_pad_segment(
            meta["_causal_seq_offsets"], int(causal_seq.shape[0])
        )
        pad_segment_fields["max_causal_len"] = max(meta["max_causal_len"], pad_causal)
        pad_segment_fields["_full_only_seq_offsets"] = _append_pad_segment(
            meta["_full_only_seq_offsets"], int(full_only_seq.shape[0])
        )
        pad_segment_fields["max_full_len"] = max(meta["max_full_len"], pad_full)

        if meta["_caption_seq_offsets"] is not None:
            # The caption boundaries subdivide the same stream, so its padding is the same
            # trailing rows and needs the same extra segment. Unlike the two above this one
            # pairs with nothing -- it only ever drives the causal self-attention pass, where
            # queries and keys are both the causal stream.
            pad_segment_fields["_caption_seq_offsets"] = _append_pad_segment(
                meta["_caption_seq_offsets"], int(causal_seq.shape[0])
            )
            pad_segment_fields["max_caption_len"] = max(meta["max_caption_len"], pad_causal)

        # The two-way dense full pass keys GEN queries against the interleaved stream rather than
        # against either tower, so covering its padded queries needs a pad segment on
        # ``sample_offsets`` too -- those are the offsets that describe that stream. Same shape as
        # the other two: the offsets already end at the real token count, so appending the padded
        # length is the whole of it. That padded length is both towers' padded lengths, which is
        # what :func:`get_all_seq` materialises.
        #
        # Asserted rather than guarded, and asserted here rather than folded into
        # ``pad_segment_supported``, because the three consumers have to agree. Emitting the tower
        # segments without this one would leave the causal pass covered and the dense full pass
        # back on plain offsets -- the exact asymmetry the segment exists to remove, reappearing
        # silently on a layout nobody tested. Skipping all three instead would be no better now
        # that an uncovered row is known to survive into the gradients on some backends. So a
        # layout that breaks the pairing has to stop here and be looked at.
        assert meta["sample_offsets"].shape[0] == meta["_full_only_seq_offsets"].shape[0], (
            "The pad segments pair a GEN query segment with the interleaved keys of its own sample, which "
            f"needs one full split per sample: got {meta['sample_offsets'].shape[0] - 1} samples and "
            f"{meta['_full_only_seq_offsets'].shape[0] - 1} full splits. The packer emits them one to one "
            "(see SequencePlan.finish_sample); a layout that does not has to say how its GEN queries and "
            "interleaved keys line up before it can carry a pad segment."
        )
        pad_segment_fields["sample_offsets"] = _append_pad_segment(
            meta["sample_offsets"], int(causal_seq.shape[0]) + int(full_only_seq.shape[0])
        )
        pad_segment_fields["max_sample_len"] = max(meta["max_sample_len"], pad_causal + pad_full)
        # Every offsets array now carries the segment, so none of their names records that it
        # happened; this flag is the only thing left that does. Callers that need the real sample
        # count read it through :func:`has_pad_segment` / :func:`drop_pad_segment` rather than
        # comparing a padded length against a real one.
        pad_segment_fields["_has_pad_segment"] = True

    return {
        **meta,
        "max_num_tokens": sum(sample_lens),
        "causal_seq": causal_seq,
        "full_only_seq": full_only_seq,
        "_causal_sample_ids": causal_sample_ids,
        "_full_only_sample_ids": full_only_sample_ids,
        "is_sharded": False,
        # Last, and deliberately so: the four tower entries above shadow the ``meta`` ones of the
        # same name, which is how the pad segment gets folded in. The two ``_pad_segment`` keys are
        # new names and would land the same wherever they went. Empty when the pack is unpadded or
        # its layout cannot pair the streams, leaving ``meta``'s own values in place.
        **pad_segment_fields,
    }


def zeros_like(orig: SequencePack, shape: Tuple[int, ...] | torch.Size | None = None) -> SequencePack:
    """
    Create a new sequence pack with the same metadata as the original, but with all tokens set to zero.
    Args:
        orig (SequencePack): The original sequence pack to copy metadata from.
        shape (Tuple[int, ...] | torch.Size | None): The shape of the new sequence pack. If None, the shape will be the same as the original.
    """
    _ensure_core_metadata(orig)
    if shape is None:
        shape_causal = orig["causal_seq"].shape
        shape_full = orig["full_only_seq"].shape
    else:
        assert len(shape) >= 1 and shape[0] == -1
        shape_causal = (orig["causal_seq"].shape[0],) + tuple(shape)[1:]
        shape_full = (orig["full_only_seq"].shape[0],) + tuple(shape)[1:]
    causal_seq = torch.zeros(
        shape_causal, device=orig["causal_seq"].device, dtype=orig["causal_seq"].dtype
    )  # [N_causal_tokens,D]
    full_only_seq = torch.zeros(
        shape_full, device=orig["full_only_seq"].device, dtype=orig["full_only_seq"].dtype
    )  # [N_full_tokens,D]
    return from_mode_splits(causal_seq, full_only_seq, orig)


def from_all_seq(packed_sequence: torch.Tensor, metadata_source: SequencePack) -> SequencePack:
    """
    Create a new sequence pack from all tokens and another sequence pack with the same metadata.
    Args:
        packed_sequence (torch.Tensor): Tensor containing all tokens in the batch of sequences.
        metadata_source (SequencePack): The metadata source to copy from.
    """
    _ensure_core_metadata(metadata_source)
    if metadata_source["is_sharded"]:
        # Use sharded sequences as is when is_sharded is True (used in Context Parallel)
        causal_seq = packed_sequence[: len(metadata_source["causal_seq"])]  # [N_causal_tokens,D]
        full_only_seq = packed_sequence[len(metadata_source["causal_seq"]) :]  # [N_full_tokens,D]
    else:
        causal_seq = packed_sequence[metadata_source["_causal_indices"]]  # [N_causal_tokens,D]
        full_only_seq = packed_sequence[metadata_source["_full_indices"]]  # [N_full_tokens,D]
        causal_seq, full_only_seq = _pad(
            causal_seq,
            full_only_seq,
            padded_causal_len=metadata_source["causal_seq"].shape[0],
            padded_full_len=metadata_source["full_only_seq"].shape[0],
        )

    return from_mode_splits(causal_seq, full_only_seq, metadata_source)


def from_mode_splits(
    causal_seq: torch.Tensor,
    full_only_seq: torch.Tensor,
    orig: SequencePack,
    is_sharded: bool | None = None,
) -> SequencePack:
    """
    Create a new sequence pack from two mode splits.
    Args:
        causal_seq (torch.Tensor): The causal sequence.
        full_only_seq (torch.Tensor): The full-only sequence.
        orig (SequencePack): The metadata source to copy from.
        is_sharded (bool | None): If True, create a local pack for context parallel.
                                  If None, inherits from orig.
    """
    _ensure_core_metadata(orig)
    if is_sharded is None:
        is_sharded = orig.get("is_sharded", False)

    out = dict(orig)
    out["causal_seq"] = causal_seq
    out["full_only_seq"] = full_only_seq
    out["is_sharded"] = is_sharded
    return out


def from_und_gen_splits(und_seq: torch.Tensor, gen_seq: torch.Tensor, orig: SequencePack) -> SequencePack:
    """
    Create a new sequence pack from two und/gen splits.
    Args:
        und_seq (torch.Tensor): The understanding sequence.
        gen_seq (torch.Tensor): The generating sequence.
        orig (SequencePack): The metadata source to copy from.
    """
    # The supported SequencePack layout maps und/gen directly to causal/full.
    return from_mode_splits(und_seq, gen_seq, orig)


# ------------------------------------
# Getters and setters for SequencePack
# ------------------------------------
def get_und_seq(pack: SequencePack) -> torch.Tensor:
    """
    Get all understanding tokens in a sequence pack in a single tensor.

    Args:
        pack (SequencePack): The sequence pack to get the understanding sequence from.
    Returns:
        torch.Tensor: All understanding tokens concatenated over all sequences in the batch.
    """
    return pack["causal_seq"]


def set_und_seq(pack: SequencePack, value: torch.Tensor) -> None:
    """
    Override the understanding tokens in a sequence pack.
    The order of tokens passed in must correspond to the order of tokens returned by get_und_seq.

    Args:
        pack (SequencePack): The sequence pack to set the understanding sequence in.
        value (torch.Tensor): The understanding sequence to set.
    """
    pack["causal_seq"] = value


def get_gen_seq(pack: SequencePack) -> torch.Tensor:
    """
    Get all generating tokens in a sequence pack in a single tensor.
    Args:
        pack (SequencePack): The sequence pack to get the generating sequence from.
    Returns:
        torch.Tensor: All generating tokens concatenated over all sequences in the batch.
    """
    return pack["full_only_seq"]


def set_gen_seq(pack: SequencePack, value: torch.Tensor) -> None:
    """
    Override the generating tokens in a sequence pack.
    The order of tokens passed in must correspond to the order of tokens returned by get_gen_seq.
    Args:
        pack (SequencePack): The sequence pack to set the generating sequence in.
        value (torch.Tensor): The generating sequence to set.
    """
    pack["full_only_seq"] = value


def get_all_seq_unpadded(pack: SequencePack) -> torch.Tensor:
    """
    Get the pack's real tokens as one interleaved tensor, stopping at the last of them.

    :func:`get_all_seq` is the default: it returns the same stream padded to the length the
    pack's ``sample_offsets`` describe, alongside those offsets, which is what a varlen pass
    needs. This one yields no offsets and no padding, which is what its callers want -- the
    context parallel gather and the OSS pipeline take it as the model's hidden state, and the
    two-way dense full pass keys against it precisely because the dense API has no ranges to
    fence padding off with.

    Args:
        pack (SequencePack): The sequence pack to get the all sequence from.
    Returns:
        torch.Tensor: All tokens concatenated over all sequences in the batch.

    The ``new_zeros`` length is left symbolic rather than passed through ``int()``, which would
    specialize a compiled block on the token count.
    """
    _ensure_core_metadata(pack)
    if pack["is_sharded"]:
        assert False, "get_all_seq_unpadded is not supported in context parallel sharded mode"
    out = pack["causal_seq"].new_zeros(
        pack["_causal_indices"].shape[0] + pack["_full_indices"].shape[0], *pack["causal_seq"].shape[1:]
    )  # [seq_len,D]

    if pack["causal_seq"].shape[0] > 0:
        out[pack["_causal_indices"]] = pack["causal_seq"][: pack["_causal_indices"].shape[0]]
    if pack["full_only_seq"].shape[0] > 0:
        out[pack["_full_indices"]] = pack["full_only_seq"][: pack["_full_indices"].shape[0]]
    return out


def get_all_seq(pack: SequencePack) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Get all tokens in a sequence pack as one interleaved stream, padded to the length its
    ``sample_offsets`` describe, with those offsets and their matching maximum length.

    See :func:`has_pad_segment` for why the pad segment exists. The offsets/length are the pack's
    own ``sample_offsets``/``max_sample_len`` rather than anything the stream itself yields --
    they're the cumulative ranges the two-way dense full pass keys its GEN queries against, and
    the padded stream below is only correct alongside them, which is why the two travel together.

    :func:`get_all_seq_unpadded` returns real tokens only and no offsets, which is what its own
    callers want: the context parallel gather and the OSS pipeline both take it as the model's
    hidden state. The two-way dense full pass is the exception -- it uses this stream as the keys
    for a *padded* query
    stream, so its keys have to reach as far as the queries do or the padded queries fall outside
    every cumulative range and the kernel leaves their rows, and the matching gradient rows,
    exactly as it found them.

    The padded length is both towers' padded lengths, so the trailing rows are the two towers'
    padding taken together, and ``sample_offsets``'s own pad segment covers them as one extra segment.
    They stay zero: the real tokens scatter into their packed positions as before, and what is
    left is padding attending to padding, which needs no content, only a range.

    Nothing scatters into the tail, so no gradient flows back from it into either tower -- the
    index assignments below gather only the real positions.

    Args:
        pack (SequencePack): The sequence pack to get the all-sequence from.
    Returns:
        Tuple[torch.Tensor, torch.Tensor, int]: The all-tokens stream (interleaved, padded to
        ``sample_offsets``'s length when the pack carries a pad segment, else
        ``get_all_seq_unpadded``'s real-tokens-only variant), and the matching
        ``sample_offsets``/``max_sample_len``.

    The symbolic ``new_zeros`` length below is there for the reason :func:`get_all_seq_unpadded`
    documents.
    """
    if not has_pad_segment(pack):
        return get_all_seq_unpadded(pack), pack["sample_offsets"], pack["max_sample_len"]

    _ensure_core_metadata(pack)
    if pack["is_sharded"]:
        assert False, "get_all_seq is not supported in context parallel sharded mode"
    out = pack["causal_seq"].new_zeros(
        pack["causal_seq"].shape[0] + pack["full_only_seq"].shape[0], *pack["causal_seq"].shape[1:]
    )  # [padded_causal+padded_full,D]

    if pack["causal_seq"].shape[0] > 0:
        out[pack["_causal_indices"]] = pack["causal_seq"][: pack["_causal_indices"].shape[0]]
    if pack["full_only_seq"].shape[0] > 0:
        out[pack["_full_indices"]] = pack["full_only_seq"][: pack["_full_indices"].shape[0]]
    return out, pack["sample_offsets"], pack["max_sample_len"]


def get_causal_seq(pack: SequencePack) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Get the causal sequence and its offsets in a sequence pack.
    Args:
        pack (SequencePack): The sequence pack to get the causal sequence from.
    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The concatenated causal sub-sequences and the starting offset for each sub-sequence.
    """
    _ensure_core_metadata(pack)
    return pack["causal_seq"], pack["_causal_seq_offsets"]


def get_full_only_seq(pack: SequencePack) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Get the full-only sequence and its offsets in a sequence pack.
    Args:
        pack (SequencePack): The sequence pack to get the full-only sequence from.
    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The concatenated full-only sub-sequences and the starting offset for each sub-sequence.
    """
    _ensure_core_metadata(pack)
    return pack["full_only_seq"], pack["_full_only_seq_offsets"]


def get_caption_seq_offsets(pack: SequencePack) -> Tuple[torch.Tensor, int] | None:
    """``(offsets, max_len)`` for the caption self-attention pass under per-view captions.

    Packs built by :func:`prepare_sequence_pack_metadata` always carry these: without per-view
    captions they equal :func:`get_causal_seq`'s per-sample boundaries, so nothing changes. ``None``
    only for a pack whose metadata has no caption field at all.

    Where those boundaries make one sample's whole text one causal document, these make each
    of its captions its own: a caption attends causally over itself and reaches no other, which
    is the point of packing one per camera in the first place. The gen->und direction still
    keys against the whole causal stream and is narrowed per view by the multiview mask
    instead, which is what lets LiDAR read every caption while a camera reads one.

    These boundaries are stated in unsharded coordinates, pad segment included, like every other
    offsets array the pack carries. Unlike the tower offsets they have no context parallel caller
    to pair them with unsharded lengths: the one pass that reads them keys the stream beside them
    against them, and it only ever runs on a whole pack, because the context parallel wrapper
    all-to-alls back to the full sequence and rebuilds its packs with ``is_sharded=False`` before
    calling into attention. Per-view captions under context parallelism is unsupported for the
    same reason on the interactive side, where ``build_interactive_multiview_mask_items`` refuses
    the combination outright.
    """
    _ensure_core_metadata(pack)
    offsets = pack.get("_caption_seq_offsets")
    if offsets is None:
        return None
    return offsets, pack["max_caption_len"]


def drop_pad_segment(pack: SequencePack, offsets: torch.Tensor) -> torch.Tensor:
    """``offsets`` with the trailing pad segment removed, describing real samples only.

    The tower offsets carry the padding as one extra trailing segment (see
    :func:`has_pad_segment`), which is what every attention pass over them wants: the varlen
    kernels need the padding fenced into a range of its own, and the FlexAttention metadata
    builder indexes the offsets by sample count, so it reads the real boundary out of either form.

    What is left is index arithmetic off the per-sample starts, which breaks silently rather than
    loudly on the padded form: ``offsets[:-1]`` would take the padding's own start for a sample's,
    and stepping forward from it can run past the end of the stream, since the pad segment is only
    guaranteed non-empty, not any particular length.

    Returns ``offsets`` unchanged on a pack that carries no pad segment, so callers do not have to
    test for one themselves.

    Args:
        pack (SequencePack): The pack the offsets came from.
        offsets (torch.Tensor): Tower offsets from :func:`get_causal_seq`/:func:`get_full_only_seq`.
    Returns:
        torch.Tensor: The offsets covering real samples only, shape ``[num_samples + 1]``.
    """
    return offsets[:-1] if has_pad_segment(pack) else offsets


def has_pad_segment(pack: SequencePack) -> bool:
    """
    Whether the pack carries a trailing pad segment (padded causal/full-only offsets and lengths).

    Trailing padding rows belong to no sample, and varlen attention leaves rows outside its
    cumulative ranges unwritten in both directions: the forward output rows keep whatever was in
    the buffer, and the backward skips the matching dq/dk/dv rows, which then reach the
    projection weight gradients with no zero factor to cancel them. The pack therefore describes
    its padding as one extra trailing segment, which makes padding attend only to padding while
    each real query keeps its exact range.

    Every offsets array the pack carries -- both towers and ``sample_offsets`` -- folds that
    segment in, so reading them needs no gate. What needs one is anything that wants the *real*
    samples: the segment count, the per-sample starts, and the dense/varlen choice. Since no
    offsets name records the fold any more, ``sequence_pack_from_packed_sequence`` sets a flag
    when it applies one, and this reads it.

    Absent on a pack built without a pad segment, and on the metadata-only dicts some callers
    construct by hand, so it is read with a default rather than required.

    Args:
        pack (SequencePack): The sequence pack to check.
    Returns:
        bool: True if the pack carries a pad segment.
    """
    return bool(pack.get("_has_pad_segment", False))


def get_num_real_samples(pack: SequencePack) -> int:
    """How many real samples the pack holds, not counting any trailing pad segment.

    ``sample_offsets`` describes one segment per sample, plus one more for the padding on a pack
    that carries a pad segment (see :func:`has_pad_segment`). Anything reasoning about samples
    wants this rather than the raw segment count: the padding is a pseudo-sample that exists to
    give the padded rows a range of their own, not a sequence the model was handed.

    Shape arithmetic only -- no tensor op, no host sync, and no comparison, so nothing here
    guards or specializes a compiled graph on the count. A caller that goes on to *compare* it
    does incur that, and has to decide when it can afford to; see ``attention._use_varlen``.

    Args:
        pack (SequencePack): The sequence pack to count.
    Returns:
        int: The number of real samples (a symbolic int inside a compiled block).
    """
    num_segments = pack["sample_offsets"].shape[0] - 1
    return num_segments - 1 if has_pad_segment(pack) else num_segments


def get_num_real_tokens(pack: SequencePack) -> Tuple[int, int]:
    """
    Get the number of real (non-padding) und and gen tokens in the sequences this pack holds.

    ``_num_causal_tokens`` / ``_num_full_tokens`` count the whole batch, so a context-parallel local
    pack needs its own counts: it holds one contiguous shard of each stream, and since padding sits
    at the end of a stream, the last shard has fewer real tokens than its length while the earlier
    shards have none of the padding at all. Reading the batch-wide counts against a local shard
    over-counts silently, because slicing past the end of a tensor clamps instead of raising.

    Args:
        pack (SequencePack): The sequence pack to get the token counts from.
    Returns:
        Tuple[int, int]: Real und token count and real gen token count.
    """
    _ensure_core_metadata(pack)
    if pack["is_sharded"]:
        assert "_num_causal_tokens_local" in pack and "_num_full_tokens_local" in pack, (
            "A context parallel local pack must carry _num_causal_tokens_local and "
            "_num_full_tokens_local; build it with ContextParallelInput.from_packed."
        )
        return pack["_num_causal_tokens_local"], pack["_num_full_tokens_local"]
    return pack["_num_causal_tokens"], pack["_num_full_tokens"]


def get_device_and_dtype(pack: SequencePack) -> Tuple[torch.device, torch.dtype]:
    """
    Get the device and dtype of a sequence pack.
    Args:
        pack (SequencePack): The sequence pack to get the device and dtype from.
    Returns:
        Tuple[torch.device, torch.dtype]: The device and dtype of the sequence pack.
    """
    return pack["causal_seq"].device, pack["causal_seq"].dtype


def get_und_position_ids(position_ids: torch.Tensor, meta: dict[str, Any]) -> torch.Tensor:
    """
    Get the understanding position ids in a sequence pack.
    Args:
        position_ids (torch.Tensor): The position ids. Shape (seq_len,) for 1D RoPE
            or (3, seq_len) for 3D mRoPE.
        meta (dict[str, Any]): The metadata.
    Returns:
        torch.Tensor: The understanding position ids.
    """
    assert not meta["is_sharded"], "get_und_position_ids is not supported in context parallel sharded mode"
    if position_ids.dim() == 2:
        # 3D mRoPE: position_ids is (3, seq_len)
        return position_ids[:, meta["_causal_indices"]]  # [3,N_causal_tokens]
    return position_ids[meta["_causal_indices"]]  # [N_causal_tokens]


def get_gen_position_ids(position_ids: torch.Tensor, meta: dict[str, Any]) -> torch.Tensor:
    """
    Get the generating position ids in a sequence pack.
    Args:
        position_ids (torch.Tensor): The position ids. Shape (seq_len,) for 1D RoPE
            or (3, seq_len) for 3D mRoPE.
        meta (dict[str, Any]): The metadata.
    Returns:
        torch.Tensor: The generating position ids.
    """
    assert not meta["is_sharded"], "get_gen_position_ids is not supported in context parallel sharded mode"
    if position_ids.dim() == 2:
        # 3D mRoPE: position_ids is (3, seq_len)
        return position_ids[:, meta["_full_indices"]]  # [3,N_full_tokens]
    return position_ids[meta["_full_indices"]]  # [N_full_tokens]

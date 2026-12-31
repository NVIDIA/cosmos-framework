# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch.nn.attention.flex_attention import BlockMask

from cosmos_framework.contracts.state import KVToStore
from cosmos_framework.contracts.state import MemoryValuePort as MemoryValue
from cosmos_framework.model.attention.flex.cudnn import FlexCudnnPlan
from cosmos_framework.model.attention.frontend import (
    attention,
    merge_attentions,
    multi_dimensional_attention_varlen,
)
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.mot.attention.av_rotary_cape import apply_av_cape
from cosmos_framework.model.mot.attention.multiview_attention import (
    multiview_attention,
    values_for_generation,
)
from cosmos_framework.model.mot.attention.multiview_maskless_attention import MultiviewMasklessPlan


class SplitInfo:
    def __init__(
        self,
        split_lens: list[int],
        attn_modes: list[str],
        sample_lens: list[int],
        actual_len: int,
        is_three_way: bool = False,
        vision_token_shapes: list[tuple[int, int, int]] | None = None,
        action_token_shapes: list[tuple[int, ...]] | None = None,
        num_action_tokens_per_supertoken: int = 0,
        null_action_supertokens: bool = False,
    ):
        """
        Actual len is the actual non-padded length of the packed sequence.
        It's used to trim split_lens, attn_modes and sample_lens, which may
        be padded to max sequence length by upstream packers.
        """
        assert sum(sample_lens) == sum(split_lens), (
            f"Sum of new sample lens {sum(sample_lens)} is not equal to sum of new split lens {sum(split_lens)}"
        )

        max_causal_len = 0
        max_full_len = 0
        for split_len, attn_mode in zip(split_lens, attn_modes):
            if attn_mode == "causal":
                max_causal_len = max(max_causal_len, split_len)
            elif attn_mode == "full":
                max_full_len = max(max_full_len, split_len)

        self.max_causal_len = max_causal_len
        self.max_full_len = max_full_len
        self.max_sample_len = max(sample_lens)

        self.split_lens = split_lens
        self.attn_modes = attn_modes
        self.sample_lens = sample_lens

        self.is_three_way = is_three_way
        self.vision_token_shapes = vision_token_shapes
        self.action_token_shapes = action_token_shapes
        self.num_action_tokens_per_supertoken = num_action_tokens_per_supertoken
        self.null_action_supertokens = null_action_supertokens

        # Multi-control transfer fields (set post-construction in cosmos3_vfm_network.py).
        # Gen-relative token ranges for each control stream, one tuple (start, end) per control.
        self.control_stream_token_ranges: list[tuple[int, int]] | None = None
        # Gen-relative token range (start, end) for the noisy target tokens.
        self.noisy_token_range: tuple[int, int] | None = None
        # Per-control scalar weights; parallel to control_stream_token_ranges.
        self.control_weights: list[float] | None = None
        # Multiview GEN-query mask, set post-construction in cosmos3_vfm_network.py when
        # use_multiview_flex_attention is on. When populated, two_way_attention computes the
        # generator's full attention with FlexAttention over the fused [UND | GEN] stream
        # under the multiview supertoken mask. Only the mask is carried here; the per-token
        # fields it was derived from are an implementation detail of
        # multiview_mask.build_multiview_block_mask.
        self.flex_block_mask: BlockMask | None = None
        # The backend that mask was built for, from the torch_backend.resolve_flex_backend call
        # that fixed its block size. They travel together because they have to agree: the
        # FlashAttention-4 kernels are only correct for a mask built at that backend's coarser
        # block size, which is also what the packer padded the two streams to.
        self.flex_backend: FlexBackend | None = None
        # The cuDNN encoding of the same GEN visibility predicate, built once per
        # pack outside decoder compilation and shared across all decoder layers.
        self.flex_cudnn_plan: FlexCudnnPlan | None = None
        # Set post-construction in cosmos3_vfm_network.py, for the single-sample inference
        # packs the maskless decomposed path accepts. When populated, dispatch_attention sends
        # the pack to multiview_maskless_attention instead of two_way_attention, and no
        # flex mask is built: that path is three unmasked kernels merged by log-sum-exp, and
        # it is its own attention pattern rather than a reproduction of the flex
        # attention_scope="decomposed" mask -- see multiview_maskless_attention.
        self.multiview_maskless: MultiviewMasklessPlan | None = None
        self.rotary_cape_payload: tuple[torch.Tensor, torch.Tensor] | None = None  # [UND,57], [GEN,57]
        self.clean_key_cape_payload: torch.Tensor | None = None  # [M,57], selected TF history including padding


AttentionMaskType = SplitInfo


_SPLIT_INFO_ATTRIBUTES = (
    "max_causal_len",
    "max_full_len",
    "max_sample_len",
    "split_lens",
    "attn_modes",
    "sample_lens",
    "is_three_way",
    "vision_token_shapes",
    "action_token_shapes",
    "num_action_tokens_per_supertoken",
    "null_action_supertokens",
    "control_stream_token_ranges",
    "noisy_token_range",
    "control_weights",
)


def _is_split_info_compatible(attention_mask: object) -> bool:
    return isinstance(attention_mask, SplitInfo) or all(
        hasattr(attention_mask, attribute) for attribute in _SPLIT_INFO_ATTRIBUTES
    )


_dotproduct_attention_cache = {}


from cosmos_framework.model.attention.flex.torch_backend import FlexBackend
from cosmos_framework.model.attention.natten_metadata import (
    generate_natten_metadata,
    generate_temporal_causal_natten_metadata,
)
from cosmos_framework.model.mot.sequence_pack import (
    SequencePack,
    drop_pad_segment,
    from_mode_splits,
    get_all_seq,
    get_all_seq_unpadded,
    get_causal_seq,
    get_full_only_seq,
    get_num_real_samples,
    get_num_real_tokens,
)


def _use_varlen(num_samples: int, *, has_caption_offsets: bool) -> bool:
    """Whether a pass over this pack needs the varlen (sequence-packed) attention API.

    True means the caller passes the ``cumulative_seqlen_*``/``max_seqlen_*`` metadata to
    :func:`attention`; False means it calls the dense API instead, with no ranges at all.

    With a single sample and no per-caption boundaries there is exactly one sequence in the
    pack, so that metadata is redundant and the dense API computes the same thing. Per-caption
    boundaries require the varlen API even for a single sample so causal self-attention keeps
    the captions independent. The same varlen decision is shared by both attention passes.

    The single-sample dense shortcut remains correct in the presence of trailing padding: for
    causal self-attention the mask never lets a real query attend to padded keys (padding is
    appended after all real tokens), the full path keeps the unpadded ``get_all_seq_unpadded``
    KV whenever this returns False (the dense API has no ranges to fence padding off with), and
    any padded query rows are independent of the real rows and simply discarded downstream.

    The dense path is gated to forward-only (inference) execution via ``torch.is_grad_enabled``,
    which is False under ``torch.no_grad()``/``torch.inference_mode()`` and True during training.
    This avoids branching on the sample count during training, where batch composition varies
    between single- and multi-sample packs; keeping a single code path there prevents
    torch.compile from specializing on both shapes and incurring the associated recompilation
    overhead.

    The grad-mode test precedes the sample-count comparison so that training never *compares*
    the count, since ``or`` stops at the first true operand. Obtaining the count costs no kernel and no device
    sync -- ``get_num_real_samples`` reads it off a shape -- but comparing it against a constant
    makes torch.compile specialize the enclosing graph on it, and a training run whose packs hold
    one sample sometimes and several other times then recompiles every layer on each count it
    meets. Inference wants the specialization and has a stable count.

    Args:
        num_samples: the pack's real sample count, from
            :func:`~projects.cosmos3.cosmos3.sequence_packing.runtime.get_num_real_samples`. It
            excludes the trailing pad segment, which is not a sequence the model was handed:
            counting it would take a one-sample pack to two and flip this to varlen.
        has_caption_offsets: whether the causal stream carries per-caption boundaries.
    Returns:
        bool: True to pass varlen metadata to :func:`attention`, False to use the dense API.
    """
    return has_caption_offsets or torch.is_grad_enabled() or num_samples > 1


def two_way_attention(
    packed_query_states: SequencePack,
    packed_key_states: SequencePack,
    packed_value_states: SequencePack,
    packed_key_states_normalized: SequencePack | None = None,
    *,
    und_only: bool = False,
):
    """
    Performs two-way attention with causal and full attention.

    ``packed_key_states_normalized``: optional alternative K pack for the generator's full
    attention (gen→all). When provided, the generator attends to these keys instead of
    ``packed_key_states``, so the und K tokens can be normalised for the gen cross-attention path
    while the reasoner's own causal self-attention keeps raw K tokens. ``None`` uses
    ``packed_key_states`` for both paths.

    """
    # Gen full-attention takes the normed keys when provided, else the standard packed keys.
    packed_key_normalized = (
        packed_key_states_normalized if packed_key_states_normalized is not None else packed_key_states
    )

    # The tower offsets carry the pad segment folded in when the pack has one, so these cover it.
    # it carries one. Every pass that may see padding needs those: trailing padding rows belong to
    # no sample, and varlen attention leaves rows outside its cumulative ranges unwritten in both
    # directions. The FlexAttention branch below is the exception -- it needs no offsets at all,
    # because its mask marks padding with the -1 sentinel.
    #
    # Only the offsets and max lengths differ between the plain and _padded accessors. The stream
    # each returns is the pack's own tower tensor, already padded at pack time, so the two families
    # hand back the same object. Two things follow: the FlexAttention branch can mix them freely
    # when it concatenates the towers, and ``causal_k_normalized`` belongs to that branch alone,
    # since the dense full pass takes its und keys from the interleaved stream instead.
    causal_q, causal_q_offsets = get_causal_seq(packed_query_states)
    causal_k, causal_k_offsets = get_causal_seq(packed_key_states)
    causal_v, _ = get_causal_seq(packed_value_states)
    max_causal_len = packed_query_states["max_causal_len"]

    # No per-view caption boundaries here: the caption offsets differ from the per-sample causal
    # ones only under separate_view_text_tokenization, which ``omni_mot_model`` admits on the
    # multiview pathway alone -- and that pathway is served by ``multiview_attention``, not this.
    # So the causal stream is one document per sample, which is what ``_use_varlen`` is told below.


    # Since this is a varlen use case, we would need to statically check all Q and KV offsets
    # are the same.
    # We don't want to launch a kernel just to perform this check and slow down our model, and
    # we definitely don't want to complicate the sequence_packing code so that it performs a
    # static check when creating the packed sequence and metadata. Instead, we just rely
    # on causal_q_offsets and causal_k_offsets being the same tensor.
    use_dont_care_mask = causal_q_offsets is causal_k_offsets

    use_varlen = _use_varlen(get_num_real_samples(packed_query_states), has_caption_offsets=False)

    if use_varlen:
        causal_varlen_kwargs: dict[str, Any] = dict(
            cumulative_seqlen_Q=causal_q_offsets,
            cumulative_seqlen_KV=causal_k_offsets,
            max_seqlen_Q=max_causal_len,
            max_seqlen_KV=max_causal_len,
        )
    else:
        causal_varlen_kwargs = dict()

    causal_res = attention(
        causal_q.unsqueeze(0),  # [1,N_und,heads,head_dim]
        causal_k.unsqueeze(0),  # [1,N_und,heads,head_dim]
        causal_v.unsqueeze(0),  # [1,N_und,heads,head_dim]
        is_causal=True,
        causal_type=CausalType.DontCare if use_dont_care_mask else CausalType.TopLeft,
        **causal_varlen_kwargs,
    )  # [1,N_und,heads,head_dim]

    # [1,N_und,heads,head_dim] -> [N_und,heads,head_dim] -> [N_und,heads*head_dim]
    causal_out = causal_res.squeeze(0).flatten(-2, -1)  # type: ignore  # [N_und,heads*head_dim]

    if und_only:
        return from_mode_splits(causal_out, causal_out.new_empty((0, causal_out.shape[-1])), packed_query_states)

    # Wait until reasoner self-attention has used the original text V. Only the
    # generator queries below read the scaled text alongside the unchanged GEN values.
    packed_value_states = values_for_generation(packed_value_states)
    full_q, full_q_offsets = get_full_only_seq(packed_query_states)
    max_full_len = packed_query_states["max_full_len"]

    full_out = two_way_generator_attention(
        full_q, full_q_offsets, max_full_len, packed_key_normalized, packed_value_states, use_varlen=use_varlen
    )
    return from_mode_splits(causal_out, full_out, packed_query_states)


def two_way_generator_attention(
    full_q: torch.Tensor,  # [N_full,heads,head_dim], the padded GEN stream
    full_q_offsets: torch.Tensor,  # [S+1] per-sample GEN offsets from get_full_only_seq
    max_full_len: int,
    packed_key_states: SequencePack,  # [N_und+N_gen,kv_heads,head_dim]
    packed_value_states: SequencePack,  # [N_und+N_gen,kv_heads,head_dim]
    *,
    use_varlen: bool,
) -> torch.Tensor:  # [N_full,heads*head_dim]
    """The generation half of :func:`two_way_attention`: GEN queries over each sample's ``[text ; GEN]`` keys.

    Split out so that a generation tower can attend over text keys and values produced outside this
    pack's und tower (``PackedAttentionMoT.forward_generator_with_text_kv``) without computing the
    causal text pass. ``use_varlen`` must be decided by the caller exactly as :func:`two_way_attention` does.
    """
    # Same treatment as the causal pass, on the stream this pass keys against. full_q is the
    # padded GEN stream, so absent a pad segment its trailing rows fall outside every
    # cumulative range, and a varlen kernel leaves such rows -- and their dq/dk/dv -- exactly
    # as it found them (flash3 demonstrably does; see
    # ``attention_test.test_varlen_attention_backward_writes_query_grad_rows_past_its_ranges``).
    # Covering them needs a segment on both sides: the query side has one from
    # get_full_only_seq (``full_q_offsets``), and get_all_seq supplies the matching key-side
    # one -- which is why this pass cannot simply reuse the towers' offsets.
    if use_varlen:
        sample_k, sample_kv_offsets, max_sample_len = get_all_seq(packed_key_states)
        sample_v, _, _ = get_all_seq(packed_value_states)
        full_varlen_kwargs: dict[str, Any] = dict(
            cumulative_seqlen_Q=full_q_offsets,
            cumulative_seqlen_KV=sample_kv_offsets,
            max_seqlen_Q=max_full_len,
            max_seqlen_KV=max_sample_len,
        )
    else:
        # This branch takes the unpadded stream, and has to.
        #
        # A padded stream is only safe next to offsets that fence the padding off, and the
        # dense API takes no offsets at all. Padded K rows are zeros, and exp(q.0) = 1, so
        # every real query would collect softmax mass from every padding row.
        # get_all_seq_unpadded returns real tokens only, so there is no padding here to attend to.
        #
        # This is also why get_all_seq cannot be hoisted above the ``if`` and shared
        # with the varlen branch: it falls back to get_all_seq_unpadded only
        # for a pack with no pad segment, so on a padded pack it would hand this branch
        # exactly the padded stream ruled out above.
        sample_k = get_all_seq_unpadded(packed_key_states)
        sample_v = get_all_seq_unpadded(packed_value_states)
        full_varlen_kwargs = dict()

    full_res = attention(
        full_q.unsqueeze(0),  # [1,N_full,heads,head_dim]
        sample_k.unsqueeze(0),  # [1,N_all,heads,head_dim]  normed und K for gen
        sample_v.unsqueeze(0),  # [1,N_all,heads,head_dim]
        **full_varlen_kwargs,
    )  # [1,N_full,heads,head_dim]

    # [1,N_full,heads,head_dim] -> [N_full,heads,head_dim] -> [N_full,heads*head_dim]
    return full_res.squeeze(0).flatten(-2, -1)  # type: ignore  # [N_full,heads*head_dim]


def three_way_attention(
    packed_query_states: SequencePack,
    packed_key_states: SequencePack,
    packed_value_states: SequencePack,
    natten_metadata: dict | None,
    attention_meta: SplitInfo | None = None,
    packed_key_states_normalized: SequencePack | None = None,
):
    """
    Performs three-way attention, with understanding and generations attentions fully decomposed,
    and allows sparsity / multi-dimensional masking in the generation tower.

    The generation-tower self-attention (``full_sa``) is computed by NATTEN when
    ``natten_metadata`` is provided and by dense self-attention otherwise, then merged
    by log-sum-exp with the gen→und cross-attention (``full_ca``).

    FlexAttention is deliberately not one of those paths. Its output has to be copied
    into the heads-last layout, which breaks the data-pointer contract that
    ``merge_attentions`` relies on to fix up the branch backward, so the merged
    gradients came out wrong while the forward looked fine. The multiview supertoken
    mask lives on ``two_way_attention`` instead, where GEN queries take the whole
    ``[UND | GEN]`` stream in a single kernel and there is nothing to merge.

    When attention_meta is provided with null_action_supertokens=True, zeros V for the first
    num_action_tokens_per_supertoken tokens of each sample's GEN sequence (null action
    supertokens for temporal causal training). The metadata encodes is_causal=(True, False):
    causal across T supertokens, full within each supertoken S.

    NOTE: the three-way decomposition is only done so we can handle sparsity in the gen tower,
    but a KEY assumption is that the "full" tokens all correspond to the same modality!
    We should be careful when extending this to beyond t2i and t2v.

    ``packed_key_states_normalized``: optional alternative K pack for the gen→und cross-attention
    (``full_ca``).  When provided, its causal (und) stream supplies the und K tokens seen by the
    generator, while ``packed_key_states``' own causal stream (raw und K) is still used for the
    reasoner's own causal self-attention.  If ``None``, both paths share ``packed_key_states``.
    """

    # The tower offsets carry the pad segment folded in when the pack has one, so these cover it,
    # pack carries one: trailing padding rows belong to no sample, and varlen attention leaves
    # rows outside its cumulative ranges unwritten in both directions, so every pass that may see
    # padding needs to switch to it. Both streams gain the same extra segment, which is what keeps
    # the query and key segment counts equal for the gen->und pass below.
    causal_q, causal_q_offsets = get_causal_seq(packed_query_states)
    causal_k, causal_k_offsets = get_causal_seq(packed_key_states)
    max_causal_len = packed_query_states["max_causal_len"]

    # For gen→und cross-attention use normed keys when provided,
    # otherwise fall back to the standard causal keys.
    if packed_key_states_normalized is not None:
        causal_k_normalized, causal_k_normalized_offsets = get_causal_seq(packed_key_states_normalized)
    else:
        causal_k_normalized, causal_k_normalized_offsets = causal_k, causal_k_offsets
    causal_v, _ = get_causal_seq(packed_value_states)

    full_q, full_q_offsets = get_full_only_seq(packed_query_states)
    full_k, _ = get_full_only_seq(packed_key_states)
    full_v, _ = get_full_only_seq(packed_value_states)
    max_full_len = packed_query_states["max_full_len"]

    if attention_meta is not None and attention_meta.null_action_supertokens:
        # Zero V for the first num_action_tokens_per_supertoken tokens of each
        # sample's GEN sequence (null action supertokens at t=0).
        # out_i = Σ_j softmax(QKᵀ/√d)_j · V_j — terms with V_j=0 contribute exactly 0 to the output,
        # regardless of attention weights. Softmax mass is still allocated to these positions (not
        # redistributed), so this differs from hard key masking, but the output contribution is 0.
        full_v = full_v.clone()
        # Real-sample starts, off the same offsets the attention passes use: this indexes into the
        # start of each real sample's GEN sequence, and the pad segment would come through as a
        # spurious extra "sample". Zeroing from that spurious start could walk
        # num_action_tokens_per_supertoken rows past the tensor's end, since the pad segment is
        # only guaranteed non-empty, not that long.
        starts = drop_pad_segment(packed_query_states, full_q_offsets)[:-1].long()  # [B]
        null_positions = (
            starts.unsqueeze(1) + torch.arange(attention_meta.num_action_tokens_per_supertoken, device=starts.device)
        ).reshape(-1)
        full_v[null_positions] = 0

    use_dont_care_mask = causal_q_offsets is causal_k_offsets


    causal_res = attention(
        causal_q.unsqueeze(0),  # [1,N_und,heads,head_dim]
        causal_k.unsqueeze(0),  # [1,N_und,heads,head_dim]
        causal_v.unsqueeze(0),  # [1,N_und,heads,head_dim]
        cumulative_seqlen_Q=causal_q_offsets,
        cumulative_seqlen_KV=causal_k_offsets,
        max_seqlen_Q=max_causal_len,
        max_seqlen_KV=max_causal_len,
        is_causal=True,
        causal_type=CausalType.DontCare if use_dont_care_mask else CausalType.TopLeft,
    )  # [1,N_und,heads,head_dim]
    # [1,N_und,heads,head_dim] -> [N_und,heads,head_dim] -> [N_und,heads*head_dim]
    causal_out = causal_res.squeeze(0).flatten(-2, -1)  # type: ignore  # [N_und,heads*head_dim]

    # GEN-tower self-attention (full_sa), NATTEN when it has metadata and dense otherwise.
    if natten_metadata is not None:
        full_sa, full_sa_lse = multi_dimensional_attention_varlen(
            full_q.unsqueeze(0),  # [1,N_full,heads,head_dim]
            full_k.unsqueeze(0),  # [1,N_full,heads,head_dim]
            full_v.unsqueeze(0),  # [1,N_full,heads,head_dim]
            metadata=natten_metadata,
            return_lse=True,
        )  # full_sa: [1,N_full,heads,head_dim], full_sa_lse: [1,N_full,heads]
    else:
        # Dense layer: each GEN token attends to every GEN token within its own
        # packed sample (block-diagonal, bidirectional). Self-attention, so the
        # KV offsets equal the Q offsets.
        full_sa, full_sa_lse = attention(
            full_q.unsqueeze(0),  # [1,N_full,heads,head_dim]
            full_k.unsqueeze(0),  # [1,N_full,heads,head_dim]
            full_v.unsqueeze(0),  # [1,N_full,heads,head_dim]
            cumulative_seqlen_Q=full_q_offsets,
            cumulative_seqlen_KV=full_q_offsets,
            max_seqlen_Q=max_full_len,
            max_seqlen_KV=max_full_len,
            return_lse=True,
        )  # full_sa: [1,N_full,heads,head_dim], full_sa_lse: [1,N_full,heads]

    # Scale only the text cross-attention contribution. Its Q/K logits and hence
    # the weights used to merge it with GEN self-attention stay unchanged.
    causal_v, _ = get_causal_seq(values_for_generation(packed_value_states))
    full_ca, full_ca_lse = attention(
        full_q.unsqueeze(0),  # [1,N_full,heads,head_dim]
        causal_k_normalized.unsqueeze(0),  # [1,N_und,heads,head_dim]  normed und K for gen→und
        causal_v.unsqueeze(0),  # [1,N_und,heads,head_dim]
        cumulative_seqlen_Q=full_q_offsets,
        cumulative_seqlen_KV=causal_k_normalized_offsets,
        max_seqlen_Q=max_full_len,
        max_seqlen_KV=max_causal_len,
        return_lse=True,
    )  # full_ca: [1,N_full,heads,head_dim], full_ca_lse: [1,N_full,heads]

    assert full_sa.shape == full_ca.shape
    full_res, _ = merge_attentions(
        outputs=[full_sa, full_ca], lse_tensors=[full_sa_lse, full_ca_lse], torch_compile=False
    )  # [1,N_full,heads,head_dim]

    # [1,N_full,heads,head_dim] -> [N_full,heads,head_dim] -> [N_full,heads*head_dim]
    full_out = full_res.squeeze(0).flatten(-2, -1)  # type: ignore  # [N_full,heads*head_dim]

    out_all = from_mode_splits(causal_out, full_out, packed_query_states)
    return out_all


def multi_control_two_way_attention(
    packed_query_states: SequencePack,
    packed_key_states: SequencePack,
    packed_value_states: SequencePack,
    split_info: SplitInfo,
) -> SequencePack:
    """Two-way attention for multi-control transfer inference.

    N independent single-control attention passes; noisy output = weighted sum.

    Layout of the "full/gen" segment (mirrors the packed batch built by ``build_transfer_batch``):

        full = [ctrl_1 | ctrl_2 | ... | ctrl_N | noisy]

    For each control i, one independent maskless SDPA is computed:

        ctrl_i and noisy both attend to KV = [text | ctrl_i | noisy]

    The final outputs are:
      - ctrl_i output: from pass i only
      - noisy output:  w_1 * noisy_out_1 + ... + w_N * noisy_out_N  (weighted sum)

    All SDPA calls are maskless → Flash Attention is always active.
    N=1, w=1.0 → identical to ``two_way_attention``.

    Padding safety:
      Both ``get_causal_seq`` and ``get_full_only_seq`` can return padded rows.
      We unpad to valid token counts before each SDPA so that padded rows
      never enter the softmax denominator.

    Args:
        packed_query/key/value_states: SequencePack for a single sample.
        split_info: SplitInfo carrying ``control_stream_token_ranges``,
            ``noisy_token_range``, and ``control_weights`` (all must be non-None).
    """
    assert not torch.is_grad_enabled(), "Multi-control attention does not support grad mode"
    assert split_info.control_stream_token_ranges is not None
    assert split_info.noisy_token_range is not None
    assert split_info.control_weights is not None

    ctrl_ranges = split_info.control_stream_token_ranges
    noisy_s, noisy_e = split_info.noisy_token_range
    weights = split_info.control_weights

    # ── 1. Text self-attention (causal) ──────────────────────────────────────
    causal_q, causal_q_offsets = get_causal_seq(packed_query_states)
    causal_k, causal_k_offsets = get_causal_seq(packed_key_states)
    causal_v, _ = get_causal_seq(packed_value_states)

    use_dont_care_mask = causal_q_offsets is causal_k_offsets

    # No varlen metadata: this pack holds one sample, so the offsets are a single
    # [0, n_text].
    #
    # Unlike _sdpa these streams are still padded -- nothing unpads them -- so dense keys
    # over the padded length rather than over [0, n_text]. That costs nothing here (the text
    # stream is small enough that both forms are launch-bound) and changes no real row:
    # padding is appended after every real token, so a real query i < n_text only ever
    # attends keys <= i, all of them real.
    causal_res = attention(
        causal_q.unsqueeze(0),
        causal_k.unsqueeze(0),
        causal_v.unsqueeze(0),
        is_causal=True,
        causal_type=CausalType.DontCare if use_dont_care_mask else CausalType.TopLeft,
    )
    causal_out = causal_res.squeeze(0).flatten(-2, -1)  # type: ignore  # [N_text, Hq*D]

    # ── 2. Extract unpadded full/gen tokens ──────────────────────────────────
    full_q, _ = get_full_only_seq(packed_query_states)
    full_k, _ = get_full_only_seq(packed_key_states)
    full_v, _ = get_full_only_seq(packed_value_states)

    # Read both counts off the pack rather than off the offsets tensors. `int(offsets[-1])` reads
    # device memory, so under torch.compile it yields an unbacked symint and every slice below
    # becomes data-dependent. That is fatal now that this path reaches cuDNN: its Inductor lowering
    # compares the heads-first KV stride against the head dim, and for KV length `u + n` it cannot
    # decide `128 * Max(1, u + n) > 128`. The pack already carries the same two counts as host-side
    # ints, and they are exact rather than an approximation: `_compute_mode_indices_and_offsets`
    # builds a mode's offsets and its index list in one pass over `split_lens`, so
    # `offsets[-1] == len(indices) == num_<mode>_tokens`. Ulysses CP restores the full sequence on
    # every rank before dispatch, so the batch-wide counts are the right ones here.
    n_text, _ = get_num_real_tokens(packed_key_states)
    _, n_full = get_num_real_tokens(packed_query_states)

    # The control ranges + noisy range partition the full/gen segment with noisy last, so `noisy_e`
    # is exactly the number of valid gen tokens.
    assert n_full == noisy_e, f"gen stream holds {n_full} real tokens but the control split ends at {noisy_e}"

    # Unpad to avoid padded rows entering the softmax denominator.
    causal_k_v = causal_k[:n_text]  # [N_text, Hkv, D]
    # Scale the shared text V once before the control loop. Each pass appends its
    # own control and noisy values at their original scale.
    causal_v, _ = get_causal_seq(values_for_generation(packed_value_states))
    causal_v_v = causal_v[:n_text]  # [N_text, Hkv, D]
    full_q_v = full_q[:n_full]  # [N_full, Hq,  D]
    full_k_v = full_k[:n_full]  # [N_full, Hkv, D]
    full_v_v = full_v[:n_full]  # [N_full, Hkv, D]

    noisy_q = full_q_v[noisy_s:noisy_e]  # [N_noisy, Hq,  D]
    noisy_k = full_k_v[noisy_s:noisy_e]  # [N_noisy, Hkv, D]
    noisy_v = full_v_v[noisy_s:noisy_e]  # [N_noisy, Hkv, D]

    def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Maskless attention using imaginaire.attention() → [N_q, Hq*D]."""
        # No varlen metadata on purpose. Every tensor here was unpadded above and
        # each pass is a single (batch=1) sequence, so cumulative offsets would be
        # exactly [0, n] -- one range spanning the whole tensor, constraining
        # nothing its shape does not already. Passing them is not free: the
        # frontend derives `is_varlen` from their presence and feeds it to
        # `choose_backend`, and cuDNN declines varlen outright, so the varlen form
        # silently fell through to NATTEN. Dropping it lets cuDNN take this path:
        # measured on GB200, 1.3x-3.7x faster per call and 1.2x-1.9x over the
        # whole function, and no further from a float64 reference than the NATTEN
        # path it replaces.
        res = attention(
            q.unsqueeze(0),  # [1, N_q,  Hq,  D]
            k.unsqueeze(0),  # [1, N_kv, Hkv, D]
            v.unsqueeze(0),  # [1, N_kv, Hkv, D]
        )  # [1, N_q, Hq, D]
        return res.squeeze(0).flatten(-2, -1)  # type: ignore  # [N_q, Hq*D]

    # ── 3. N independent single-control passes ────────────────────────────────
    # For each control i: KV = [text | ctrl_i | noisy] — maskless SDPA.
    # ctrl_i attends to [text, ctrl_i, noisy] → stored directly in full_out.
    # noisy  attends to [text, ctrl_i, noisy] → accumulated as weighted sum.
    full_out_v = full_q_v.new_zeros(n_full, causal_out.shape[-1])
    noisy_out_acc: torch.Tensor | None = None

    for i, (cs, ce) in enumerate(ctrl_ranges):
        ctrl_k_i = full_k_v[cs:ce]
        ctrl_v_i = full_v_v[cs:ce]
        ctrl_q_i = full_q_v[cs:ce]

        # KV context for this pass: [text | ctrl_i | noisy]
        kv_k_i = torch.cat([causal_k_v, ctrl_k_i, noisy_k], dim=0)
        kv_v_i = torch.cat([causal_v_v, ctrl_v_i, noisy_v], dim=0)

        # ctrl_i output — stored directly
        full_out_v[cs:ce] = _sdpa(ctrl_q_i, kv_k_i, kv_v_i)

        # noisy output for pass i — accumulate weighted sum
        noisy_out_i = _sdpa(noisy_q, kv_k_i, kv_v_i)
        if noisy_out_acc is None:
            noisy_out_acc = weights[i] * noisy_out_i
        else:
            noisy_out_acc = noisy_out_acc + weights[i] * noisy_out_i

    assert noisy_out_acc is not None
    full_out_v[noisy_s:noisy_e] = noisy_out_acc

    # Re-pad to original shape so downstream layers see consistent tensor sizes.
    full_out = full_q.new_zeros(full_q.shape[0], full_out_v.shape[-1])
    full_out[:n_full] = full_out_v

    return from_mode_splits(causal_out, full_out, packed_query_states)


def _multiview_gen_description(
    attention_mask: SplitInfo,
) -> tuple[MultiviewMasklessPlan | None, BlockMask | None, FlexBackend | None, FlexCudnnPlan | None] | None:
    """How this pack's GEN pass is described, or ``None`` when it is not a multiview pack.

    ``getattr`` throughout because ``_is_split_info_compatible`` also accepts duck-typed metadata
    that predates these fields. Exactly one of the descriptions is ever set: the run resolved
    which multiview attention it takes once, in the network's constructor.
    """
    maskless_plan = getattr(attention_mask, "multiview_maskless", None)
    flex_block_mask = getattr(attention_mask, "flex_block_mask", None)
    flex_cudnn_plan = getattr(attention_mask, "flex_cudnn_plan", None)
    if maskless_plan is None and flex_block_mask is None and flex_cudnn_plan is None:
        return None
    return maskless_plan, flex_block_mask, getattr(attention_mask, "flex_backend", None), flex_cudnn_plan


def dispatch_attention(
    packed_query_states: SequencePack,
    packed_key_states: SequencePack,
    packed_value_states: SequencePack,
    attention_mask: SplitInfo,
    natten_metadata: dict | None = None,
    memory_value: MemoryValue | None = None,
    packed_key_states_normalized: SequencePack | None = None,
) -> tuple[SequencePack, KVToStore | None]:
    if memory_value is not None:
        raise ValueError("MemoryValue is not supported by dispatch_attention")

    if not _is_split_info_compatible(attention_mask):
        raise TypeError(f"Unsupported attention metadata: {type(attention_mask)}")

    if (cape_payload := getattr(attention_mask, "rotary_cape_payload", None)) is not None:
        packed_query_states = apply_av_cape(packed_query_states, cape_payload)
        packed_key_states = apply_av_cape(packed_key_states, cape_payload)
        if packed_key_states_normalized is not None:
            packed_key_states_normalized = apply_av_cape(packed_key_states_normalized, cape_payload)

    # getattr because _is_split_info_compatible also accepts duck-typed metadata that predates
    # this field. Checked before the control ranges only for reading order: the network sets it
    # exactly for packs that carry a single vision item, which is never a multi-control pack.
    # Multi-control first, because it is a property of the *layout* rather than a choice of
    # attention: several control streams per sample, combined as a weighted sum of independent
    # passes, which only this function implements. Both the mask and the decomposition are
    # alternatives for the ordinary layout, so testing them first would make precedence depend
    # on which of the two was configured -- multi-control winning under the mask and losing
    # under the decomposition, for the same pack.
    if attention_mask.control_stream_token_ranges is not None:
        output = multi_control_two_way_attention(
            packed_query_states,
            packed_key_states,
            packed_value_states,
            attention_mask,
        )
    elif (multiview_gen := _multiview_gen_description(attention_mask)) is not None:
        # The multiview pathway. Its UND half is shared and its GEN half is whichever of the two
        # (flex vs maskless w/ LSE merge)the run resolved to.
        maskless_plan, flex_block_mask, flex_backend, flex_cudnn_plan = multiview_gen
        output = multiview_attention(
            packed_query_states,
            packed_key_states,
            packed_value_states,
            maskless_plan=maskless_plan,
            flex_block_mask=flex_block_mask,
            flex_backend=flex_backend,
            flex_cudnn_plan=flex_cudnn_plan,
            packed_key_states_normalized=packed_key_states_normalized,
        )
    elif attention_mask.is_three_way:
        output = three_way_attention(
            packed_query_states,
            packed_key_states,
            packed_value_states,
            natten_metadata=natten_metadata,
            attention_meta=attention_mask,
            packed_key_states_normalized=packed_key_states_normalized,
        )
    else:
        output = two_way_attention(
            packed_query_states,
            packed_key_states,
            packed_value_states,
            packed_key_states_normalized=packed_key_states_normalized,
        )
    return output, None


def _build_packed_attention_metadata(
    packing_layout: str,
    *,
    packed_sequence: torch.Tensor,
    attn_modes: list[str],
    split_lens: list[int],
    sample_lens: list[int],
    head_dim: int,
    num_layers: int,
    token_shapes: Sequence[tuple[int, ...]] | None = None,
    natten_parameter_list: list | None = None,
    video_temporal_causal: bool = False,
    skip_natten_metadata: bool = False,
    vision_token_shapes: list[tuple[int, int, int]] | None = None,
    action_token_shapes: list[tuple[int, ...]] | None = None,
    num_action_tokens_per_supertoken: int = 0,
    null_action_supertokens: bool = False,
) -> tuple[torch.device, AttentionMaskType, list | None]:
    device = packed_sequence.device
    natten_metadata_list = None
    if packing_layout == "two_way":
        attention_meta = SplitInfo(
            split_lens=split_lens,
            attn_modes=attn_modes,
            sample_lens=sample_lens,
            actual_len=int(packed_sequence.shape[0]),
        )
    elif packing_layout == "three_way":
        attention_meta = SplitInfo(
            split_lens=split_lens,
            attn_modes=attn_modes,
            sample_lens=sample_lens,
            actual_len=int(packed_sequence.shape[0]),
            is_three_way=True,
            vision_token_shapes=vision_token_shapes,
            action_token_shapes=action_token_shapes,
            num_action_tokens_per_supertoken=num_action_tokens_per_supertoken,
            null_action_supertokens=null_action_supertokens,
        )
        # Some memory-driven attention paths implement temporal visibility in
        # their own attention kernels; skip NATTEN metadata for those paths.
        if not skip_natten_metadata:
            # Temporal causal: encode (T, S) supertoken layout; spatial NATTEN: encode (H, W) layout.
            if video_temporal_causal:
                if vision_token_shapes is None:
                    raise ValueError(
                        "video_temporal_causal needs vision_token_shapes: the (T, H, W) layout per vision "
                        "item is what defines the supertoken boundaries the temporal mask is built from."
                    )
                natten_metadata_list = generate_temporal_causal_natten_metadata(
                    vision_token_shapes=vision_token_shapes,
                    num_action_tokens_per_supertoken=num_action_tokens_per_supertoken,
                    num_layers=num_layers,
                    head_dim=head_dim,
                    device=device,
                    dtype=packed_sequence.dtype,
                    requires_grad=packed_sequence.requires_grad,
                )
            else:
                natten_metadata_list = generate_natten_metadata(
                    token_shapes=token_shapes,
                    head_dim=head_dim,
                    num_layers=num_layers,
                    device=device,
                    dtype=packed_sequence.dtype,
                    requires_grad=packed_sequence.requires_grad,
                    natten_parameter_list=natten_parameter_list,
                )
    else:
        raise ValueError(f"Invalid packing_layout: {packing_layout}. Must be 'two_way' or 'three_way'.")
    return device, attention_meta, natten_metadata_list

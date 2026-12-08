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

"""HF ``ALL_ATTENTION_FUNCTIONS`` adapter delegating to ``imaginaire.attention``.

Registered as the ``"cosmos"`` entry in HF's attention dispatch.
``imaginaire.attention`` owns backend selection (cuDNN / NATTEN / flash2 /
flash3); to fall back to HF's own flash_attention_2 set
``policy.attn_implementation=flash_attention_2``.

Layout: HF passes Q/K/V as BHSD ``[B, num_heads, N, head_dim]`` and expects
BSHD output. ``imaginaire.attention`` is BSHD throughout, so we transpose on
entry; output layout already matches HF's expected return.

Varlen: HF's flash-attention protocol passes ``cu_seq_lens_{q,k}`` / ``max_length_{q,k}``
for sequence-packed batches, which map onto ``imaginaire.attention``'s
``cumulative_seqlen_{Q,KV}`` / ``max_seqlen_{Q,KV}``. Backend selection accounts for it —
cuDNN has no varlen integration and its checker rejects the call, so the dispatcher lands
on flash2/flash3 — meaning callers get varlen by passing the kwargs and nothing else.

Strict guards (raise rather than silently break loss parity):
- ``dropout > 0`` — ``imaginaire.attention`` has no dropout parameter.
  Qwen3-VL has ``attention_dropout=0`` so this never triggers in practice.
- ``attention_mask is not None`` — adapter expects causal mask via
  ``is_causal=True`` (and no padding, i.e. Qwen3-VL VLM training with
  ``max_batch_size=1``). A 4-D additive mask would need explicit handling.
- ``max_length_{q,k}`` given as tensors — see :func:`hf_attention_cosmos`.

True sequence packing: when the batch is a single
``B=1`` concatenated row, the standard ``cu_seq_lens_{q,k}`` / ``max_length_{q,k}``
metadata are threaded down as kwargs
(``VLMModel.training_step`` -> ``Qwen3VLForConditionalGeneration.forward(**kwargs)`` ->
... -> this adapter). When present, we run **block-diagonal varlen causal** attention
via ``imaginaire.attention``'s varlen path (one segment per packed sample plus the FP8
pad tail) so each sample attends causally only within itself — semantically identical to
the per-row causal mask of padded batching. ``attention_mask`` stays ``None`` in this mode
(it is popped in ``training_step`` and ``create_causal_mask`` early-exits under cosmos).

Backend selection remains in the shared attention dispatcher. Validated packed causal
self-attention requests ``CausalType.DontCare`` on data-center Blackwell, where FA4
training is qualified: equal per-conversation Q/KV lengths make top-left and
bottom-right masks equivalent. Other GPUs and dense/cache attention retain
``CausalType.TopLeft``; FA4 cannot satisfy that explicit alignment request.

Narrow causal-varlen contract: true-packed text uses block-diagonal causal
self-attention with shared Q/KV boundaries (``B=1``, ``q_len == kv_len``). Those
extra guards apply only when ``module.is_causal`` is true; the existing non-causal
Qwen vision-tower varlen path remains supported.
"""

from __future__ import annotations

from typing import Any, cast

import torch

from cosmos_framework.model.attention.frontend import attention as imag_attention
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.attention.support import is_blackwell_dc
from cosmos_framework.parallelism.vlm_context_parallel import (
    sequence_all_to_all,
    sequence_all_to_all_dtensor,
)


def _hf_attention_cosmos_local(
    module: torch.nn.Module,
    query: torch.Tensor,  # [B, num_heads, N, head_dim] (BHSD)
    key: torch.Tensor,  # [B, num_kv_heads, N_kv, head_dim]
    value: torch.Tensor,  # [B, num_kv_heads, N_kv, head_dim]
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    cu_seq_lens_q: torch.Tensor | None = None,  # [num_sequences+1]
    cu_seq_lens_k: torch.Tensor | None = None,  # [num_sequences+1]
    max_length_q: int | None = None,
    max_length_k: int | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """HF-protocol attention callable that delegates to imaginaire.attention.

    Returns ``(attn_output, attn_weights)``. ``attn_weights`` is always ``None``
    — the in-house attention does not materialize the attention matrix, and
    Qwen3-VL does not consume ``attn_weights``.

    Passing ``cu_seq_lens_{q,k}`` and ``max_length_{q,k}`` selects varlen attention over a
    sequence-packed batch (batch dim 1, sequences concatenated without padding), which is
    how the Qwen3-VL vision tower packs the images and frames of a step.

    ``max_length_{q,k}`` must be Python ints. HF's own flash-attention call sites pass the
    tensor ``(cu_seqlens[1:] - cu_seqlens[:-1]).max()`` instead, and accepting that would
    mean calling ``.item()`` here — a device-to-host copy, per attention module, per
    forward, that stalls the CPU until the queued GPU work drains. The caller is expected
    to compute the value once for the whole tower instead (see
    ``monkey_patch.patch_qwen3_vl_vision_varlen_attention``), so a tensor here is a bug
    worth surfacing rather than silently paying for.
    """
    if dropout != 0.0:
        raise NotImplementedError(
            f"cosmos adapter does not support dropout > 0 (got {dropout}); "
            "imaginaire.attention has no dropout parameter. "
            "Qwen3-VL config has attention_dropout=0 so this should never trigger."
        )

    if attention_mask is not None:
        raise NotImplementedError(
            "cosmos adapter does not support explicit attention_mask. "
            "Qwen3-VL VLM training with max_batch_size=1 should pass None here "
            "(causal mask is handled via is_causal=True). If you hit this assert, "
            "either the batch contains padding — pack it and pass cu_seq_lens_{q,k} / "
            "max_length_{q,k} instead — or a 4-D additive mask was supplied (needs "
            "explicit handling). Silently ignoring it would break loss parity with "
            "the HF FA2 baseline."
        )
    if sliding_window is not None:
        raise NotImplementedError(
            "cosmos adapter does not support sliding_window. Qwen3-VL VLM training should pass None here."
        )

    if "cu_seqlens" in kwargs or "max_seqlen" in kwargs:
        legacy_varlen_keys = [key for key in ("cu_seqlens", "max_seqlen") if key in kwargs]
        raise ValueError(
            f"legacy varlen aliases {legacy_varlen_keys} are unsafe because they can silently "
            "select dense attention; use cu_seq_lens_q/cu_seq_lens_k and max_length_q/max_length_k"
        )

    is_causal = bool(getattr(module, "is_causal", False))
    # Dense/cache calls retain their alignment; only validated packed self-attention
    # below can ignore the causal alignment without changing visibility.
    causal_type = CausalType.TopLeft if is_causal else None
    is_varlen = cu_seq_lens_q is not None or cu_seq_lens_k is not None
    if is_varlen:
        if cu_seq_lens_q is None or cu_seq_lens_k is None:
            raise ValueError(
                f"varlen attention needs both cu_seq_lens_q and cu_seq_lens_k, got {cu_seq_lens_q=}, {cu_seq_lens_k=}."
            )
        if isinstance(max_length_q, torch.Tensor) or isinstance(max_length_k, torch.Tensor):
            raise TypeError(
                "max_length_q/max_length_k must be Python ints, not tensors: reading a tensor here "
                "costs a device-to-host sync per attention call. Compute the maximum once per "
                "forward and pass the int (see monkey_patch.patch_qwen3_vl_vision_varlen_attention)."
            )
        if max_length_q is None or max_length_k is None:
            raise ValueError(
                f"varlen attention needs both max_length_q and max_length_k, got {max_length_q=}, {max_length_k=}."
            )
        if is_causal and cu_seq_lens_q is not cu_seq_lens_k:
            raise ValueError("causal true-packed self-attention requires one shared Q/KV boundary tensor")
        # imaginaire.attention requires int32; HF's vision tower already builds cu_seqlens as
        # int32 (except under torch.jit tracing), so this is normally a no-op and never a sync.
        cu_seq_lens_q = cu_seq_lens_q.to(torch.int32)
        cu_seq_lens_k = cu_seq_lens_k.to(torch.int32)
        if is_causal:
            if query.shape[0] != 1 or key.shape[0] != 1 or value.shape[0] != 1:
                raise NotImplementedError(
                    "causal varlen attention is reserved for a single B=1 true-packed row; "
                    f"got q={query.shape[0]}, k={key.shape[0]}, v={value.shape[0]}"
                )
            if not (query.shape[-2] == key.shape[-2] == value.shape[-2]):
                raise NotImplementedError(
                    "causal varlen attention requires self-attention with q_len == k_len == v_len; "
                    f"got q={query.shape[-2]}, k={key.shape[-2]}, v={value.shape[-2]}"
                )
            if cu_seq_lens_q.shape != cu_seq_lens_k.shape or max_length_q != max_length_k:
                raise ValueError(
                    "causal varlen attention requires identical Q/KV segmentation; "
                    f"got shapes {cu_seq_lens_q.shape}/{cu_seq_lens_k.shape} and "
                    f"max lengths {max_length_q}/{max_length_k}"
                )

            # Our FA4 integration uses the built-in causal path: it accepts BottomRight
            # or DontCare, not explicit TopLeft. This is not a universal FA4 limitation:
            # upstream custom mask_mod can express top-left visibility, but that path is
            # not wired or qualified here (including backward and GPU/version support).
            # When corresponding Q/K sequences have equal lengths and matching
            # boundaries, top-left and bottom-right causal masks are equivalent.
            # Use DontCare only on qualified data-center Blackwell GPUs. On Hopper,
            # TopLeft preserves the existing NATTEN route instead of making flash3
            # or flash4 eligible by default. Other architectures retain TopLeft.
            causal_type = CausalType.DontCare if is_blackwell_dc(query.device) else CausalType.TopLeft

    # BHSD -> BSHD
    q = query.transpose(1, 2)
    k = key.transpose(1, 2)
    v = value.transpose(1, 2)

    # Cast fp32 -> bf16 if needed.
    # imaginaire's flash2/flash3/cuDNN backends only accept fp16/bf16; NATTEN
    # also accepts fp32 but routing fp32 attention loses Tensor Core
    # acceleration (10-20x slower). HF's flash_attention_2 internally casts
    # fp32->bf16 and we replicate that so this adapter is a drop-in replacement
    # and performance-equivalent regardless of which backend gets selected.
    # In practice FSDP2's mp_policy almost always hands us bf16 already, so
    # this branch is taken rarely.
    orig_dtype = q.dtype
    needs_cast = orig_dtype not in (torch.float16, torch.bfloat16)
    if needs_cast:
        q = q.to(torch.bfloat16)
        k = k.to(torch.bfloat16)
        v = v.to(torch.bfloat16)

    out = imag_attention(
        q,
        k,
        v,
        is_causal=is_causal,
        causal_type=causal_type,
        scale=scaling,
        cumulative_seqlen_Q=cu_seq_lens_q,
        cumulative_seqlen_KV=cu_seq_lens_k,
        max_seqlen_Q=max_length_q,
        max_seqlen_KV=max_length_k,
        # Backend selection has its own flag; the model/CLI sets the Torch mode.
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )
    # imag_attention returns a bare Tensor unless return_lse=True (which we don't pass);
    # cast narrows the Tensor | tuple[Tensor, Tensor] return type.
    out = cast(torch.Tensor, out)

    if needs_cast:
        out = out.to(orig_dtype)

    # out is BSHD [B, N, num_heads, head_dim_v] — matches HF's expected return shape.
    return out, None


def hf_attention_cosmos(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    cu_seq_lens_q: torch.Tensor | None = None,
    cu_seq_lens_k: torch.Tensor | None = None,
    max_length_q: int | None = None,
    max_length_k: int | None = None,
    decoder_attention_chunks: tuple[tuple[int, int, int, int, int], ...] | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Exchange sequence/head shards before dense or globally segmented attention.

    Packed boundaries remain global: each head owner sees the complete pack and
    applies the same isolated per-conversation attention as CP1. Vision modules
    have no CP group and retain their original attention path.
    """
    cp_group = getattr(module, "_cosmos_cp_group", None)
    cp_mesh = getattr(module, "_cosmos_cp_mesh", None)
    if cp_group is not None:
        if not getattr(module, "is_causal", False):
            raise ValueError("CP requires causal decoder self-attention")
        kv_repeats = getattr(module, "_cosmos_cp_kv_repeats", 1)
        if kv_repeats > 1:
            # Contiguous query-head groups share KV. Backward sums the repeated heads after the reverse exchange.
            key = key.repeat_interleave(kv_repeats, dim=1)  # [B,H_kv*R,S,D]
            value = value.repeat_interleave(kv_repeats, dim=1)  # [B,H_kv*R,S,D]
        if cp_mesh is not None:
            query = sequence_all_to_all_dtensor(query, cp_mesh, scatter_dim=1, gather_dim=2)  # [B,H_cp,T,D]
            key = sequence_all_to_all_dtensor(key, cp_mesh, scatter_dim=1, gather_dim=2)  # [B,H_kv_cp,T,D]
            value = sequence_all_to_all_dtensor(value, cp_mesh, scatter_dim=1, gather_dim=2)  # [B,H_kv_cp,T,D]
        else:
            query = sequence_all_to_all(query, cp_group, scatter_dim=1, gather_dim=2)  # [B,H_cp,T,D]
            key = sequence_all_to_all(key, cp_group, scatter_dim=1, gather_dim=2)  # [B,H_kv_cp,T,D]
            value = sequence_all_to_all(value, cp_group, scatter_dim=1, gather_dim=2)  # [B,H_kv_cp,T,D]
    if decoder_attention_chunks is not None:
        if (
            not getattr(module, "is_causal", False)
            or cu_seq_lens_q is None
            or cu_seq_lens_k is not cu_seq_lens_q
            or max_length_q != max_length_k
            or query.shape[0] != 1
            or key.shape[0] != 1
            or value.shape[0] != 1
            or not (query.shape[2] == key.shape[2] == value.shape[2])
        ):
            raise ValueError("Decoder attention chunks require B=1 causal self-attention with shared boundaries")
        if (
            not decoder_attention_chunks
            or decoder_attention_chunks[-1][1] != cu_seq_lens_q.numel() - 1
            or decoder_attention_chunks[-1][3] != query.shape[2]
        ):
            raise ValueError("Decoder attention chunks must cover the complete packed row")
        end_sequence = end_token = 0
        outputs: list[torch.Tensor] = []
        for first, end, token_start, token_end, max_length in decoder_attention_chunks:
            if (
                first != end_sequence
                or token_start != end_token
                or end <= first
                or token_end <= token_start
                or max_length <= 0
                or end >= cu_seq_lens_q.numel()
                or token_end > query.shape[2]
            ):
                raise ValueError("Decoder attention chunks must be contiguous, positive and ordered")
            boundaries = cu_seq_lens_q[first : end + 1] - token_start
            output, _ = _hf_attention_cosmos_local(
                module,
                query[:, :, token_start:token_end],
                key[:, :, token_start:token_end],
                value[:, :, token_start:token_end],
                attention_mask,
                dropout=dropout,
                scaling=scaling,
                sliding_window=sliding_window,
                cu_seq_lens_q=boundaries,
                cu_seq_lens_k=boundaries,
                max_length_q=max_length,
                max_length_k=max_length,
                **kwargs,
            )
            outputs.append(output)
            end_sequence, end_token = end, token_end
        if end_sequence != cu_seq_lens_q.numel() - 1 or end_token != query.shape[2]:
            raise ValueError("Decoder attention chunks must cover all sequences and tokens")
        output = torch.cat(outputs, dim=1) if len(outputs) > 1 else outputs[0]
    else:
        output, _ = _hf_attention_cosmos_local(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            sliding_window=sliding_window,
            cu_seq_lens_q=cu_seq_lens_q,
            cu_seq_lens_k=cu_seq_lens_k,
            max_length_q=max_length_q,
            max_length_k=max_length_k,
            **kwargs,
        )
    if cp_group is not None:
        if cp_mesh is not None:
            output = sequence_all_to_all_dtensor(output, cp_mesh, scatter_dim=1, gather_dim=2)  # [B,T_cp,H,D]
        else:
            output = sequence_all_to_all(output, cp_group, scatter_dim=1, gather_dim=2)  # [B,T_cp,H,D]
    return output, None

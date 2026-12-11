# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""
the internal repository Attention Subpackage:
Unified implementation for all Attention implementations.

SDPA Backend: dense attention through the public ``F.scaled_dot_product_attention`` API.

Unlike the cuDNN backend's raw ``aten._scaled_dot_product_cudnn_attention`` call, the public op
has an ONNX translation and no dynamic-KV meta guards, so this backend exports cleanly through
``torch.export`` / ONNX (where TensorRT fuses it into a single attention kernel). It is dense-only:
no varlen and no logsumexp.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from cosmos_framework.model.attention.checks import assert_universal_tensor_checks
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.attention.sdpa.checks import sdpa_attention_check


def sdpa_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    is_causal: bool = False,
    causal_type: CausalType | None = None,
    scale: float | None = None,
    cumulative_seqlen_Q: Tensor | None = None,
    cumulative_seqlen_KV: Tensor | None = None,
    max_seqlen_Q: int | None = None,
    max_seqlen_KV: int | None = None,
    return_lse: bool = False,
    backend_kwargs: dict | None = None,
    deterministic: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """
    Runs SDPA Attention on given operands (Q, K, V) with the heads-last contiguous layout
        (`[batch, seqlen, heads, head_dim]`), dispatched through
        ``F.scaled_dot_product_attention``.

    Parameters:
        query (Tensor): 4-D query tensor, with the heads-last contiguous layout
            (`[batch, seqlen, heads, head_dim]`)

        key (Tensor): 4-D key tensor, with the heads-last contiguous layout
            (`[batch, seqlen_kv, heads_kv, head_dim]`)

        value (Tensor): 4-D value tensor, with heads-last contiguous layout
            (`[batch, seqlen_kv, heads_kv, head_dim_v]`)

        is_causal (bool): whether or not causal masking is enabled. Default is False.

        causal_type (CausalType): causal masking mode. Choices: `CausalType.TopLeft`,
            `CausalType.DontCare`. Required when `is_causal = True`. SDPA's causal masking is
            top-left aligned.

        scale (float | None): Dot product scale (attention scale). Defaults to head_dim ** -0.5.

        cumulative_seqlen_Q (Tensor | None): (varlen) Not supported by this backend.

        cumulative_seqlen_KV (Tensor | None): (varlen) Not supported by this backend.

        max_seqlen_Q (int | None): (varlen) Not supported by this backend.

        max_seqlen_KV (int | None): (varlen) Not supported by this backend.

    Other Parameters:
        return_lse (bool): Whether to return the logsumexp values. Not supported by this backend.

        backend_kwargs (dict | None): Key-value pair for passing backend-specific arguments. Only
            ``deterministic`` is recognized (and must be False); any other key raises an error.

        deterministic (bool): Deterministic backward pass required. Not supported by this backend.

    Returns:
        output (Tensor): 4-D output tensor, with the heads-last contiguous layout
            (`[batch, seqlen, heads, head_dim_v]`).
    """

    is_varlen = cumulative_seqlen_Q is not None
    assert_universal_tensor_checks(query, key, value)

    backend_kwargs = backend_kwargs.copy() if backend_kwargs is not None else {}
    # Determinism in backend_kwargs supersedes primary flag, if set to True
    if "deterministic" in backend_kwargs:
        deterministic = deterministic or backend_kwargs["deterministic"]
        del backend_kwargs["deterministic"]

    assert sdpa_attention_check(
        query_shape=query.shape,
        key_shape=key.shape,
        value_shape=value.shape,
        dtype=query.dtype,
        device=query.device,
        requires_grad=query.requires_grad or key.requires_grad or value.requires_grad,
        is_causal=is_causal,
        causal_type=causal_type,
        is_varlen=is_varlen,
        deterministic=deterministic,
        return_lse=return_lse,
        raise_error=True,
    )

    # sdpa_attention_check should prevent this assertion failing (varlen is not supported).
    assert not is_varlen

    # F.scaled_dot_product_attention takes no extra operator arguments; reject anything
    # unrecognized instead of silently ignoring it.
    if backend_kwargs:
        raise ValueError(f"SDPA Attention backend received unsupported backend_kwargs: {sorted(backend_kwargs)}.")

    scale = scale if scale is not None else query.shape[-1] ** -0.5

    heads = query.shape[-2]
    heads_kv = key.shape[-2]
    assert heads % heads_kv == 0
    group_size = heads // heads_kv

    # SDPA expects the heads-first layout: [B,H,S,D].
    q = query.transpose(1, 2)  # [B,H,S_q,D]
    k = key.transpose(1, 2)  # [B,H_kv,S_kv,D]
    v = value.transpose(1, 2)  # [B,H_kv,S_kv,D_v]

    if scale < 0:
        # The ONNX exporter folds sqrt(scale) into Q and K; a negative scale would export as
        # NaN. Negating Q carries the sign into the scores instead.
        q, scale = -q, -scale

    # Expand grouped KV heads explicitly rather than through F.sdpa's enable_gqa: functional
    # replacements on the exported graph (e.g. ModelOpt's FP8-MHA quantization) cannot see
    # inside enable_gqa. index_select rather than repeat_interleave: repeat_interleave's
    # output_size emits a min() guard on the K/V length that torch.export on Torch 2.10
    # cannot prove.
    if group_size > 1:
        head_index = torch.arange(heads, device=k.device) // group_size  # [H]
        k = k.index_select(1, head_index)  # [B,H,S_kv,D]
        v = v.index_select(1, head_index)  # [B,H,S_kv,D_v]

    output = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, scale=scale)  # [B,H,S_q,D_v]

    output = output.transpose(1, 2).contiguous()  # [B,S_q,H,D_v]
    return output

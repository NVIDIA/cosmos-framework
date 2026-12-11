# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""
the internal repository Attention Subpackage:
Unified implementation for all Attention implementations.

SDPA backend checks
"""

from functools import partial

import torch

from cosmos_framework.model.attention.checks import attention_param_checks, attention_tensor_checks
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.attention.support import log_or_raise_error


def sdpa_attention_check(
    query_shape: torch.Size,
    key_shape: torch.Size,
    value_shape: torch.Size,
    dtype: torch.dtype,
    device: torch.device,
    requires_grad: bool,
    is_causal: bool,
    causal_type: CausalType,
    is_varlen: bool,
    deterministic: bool = False,
    return_lse: bool = False,
    is_compiling: bool = False,
    raise_error: bool = False,
) -> bool:
    """
    Input validation function for the SDPA backend.
    Runs the common and SDPA-specific checks. Returns False if any checks fail, otherwise True.

    ``F.scaled_dot_product_attention`` ships with PyTorch and runs on any device, so unlike the
    other backends there is no environment or architecture requirement.

    Parameters:
        query_shape (torch.Size): Shape of 4-D query tensor (`[batch, seqlen, heads, head_dim]`).

        key_shape (torch.Size): Shape of 4-D key tensor (`[batch, seqlen_kv, heads_kv, head_dim]`).

        value_shape (torch.Size): Shape of 4-D value tensor (`[batch, seqlen_kv, heads_kv, head_dim_v]`).

        dtype (torch.dtype): Data type of tensors.

        device (torch.device): Device of tensors.

        requires_grad (bool): Whether tensors require gradients (training vs inference).

        is_causal (bool): whether or not causal masking is enabled.

        causal_type (CausalType): causal masking mode. Choices: `CausalType.TopLeft`,
            `CausalType.DontCare`. Required when `is_causal = True`.

        is_varlen (bool): whether or not a variable length (varlen) use case. Must be inferred
            beforehand based on arguments such as seqlens_{Q,KV} or cumulative_seqlen_{Q,KV} being
            passed.

        deterministic (bool): Deterministic backward pass required.

        raise_error (bool): whether to raise an error if any checks fail, instead of just returning
            False. Default is False.

    Returns:
        success (bool): whether use case is compatible with the SDPA backend.

    """
    target_fn = partial(log_or_raise_error, raise_error=raise_error)

    # Reject unsupported varlen calls before inspecting symbolic tensor shapes.
    if is_varlen:
        target_fn("Varlen for SDPA Attention is not supported.", exception=RuntimeError)
        return False

    if return_lse:
        # The public SDPA API does not expose the logsumexp statistics.
        target_fn("SDPA Attention cannot return the logsumexp.", exception=RuntimeError)
        return False

    if deterministic:
        target_fn("SDPA Attention does not support deterministic mode.", exception=RuntimeError)
        return False

    supported_dtypes = [torch.float16, torch.bfloat16, torch.float32]
    if not attention_tensor_checks(
        query_shape=query_shape,
        key_shape=key_shape,
        value_shape=value_shape,
        dtype=dtype,
        requires_grad=requires_grad,
        supported_dtypes_forward=supported_dtypes,
        supported_dtypes_backward=supported_dtypes,
        supports_mla=False,
        supports_gqa_mqa=True,
        raise_error=raise_error,
        backend_name="SDPA Attention",
    ):
        target_fn("SDPA does not support the given inputs.", exception=RuntimeError)
        return False

    # Verifies causal_type is a CausalType instance when is_causal
    # Verifies DontCare is not used unless seqlen_q == seqlen_kv
    attention_param_checks(
        query_shape=query_shape,
        key_shape=key_shape,
        value_shape=value_shape,
        is_causal=is_causal,
        causal_type=causal_type,
    )

    if is_causal and causal_type not in [CausalType.TopLeft, CausalType.DontCare]:
        target_fn("SDPA Attention only supports top-left causal masking.", exception=RuntimeError)
        return False

    return True

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Admit the native vLLM expert routing record from a local or served completion."""

from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
import torch


def routed_experts(routed: Any, *, prompt_token_count: int, completion_token_count: int) -> torch.Tensor:
    """The engine's top-k expert ids for every input position of prompt + completion, ``[P+N-1,L,K]``.

    vLLM's ``CompletionOutput.routed_experts`` (``[seq_len, layer, top_k]``) covers the prompt at
    prefill and each sampled token when it is fed back, so a completion of N tokens yields
    P + N - 1 rows: the last sampled token is never an input and has no row. The engine sizes the
    ids by its expert count (uint8 up to 256 experts, uint16 beyond); uint8 is kept and anything
    wider is narrowed to int16, the two dtypes the packer and the MoE adapter accept.

    Raises:
        RuntimeError: routing is missing (the engine was not built to return it), the completion
            is empty, or the row count does not match the sequence.
    """
    if routed is None:
        raise RuntimeError(
            "vLLM returned no routed experts; rl.routing_replay='rollout' needs an engine built with "
            "enable_return_routed_experts=True (build_vllm_rollout(return_routed_experts=True))"
        )
    if completion_token_count == 0:
        raise RuntimeError("vLLM returned an empty completion, which has no routed experts to replay")
    array = np.asarray(routed)  # [P+N-1,L,K]
    expected_rows = prompt_token_count + completion_token_count - 1
    if array.ndim != 3 or array.shape[0] != expected_rows or min(array.shape[1:]) < 1:
        raise RuntimeError(
            f"vLLM returned routed experts of shape {tuple(array.shape)} for a {prompt_token_count}-token "
            f"prompt and a {completion_token_count}-token completion; expected [{expected_rows}, layers, top_k] "
            "(one row per input position, the last sampled token is never fed back)"
        )
    if array.dtype == np.uint8:
        return torch.from_numpy(array.copy())  # [P+N-1,L,K]
    if not np.issubdtype(array.dtype, np.integer) or (array.size and (array.min() < 0 or array.max() >= 2**15)):
        raise RuntimeError(f"vLLM routed experts must be non-negative int16-range ids, got {array.dtype}")
    return torch.from_numpy(array.astype(np.int16))  # [P+N-1,L,K]


def decode_routed_experts(payload: str, *, prompt_token_count: int, completion_token_count: int) -> torch.Tensor:
    """Decode the base64 NPY field returned by vLLM's token endpoint."""
    if not isinstance(payload, str):
        raise ValueError("expected a base64 string for served routed_experts")
    with io.BytesIO(base64.b64decode(payload, validate=True)) as stream:
        array = np.lib.format.read_array(stream, allow_pickle=False)  # [P+N-1,L,K]
        if stream.read(1):
            raise ValueError("unexpected bytes after served routed_experts")
    return routed_experts(array, prompt_token_count=prompt_token_count, completion_token_count=completion_token_count)

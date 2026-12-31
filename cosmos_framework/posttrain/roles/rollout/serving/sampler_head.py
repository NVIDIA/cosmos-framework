# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Carry vLLM's rank-ordered sampler head through the token endpoint for single-turn scoring and Harbor replay."""

from __future__ import annotations

import base64
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from starlette.types import ASGIApp, Receive, Scope, Send

from cosmos_framework.posttrain.roles.rollout.sampler_head import (
    LOGPROB_UPPER_BOUND,
    SamplerHeadProtocolError,
    parse_ranked_rows,
)

if TYPE_CHECKING:
    import torch


def install_ranked_sampler_head(handler: Any, width: int) -> None:
    """Capture the true ranks before vLLM formats its OpenAI response and drops them."""
    original = handler._create_tokens_logprobs

    def ranked(token_ids: Sequence[int], top_logprobs: Any, num_output_top_logprobs: int | None = None) -> Any:
        if not num_output_top_logprobs:
            return original(token_ids, top_logprobs, num_output_top_logprobs)
        if num_output_top_logprobs != width:
            raise SamplerHeadProtocolError(
                f"requested head width {num_output_top_logprobs} differs from engine {width}"
            )
        ids, logprobs, sampled = parse_ranked_rows(top_logprobs, width, sampled_token_ids=token_ids)
        # Keep vLLM's standard selected-token fields. Its flattened top_logprobs omits the native ranks.
        result = original(token_ids, top_logprobs, 0)
        head = {
            "k": width,
            # Bulk FP32 scores preserve masked -inf and avoid T*k JSON scalar conversions on each hop.
            "token_ids": base64.b64encode(np.asarray(ids, dtype="<i4").tobytes()).decode("ascii"),
            "logprobs": base64.b64encode(np.asarray(logprobs, dtype="<f4").tobytes()).decode("ascii"),
            "sampled_logprobs": sampled,
        }
        # ChatCompletionLogProbs is an OpenAIBaseModel with extra fields enabled on the vLLM wire.
        return result.model_copy(update={"sampler_head": head})

    handler._create_tokens_logprobs = ranked


class SamplerHeadMiddleware:
    """Install the recipe's opt-in rank capture on this API worker's token handler."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.width = int(os.environ["POSTTRAIN_SAMPLER_TOP_K"])
        self.installed = False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self.installed and scope["type"] == "http" and scope["path"] == "/inference/v1/generate":
            install_ranked_sampler_head(scope["app"].state.serving_tokens, self.width)
            self.installed = True
        await self.app(scope, receive, send)


def _verified_arrays(
    head: Any, width: int, sampled_tokens: list[int], sampled_logprobs: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Bind the ranked IDs/FP32 scores to the delivered sample, including masked-out head entries."""
    if not isinstance(head, dict) or type(head.get("k")) is not int or head["k"] != width:
        raise SamplerHeadProtocolError(f"served completion requires a sampler head of width {width}")
    if head.get("sampled_logprobs") != sampled_logprobs or len(sampled_tokens) != len(sampled_logprobs):
        raise SamplerHeadProtocolError("served sampler head disagrees with the selected token scores")

    def table(field: str, dtype: str) -> np.ndarray:
        encoded = head.get(field)
        shape = (len(sampled_tokens), width)
        byte_count = shape[0] * shape[1] * np.dtype(dtype).itemsize
        if not isinstance(encoded, str) or len(encoded) != (byte_count + 2) // 3 * 4:
            raise SamplerHeadProtocolError(f"served sampler head {field} does not cover the expected {shape} table")
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) != byte_count:
            raise SamplerHeadProtocolError(f"served sampler head {field} byte count differs from its shape")
        return np.frombuffer(bytearray(raw), dtype=dtype).reshape(shape)

    ids = table("token_ids", "<i4")  # [T,k]
    scores = table("logprobs", "<f4")  # [T,k]
    if (ids < 0).any() or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
        raise SamplerHeadProtocolError("served sampler head requires distinct non-negative int32 token IDs")
    if np.isnan(scores).any() or (scores > LOGPROB_UPPER_BOUND).any():
        raise SamplerHeadProtocolError("served sampler head contains invalid logprobs")
    in_head = ids == np.asarray(sampled_tokens)[:, None]  # [T,k]
    if (in_head & (scores != np.asarray(sampled_logprobs, dtype=np.float32)[:, None])).any():
        raise SamplerHeadProtocolError("served ranked and selected scores disagree on the same token")
    return ids, scores


def served_sampler_head(
    head: Any, width: int, sampled_tokens: list[int], sampled_logprobs: list[float]
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    ids, scores = _verified_arrays(head, width, sampled_tokens, sampled_logprobs)
    return torch.from_numpy(ids), torch.from_numpy(scores)


def append_support(dst: dict, head: Any, width: int, tokens: list[int], logprobs: list[float]) -> None:
    """Require a masked sentinel beyond K finite entries; append every SSE delta in token order."""
    ids, scores = _verified_arrays(head, width, tokens, logprobs)
    finite = np.isfinite(scores)
    if (
        not np.isneginf(scores[:, -1]).all()
        or (scores[:, 1:] > scores[:, :-1]).any()
        or not ((ids == np.asarray(tokens)[:, None]) & finite).any(axis=1).all()
        or not np.allclose(np.exp(scores.astype(np.float64)).sum(axis=1), 1.0, rtol=0, atol=1e-5)
    ):
        raise SamplerHeadProtocolError("incomplete, unnormalized or misaligned sampler support")
    dst["ids"].extend(ids[finite].tolist())
    dst["offsets"].extend((dst["offsets"][-1] + finite.sum(axis=1).cumsum()).tolist())  # [T] row ends

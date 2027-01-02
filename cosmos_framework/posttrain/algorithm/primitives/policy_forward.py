# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Shared policy-forward contract for objectives that score a collated batch.

VLM adapters own modality-specific inputs and device movement behind
``forward_policy_batch``. Decoder-only models retain the legacy ``net(input_ids)``
fallback, but that fallback must never receive side inputs it would silently drop.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from cosmos_framework.posttrain.model.policy_projection import (
    policy_projection_backend,
    warn_dense_projection_fallback,
)
from cosmos_framework.posttrain.model.tiled_projection import ProjectionRequest, ProjectionScores
from cosmos_framework.posttrain.utils.dist import run_rank_converged


def completion_token_logprobs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    selection: torch.Tensor,
    *,
    temperature: float,
    dtype: torch.dtype,
) -> torch.Tensor:  # logits [B,L,V], ids [B,L], selection [B,L-1] -> [N]
    """Differentiable next-token likelihoods on the exact collated completion mask."""
    tempered = logits / temperature  # [B,L,V]
    logp_all = torch.log_softmax(tempered[:, :-1], dim=-1, dtype=dtype)  # [B,L-1,V]
    tok_logp = logp_all.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)  # [B,L-1]
    return tok_logp[selection]  # [N]


def forward_policy(model: Any, net: Any, batch: dict[str, Any]) -> Any:
    """Run a model-ready batch through a VLM capability or the text fallback."""
    capability = getattr(model, "forward_policy_batch", None)
    if callable(capability):
        return capability(batch)
    return net(batch["input_ids"])  # .logits [B,L,V]


def prepare_policy_batch_cpu(model: Any, batch: dict[str, Any]) -> dict[str, Any]:
    """Prepare model-specific positions before transferring packed tensors to the device."""
    preparer = getattr(model, "prepare_policy_batch_cpu", None)
    return preparer(batch) if callable(preparer) else batch


def validate_policy_padding(model: Any, inputs: Mapping[str, Any]) -> None:
    """Run the model's padding-layout check on CPU inputs, before they move to the device.

    PPO's dense policy, critic and frozen-reference forwards call the network without
    ``prepare_policy_capability``, and every PPO role copies its episode to the device first. They
    check here instead, so each role accepts or refuses the same processor mask. A value model
    checks through the policy it wraps (``base_model``).
    """
    owner = getattr(model, "base_model", model)
    check = getattr(owner, "validate_policy_padding", None)
    if callable(check):
        check(inputs.get("attention_mask"))


def prepare_policy_capability(model: Any, batch: dict[str, Any]) -> dict[str, Any]:
    """Validate and prepare a complete batch before any rank enters model forward."""
    capability = getattr(model, "forward_policy_batch", None)
    model_inputs = set(batch) - {"input_ids", "logprob_masks"}
    if not callable(capability) and model_inputs:
        raise TypeError(
            "the policy forward received model-specific inputs without a VLMPolicy capability: "
            f"{sorted(model_inputs)}. Use a model that implements `forward_policy_batch`; the "
            "decoder-only fallback would silently drop multimodal conditioning and train on text alone."
        )
    validator = getattr(model, "validate_policy_batch", None)
    if callable(validator):
        validator(batch)
    preparer = getattr(model, "prepare_policy_batch", None)
    prepared = preparer(batch) if callable(preparer) else batch
    if not isinstance(prepared, dict):
        raise TypeError(f"prepare_policy_batch must return dict[str, Any], got {type(prepared).__name__}")
    return prepared


def policy_logits(
    output: Any,
    input_ids: torch.Tensor | None = None,  # [B,L] or None
    *,
    owner: str = "policy",
) -> torch.Tensor:  # returns [B,L,V]
    """Extract policy logits and optionally validate their batch/token axes."""
    logits = output if isinstance(output, torch.Tensor) else getattr(output, "logits", None)  # [B,L,V]
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"{owner} forward returned no tensor logits: {type(output).__name__}")
    if input_ids is not None and (logits.ndim != 3 or tuple(logits.shape[:2]) != tuple(input_ids.shape)):
        raise ValueError(
            f"{owner} forward must return logits [B,L,V] aligned with input_ids, got "
            f"{tuple(logits.shape)} for input_ids {tuple(input_ids.shape)}"
        )
    return logits


def validate_collated_policy_batch(
    batch: dict[str, Any],
    expected_batch: int,
    *,
    owner: str,
) -> tuple[torch.Tensor, torch.Tensor]:  # returns input_ids [B,L], masks [B,L]
    """Validate the common tensor contract emitted by policy packers."""
    input_ids = batch.get("input_ids")  # [B,L] or None
    masks = batch.get("logprob_masks")  # [B,L] or None
    if not isinstance(input_ids, torch.Tensor) or not isinstance(masks, torch.Tensor):
        raise TypeError(
            f"{owner} policy collation must return tensor input_ids/logprob_masks, got "
            f"{type(input_ids).__name__} and {type(masks).__name__}"
        )
    if input_ids.ndim != 2 or masks.ndim != 2:
        raise ValueError(
            f"{owner} policy collation must return rank-2 input_ids/masks, got "
            f"{tuple(input_ids.shape)} and {tuple(masks.shape)}"
        )
    if tuple(input_ids.shape) != tuple(masks.shape):
        raise ValueError(
            f"{owner} policy collation returned mismatched input_ids/masks shapes "
            f"{tuple(input_ids.shape)} and {tuple(masks.shape)}"
        )
    if input_ids.dtype != torch.long or masks.dtype != torch.bool:
        raise ValueError(
            f"{owner} policy collation must return long input_ids and bool masks, got "
            f"{input_ids.dtype} and {masks.dtype}"
        )
    if input_ids.shape[0] != expected_batch:
        raise ValueError(
            f"{owner} policy collation returned batch size {input_ids.shape[0]} for "
            f"{expected_batch} prepared sequence(s)"
        )
    return input_ids, masks


def tiled_policy_vocab_size(model: Any, *, dense_reason: str | None = None) -> int | None:
    backend = policy_projection_backend(model)
    if backend is None:
        return None
    if dense_reason is not None:
        warn_dense_projection_fallback(backend, dense_reason)
        return None
    capability = getattr(model, "tiled_policy_vocab_size", None)
    if callable(capability):
        return capability()
    warn_dense_projection_fallback(backend, f"{type(model).__name__} has no selected-scoring adapter")
    return None


def completion_projection_request(
    input_ids: torch.Tensor,
    selection: torch.Tensor,
    *,
    temperature: float = 1.0,
    support: torch.Tensor | None = None,
    other: bool = False,
    native_output: bool = False,
    diagnostic: bool = False,
    unit_temperature_diagnostic: bool = False,
    clipped_grpo: bool = False,
) -> ProjectionRequest:
    """Maintain the dense helper's row-major predicting-mask order."""
    targets = input_ids[:, 1:][selection].unsqueeze(-1)
    ids = targets if support is None else torch.cat((targets, support), dim=-1)
    return ProjectionRequest(
        selection.nonzero(),
        ids,
        temperature=temperature,
        other_start=1 if other else None,
        native_output=native_output,
        diagnostic=diagnostic,
        unit_temperature_diagnostic=unit_temperature_diagnostic,
        clipped_grpo=clipped_grpo,
    )


def project_policy(model: Any, batch: dict[str, Any], *requests: ProjectionRequest) -> tuple[ProjectionScores, ...]:
    """Converge ID and position validation before the sharded backbone forward."""
    vocab_size = tiled_policy_vocab_size(model)

    def validate() -> None:
        if vocab_size is None:
            raise RuntimeError("the policy does not expose a tiled projection")
        if batch.get("labels") is not None:
            raise ValueError("tiled policy projection takes evaluation inputs without labels")
        inputs = batch["input_ids"]
        for request in requests:
            positions, ids = request.positions, request.ids
            if positions.dtype != torch.long or positions.ndim != 2 or positions.shape[1] != 2:
                raise ValueError("policy projection positions must be [N,2] long indices")
            if ids.dtype != torch.long or ids.ndim != 2 or ids.shape[0] != positions.shape[0]:
                raise ValueError("policy projection IDs must be [N,K] long indices")
            if positions.device != inputs.device or ids.device != inputs.device:
                raise ValueError("policy projection indices and inputs must be on the same device")
            shape = positions.new_tensor(inputs.shape)
            if bool(((positions < 0) | (positions >= shape)).any()):
                raise ValueError("policy projection position is outside input_ids")
            if request.unit_temperature_diagnostic and (ids.shape[1] == 0 or bool((ids[:, 0] < 0).any())):
                raise ValueError("unit-temperature policy diagnostics require a valid selected action column")
            required = ids if request.other_start is None else ids[:, : request.other_start]
            if bool(((ids < -1) | (ids >= vocab_size)).any()) or bool((required < 0).any()):
                raise ValueError("policy projection token ID is outside the model vocabulary")

    run_rank_converged(validate, "tiled policy projection preflight")
    return run_rank_converged(
        lambda: model.forward_policy_projection(batch, requests),
        "tiled policy projection forward",
    )


def row_projection_request(
    positions: torch.Tensor,
    targets: torch.Tensor,
    *,
    temperature: float = 1.0,
    entropy: bool = False,
    support: torch.Tensor | None = None,
    fp32_logits: bool = False,
) -> ProjectionRequest:
    """Score one recorded row at already aligned predicting positions."""
    ids = targets[:, None]
    if support is not None:
        ids = torch.cat((ids, support), dim=-1)
    return ProjectionRequest(
        torch.stack((torch.zeros_like(positions), positions), dim=-1),
        ids,
        temperature=temperature,
        entropy=entropy,
        other_start=1 if support is not None else None,
        native_temperature=False,
        fp32_logits=fp32_logits,
    )

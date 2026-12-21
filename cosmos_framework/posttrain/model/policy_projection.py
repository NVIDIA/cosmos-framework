# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Opt-in alternate Qwen forward that keeps the gathered LM head inside its FSDP root."""

from __future__ import annotations

import os
import warnings
from dataclasses import replace
from functools import lru_cache
from types import MethodType
from typing import Any

import torch
from torch import nn
from torch.distributed.fsdp import register_fsdp_forward_method

from cosmos_framework.posttrain.model.tiled_projection import (
    ProjectionBackend,
    ProjectionRequest,
    ProjectionScores,
    tiled_projection,
)
from cosmos_framework.posttrain.utils.dist import rank_identical, run_rank_converged

_ROOT_METHOD = "_posttrain_tiled_projection"
_MODEL_TYPES = frozenset({"qwen3", "qwen3_moe", "qwen3_5", "qwen3_5_moe", "qwen3_vl", "qwen3_vl_moe"})


def resolve_policy_projection(setting: str | None = None) -> ProjectionBackend | None:
    if setting is not None and setting not in ("dense", "tiled", "fused"):
        raise ValueError(f"Invalid policy_projection_backend={setting!r}. Expected dense, tiled, or fused")
    value = os.environ.get("POSTTRAIN_POLICY_PROJECTION") if setting is None else setting
    if value in (None, "", "dense"):
        return None
    if value == "tiled":
        return "tiled"
    if value == "fused":
        return "fused"
    raise ValueError(f"Invalid POSTTRAIN_POLICY_PROJECTION={value!r}. Expected unset, empty, dense, tiled, or fused")


def policy_projection_backend(model: Any = None) -> ProjectionBackend | None:
    root = getattr(model, "net", model)
    return resolve_policy_projection(getattr(root, "_posttrain_projection_backend", None))


def bind_policy_projection(model: Any) -> ProjectionBackend | None:
    """Freeze the agreed learner backend before any scoring or checkpoint restore."""
    backend = run_rank_converged(lambda: policy_projection_backend(model), "policy projection backend")
    rank_identical(
        backend or "dense", "policy projection backend (policy_projection_backend / POSTTRAIN_POLICY_PROJECTION)"
    )
    root = getattr(model, "net", model)
    if isinstance(root, nn.Module):
        root._posttrain_projection_backend = backend or "dense"
    return backend


def validate_projection_parallelism(
    parallel_dims: Any | None, model: Any = None, *, setting: str | None = None
) -> None:
    def resolve() -> ProjectionBackend | None:
        return resolve_policy_projection(setting) if model is None else policy_projection_backend(model)

    if parallel_dims is None:
        backend = resolve()
    else:
        backend = run_rank_converged(resolve, "policy projection setup")
        rank_identical(
            backend or "dense", "policy projection backend (policy_projection_backend / POSTTRAIN_POLICY_PROJECTION)"
        )
    cp = getattr(parallel_dims, "cp", 1)
    if backend is not None and cp > 1:
        raise NotImplementedError(
            f"POSTTRAIN_POLICY_PROJECTION={backend} cannot score context-parallel sequences (cp={cp}). "
            "use dense or set cp=1"
        )


@lru_cache(maxsize=32)
def warn_dense_projection_fallback(backend: ProjectionBackend, reason: str) -> None:
    warnings.warn(f"POSTTRAIN_POLICY_PROJECTION={backend} uses dense scoring: {reason}", stacklevel=2)


def projection_vocab_size(root: nn.Module) -> int | None:
    """Distinguish an architectural dense fallback from incompatible Qwen head instrumentation."""
    backend = policy_projection_backend(root)
    if backend is None:
        return None
    # Landed framework apply_cp records the process group on the native root.
    if getattr(root, "_cosmos_cp_group", None) is not None:
        raise NotImplementedError(
            f"POSTTRAIN_POLICY_PROJECTION={backend} cannot score a context-parallel policy. Use dense or set cp=1"
        )
    model_type = getattr(getattr(root, "config", None), "model_type", None)
    if model_type not in _MODEL_TYPES:
        warn_dense_projection_fallback(backend, f"model type {model_type or type(root).__name__} has no Qwen provider")
        return None
    head = getattr(root, "lm_head", None)
    if (
        not isinstance(getattr(root, "model", None), nn.Module)
        or type(head) is not nn.Linear
        or head.bias is not None
        or head._forward_hooks
        or head._forward_pre_hooks
    ):
        raise NotImplementedError(
            f"POSTTRAIN_POLICY_PROJECTION={backend} needs a Qwen backbone and a plain bias-free lm_head "
            "without forward hooks. Use dense for custom heads or hooks"
        )
    return head.out_features


def _root_scores(
    self: Any, requests: tuple[ProjectionRequest, ...], **inputs: Any
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...]:
    # The wrapper's usual recipe-specific backbone is already patched for media,
    # packed attention and/or routing replay. Use that exact module.
    hidden = self.model(**inputs)[0]  # [B,L,H]
    if hidden.ndim != 3 or hidden.shape[:2] != inputs["input_ids"].shape:
        raise NotImplementedError("tiled policy projection requires the original batch and sequence axes")
    backend = policy_projection_backend(self)
    assert backend is not None
    scores = []
    for request in requests:
        if request.clipped_grpo:
            request = replace(request, token_tile=2048)
        rows, tokens = request.positions.unbind(dim=1)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not request.diagnostic):
            result = tiled_projection(hidden[rows, tokens], self.lm_head.weight, request, backend=backend)
        # FSDP traverses tensors in the return value to attach pre-backward hooks.
        scores.append((result.selected, result.entropy, result.other, result.unit_selected))
    return tuple(scores)


def forward_projection(
    root: nn.Module, batch: dict[str, Any], requests: tuple[ProjectionRequest, ...]
) -> tuple[ProjectionScores, ...]:
    if projection_vocab_size(root) is None:
        raise RuntimeError("No selected policy projection is enabled for this model")
    if not hasattr(root, _ROOT_METHOD):
        setattr(root, _ROOT_METHOD, MethodType(_root_scores, root))
        register_fsdp_forward_method(root, _ROOT_METHOD)
    inputs = {key: value for key, value in batch.items() if key not in {"logits_to_keep", "logprob_masks", "labels"}}
    inputs["use_cache"] = False
    raw = getattr(root, _ROOT_METHOD)(requests, **inputs)
    return tuple(ProjectionScores(*result) for result in raw)

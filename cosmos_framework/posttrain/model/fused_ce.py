# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Fused cross entropy for HF dense and MoE Qwen3.5 policies, without [B,L,V] logits.

:func:`enable_fused_ce` adds two methods to a set-up ``HFModel``'s root. ``fused_row_ce`` runs the
native backbone (the ordered-vision ``qwen3_5.py`` forward) and projects only supervised hidden states
through cosmos_framework's chunked CE, which recomputes each logits tile in backward and accumulates the
head gradient in FP32; the existing SFT entry's objective owns the weighting of its per-row sums.
``fused_weighted_ce`` runs the same backbone and hands the hidden states to cosmos_framework's fused
weighted CE, which owns weighting, statistics and the Reasoner executor's distributed reduction; the
framework SFT entry's model adapter returns its result in place of logits. Both are registered as FSDP2
forward methods, so they read the gathered ``lm_head`` weight; the root's ordinary ``forward`` is
unchanged. The instance also receives ``forward_row_ce`` (``model/protocol.py::FusedCrossEntropyPolicy``)
and ``forward_weighted_ce``. No module, parameter or state-dict key is added.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from types import MethodType
from typing import Any

import torch
from torch import nn
from torch.distributed.fsdp import register_fsdp_forward_method
from torch.distributed.tensor import DTensor

from cosmos_framework.model.reasoner.fused_ce import FusedWeightedCEOutput
from cosmos_framework.model.reasoner.qwen35_caption.chunked_weighted_ce import (
    chunked_conversation_ce,
)
from cosmos_framework.model.reasoner.qwen35_caption.losses import fused_weighted_cross_entropy_loss
from cosmos_framework.posttrain.model.hf import HFModel

IGNORE_INDEX = -100
ROOT_METHOD = "fused_row_ce"
WEIGHTED_ROOT_METHOD = "fused_weighted_ce"
SUPPORTED_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_moe"})


def require_fused_ce_runtime() -> str:
    """Return the Liger version used on CUDA; refuse a CUDA host without it rather than fall back."""
    if not torch.cuda.is_available():
        return "none (CPU reference path)"
    try:
        import liger_kernel.ops.cross_entropy  # noqa: F401
        import triton  # noqa: F401

        return version("liger-kernel")
    except (ImportError, PackageNotFoundError) as error:
        raise RuntimeError(
            "fused CE on CUDA requires liger-kernel and triton in the training image "
            "(qualified: cosmos-framework_v12.0.0_posttrain_core_fla_liger080_cc1d170.sqsh)"
        ) from error


def row_ce(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, *, chunk_size: int
) -> torch.Tensor:  # [B,L,H], [V,H], [B,L-1] -> [B]
    """Unnormalized per-row CE sums of the causal next-token projection."""
    if isinstance(weight, DTensor):
        raise RuntimeError("fused CE must run inside the FSDP root, with its gathered lm_head weight")
    if hidden.ndim != 3 or targets.ndim != 2 or tuple(targets.shape) != (hidden.shape[0], hidden.shape[1] - 1):
        raise ValueError(f"fused CE needs hidden [B,L,H] and targets [B,L-1], got {hidden.shape}, {targets.shape}")
    segments = [(hidden[row, :-1], targets[row]) for row in range(hidden.shape[0])]
    return chunked_conversation_ce(segments, weight, ignore_index=IGNORE_INDEX, chunk_size=chunk_size)


def _root_row_ce(
    self: nn.Module, targets: torch.Tensor, chunk_size: int, **kwargs: Any
) -> torch.Tensor:  # targets [B,L-1] -> [B]
    """The HF root's fused branch: native backbone hidden states, then the chunked head projection and CE."""
    if kwargs.get("labels") is not None:
        raise ValueError("fused CE takes keyword model inputs and no labels")
    kwargs["use_cache"] = False
    hidden = self.model(**kwargs).last_hidden_state  # [B,L,H]
    return row_ce(hidden, self.lm_head.weight, targets, chunk_size=chunk_size)  # [B]


def _root_weighted_ce(
    self: nn.Module, labels: torch.Tensor, exponent: float, chunk_size: int, **kwargs: Any
) -> FusedWeightedCEOutput:  # labels [B,L] -> (loss, LossStatistics)
    """The HF root's framework branch: native hidden states, then cosmos_framework's fused weighted CE.

    ``labels`` are the unshifted ``[B,L]`` targets the Reasoner executor hands a fused-loss model; the
    framework loss shifts them, weights each row by ``n^-exponent`` and normalizes over the world, so the
    returned statistics mean exactly what its logits path (``weighted_cross_entropy_loss``) reports.
    """
    if kwargs.get("labels") is not None:
        raise ValueError("fused weighted CE takes the labels positionally and no labels keyword")
    kwargs["use_cache"] = False
    hidden = self.model(**kwargs).last_hidden_state  # [B,L,H]
    loss, stats = fused_weighted_cross_entropy_loss(
        hidden, labels, self.lm_head.weight, exponent=exponent, backend="chunked", chunk_size=chunk_size
    )
    return FusedWeightedCEOutput(loss, stats)


def _install_root_methods(root: nn.Module) -> None:
    """Bind both fused branches on one HF root instance and let FSDP2 unshard the root around them."""
    model_type = getattr(root.config, "model_type", None)
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise NotImplementedError(
            f"fused CE supports HF model types {sorted(SUPPORTED_MODEL_TYPES)}, not {model_type!r}"
        )
    head = getattr(root, "lm_head", None)
    if not isinstance(head, nn.Linear) or head.bias is not None:
        raise NotImplementedError("fused CE needs a bias-free nn.Linear lm_head")
    if hasattr(root, ROOT_METHOD) or hasattr(root, WEIGHTED_ROOT_METHOD):
        raise RuntimeError("fused CE is already installed")
    for name, function in ((ROOT_METHOD, _root_row_ce), (WEIGHTED_ROOT_METHOD, _root_weighted_ce)):
        setattr(root, name, MethodType(function, root))
        # No-op without FSDP; otherwise the root's pre/post-forward (unshard, reshard, backward hooks) wrap the call.
        register_fsdp_forward_method(root, name)


def _forward_row_ce(
    self: HFModel, batch: dict[str, Any], targets: torch.Tensor, *, chunk_size: int
) -> torch.Tensor:  # targets [B,L-1] -> [B]
    """Per-row CE sums through the root's fused method, under the policy's compute context."""
    filtered = {k: v for k, v in batch.items() if k not in self._COLLATE_NON_MODEL_KEYS}
    with self.compute_ctx:
        return getattr(self.model, ROOT_METHOD)(targets, chunk_size, **filtered)


def _forward_weighted_ce(
    self: HFModel, batch: dict[str, Any], labels: torch.Tensor, *, exponent: float, chunk_size: int
) -> FusedWeightedCEOutput:  # labels [B,L] -> (loss, LossStatistics)
    """The framework's fused weighted CE through the root's fused method, under the policy's compute context."""
    filtered = {k: v for k, v in batch.items() if k not in self._COLLATE_NON_MODEL_KEYS}
    with self.compute_ctx:
        return getattr(self.model, WEIGHTED_ROOT_METHOD)(labels, exponent, chunk_size, **filtered)


def enable_fused_ce(model: Any) -> None:
    """Give a set-up HF Qwen3.5 policy the ``FusedCrossEntropyPolicy`` capability and ``forward_weighted_ce``.

    Both SFT entries call this for ``rl.ce_backend='fused'``, after :func:`require_fused_ce_runtime`;
    other policies are refused.
    """
    if not isinstance(model, HFModel):
        raise TypeError(f"fused CE requires model_backend='hf', got {type(model).__qualname__}")
    _install_root_methods(model.model)
    model.forward_row_ce = MethodType(_forward_row_ce, model)
    model.forward_weighted_ce = MethodType(_forward_weighted_ce, model)

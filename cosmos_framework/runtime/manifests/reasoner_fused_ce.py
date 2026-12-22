# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Construction-time installation of the shared fused weighted CE forward.

`build_hf_model` calls `configure_fused_weighted_ce` while it constructs the
reasoner model; the shared types and the native packing helper stay in the
model-accessible owner `cosmos_framework.model.reasoner.fused_ce` (OWNERSHIP_MAP M-1.53).
"""

from functools import wraps
from types import MethodType
from typing import Any

from torch import nn

from cosmos_framework.model.reasoner.fused_ce import FusedWeightedCEModelSpec, FusedWeightedCEOutput
from cosmos_framework.model.reasoner.qwen35_caption.losses import fused_weighted_cross_entropy_loss
from cosmos_framework.runtime.logging import log


def configure_fused_weighted_ce(
    model: nn.Module,
    spec: FusedWeightedCEModelSpec,
    *,
    exponent: float,
    recompute: bool = False,
    accumulate_head_grad_fp32: bool = False,
    backend: str = "chunked",
    chunk_size: int = 4096,
    local_microbatch_mean: bool = False,
) -> None:
    """Bind the shared training loss before activation checkpointing and FSDP.

    Native bindings retain input preparation and multimodal dependencies.
    Shared CP supplies already-shifted local labels and global packed boundaries.
    At CP1, the loss shifts ordinary labels and scores explicit next-token targets as supplied.
    """
    if getattr(model, "_cosmos_fused_weighted_ce", False):
        raise ValueError("Fused weighted CE is already configured")
    if not 0.0 <= exponent <= 1.0:
        raise ValueError("Weighted CE exponent must be in [0,1]")
    if backend not in {"segmented", "chunked"}:
        raise ValueError(f"Unknown fused weighted CE backend: {backend}")
    if chunk_size < 1:
        raise ValueError("fused_weighted_ce_chunk_size must be positive")
    original_forward = model.forward

    @wraps(original_forward.__func__)
    def forward(self: nn.Module, *args: Any, **kwargs: Any) -> FusedWeightedCEOutput:
        labels = kwargs.pop("labels", None)
        labels_are_next_token_targets = kwargs.pop("labels_are_next_token_targets", False)
        if labels is None:
            raise ValueError("Fused weighted CE training requires labels")
        kwargs.pop("logits_to_keep", None)
        kwargs["use_cache"] = False
        kwargs["return_dict"] = True
        hidden = spec.forward_hidden(*args, **kwargs)
        boundaries = kwargs.get("cu_seq_lens_q")
        loss, stats = fused_weighted_cross_entropy_loss(
            hidden,
            labels,
            spec.head_weight(),
            exponent=exponent,
            labels_are_next_token_targets=labels_are_next_token_targets,
            local_microbatch_mean=self.training and local_microbatch_mean,
            context_parallel_group=getattr(self, "_cosmos_cp_group", None),
            cu_seq_lens=boundaries,
            recompute=recompute,
            accumulate_head_grad_fp32=accumulate_head_grad_fp32 and boundaries is not None,
            backend=backend,
            chunk_size=chunk_size,
        )
        return FusedWeightedCEOutput(loss, stats)

    model.forward = MethodType(forward, model)
    setattr(model, "_cosmos_fused_weighted_ce", True)
    if backend == "chunked":
        log.info(
            f"Fused weighted CE: backend=chunked chunk_size={chunk_size}; loss-only forward, "
            "logit recomputation in backward and one FP32 head accumulator. "
            "The segmented-only recompute/head-accumulation options do not change this path."
        )
    else:
        log.info(
            f"Fused weighted CE: backend=segmented recompute={recompute} "
            f"packed_head_accumulation_fp32={accumulate_head_grad_fp32}"
        )

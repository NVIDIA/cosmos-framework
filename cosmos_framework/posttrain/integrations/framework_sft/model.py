# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Policy capabilities projected into the Reasoner logits/routing interface."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from cosmos_framework.model.common.load_balancing_stats import LBLMetadata
from cosmos_framework.model.reasoner.fused_ce import FusedWeightedCEOutput
from cosmos_framework.posttrain.algorithm.primitives.policy_forward import policy_logits, prepare_policy_capability
from cosmos_framework.posttrain.model.protocol import LoadBalancingPolicy
from cosmos_framework.posttrain.utils.dist import run_rank_converged


class ReasonerModelAdapter(nn.Module):
    """One registered policy owner; no nested trainer or objective.

    With ``fused_ce_chunk_size`` set the adapter is a fused-loss model: the forward receives the labels from
    the pipeline and returns the framework's :class:`FusedWeightedCEOutput` computed inside the FSDP root
    (``model/fused_ce.py::enable_fused_ce``), so no ``[B,L,V]`` logits exist; otherwise it returns logits.
    """

    policy: Any
    model: nn.Module
    collect_routing: bool
    fused_ce_chunk_size: int | None
    ce_exponent: float

    def __init__(
        self,
        policy: Any,
        *,
        collect_routing: bool,
        fused_ce_chunk_size: int | None = None,
        ce_exponent: float = 0.0,
    ) -> None:
        super().__init__()
        if not callable(getattr(policy, "forward_policy_batch", None)):
            raise TypeError("Reasoner SFT requires the collated policy-forward capability")
        if collect_routing and not isinstance(policy, LoadBalancingPolicy):
            raise TypeError("MoE auxiliary loss requires the policy's load-balancing capability")
        if fused_ce_chunk_size is not None:
            if type(fused_ce_chunk_size) is not int or fused_ce_chunk_size < 1:
                raise ValueError(f"fused_ce_chunk_size={fused_ce_chunk_size!r} must be an integer >= 1")
            if collect_routing:
                raise TypeError("fused CE supports dense models only; it cannot collect MoE routing metadata")
            if not callable(getattr(policy, "forward_weighted_ce", None)):
                raise TypeError(
                    "Reasoner SFT fused CE requires a policy with forward_weighted_ce "
                    "(model/fused_ce.py::enable_fused_ce on an HF dense Qwen3.5 policy)"
                )
        network = getattr(policy, "net", None)
        if not isinstance(network, nn.Module):
            raise TypeError("A policy must expose its parameter-owning net module")
        self.model = network
        object.__setattr__(self, "policy", policy)
        self.collect_routing = collect_routing
        self.fused_ce_chunk_size = fused_ce_chunk_size
        self.ce_exponent = float(ce_exponent)

    def forward(self, **batch: Any) -> torch.Tensor | FusedWeightedCEOutput:
        batch.pop("_probe_step", None)
        batch.pop("_probe_tag", None)
        labels = batch.pop("labels", None)
        if self.fused_ce_chunk_size is None and labels is not None:
            raise ValueError("The logits adapter received labels; only the fused adapter computes the loss")
        if self.fused_ce_chunk_size is not None and labels is None:
            raise ValueError("The fused adapter requires the pipeline to pass labels (policy.enable_fused_weighted_ce)")
        prepared = run_rank_converged(
            lambda: prepare_policy_capability(self.policy, batch), "Reasoner SFT model batch preparation"
        )
        if self.fused_ce_chunk_size is not None:
            return self.policy.forward_weighted_ce(
                prepared,
                labels.to(prepared["input_ids"].device),
                exponent=self.ce_exponent,
                chunk_size=self.fused_ce_chunk_size,
            )
        if self.collect_routing:
            self.policy.begin_lbl_collection()
        return policy_logits(self.policy.forward_policy_batch(prepared), prepared["input_ids"])

    def routing_metadata(self) -> LBLMetadata | None:
        if not self.collect_routing:
            return None
        layers = self.policy.collect_lbl_metadata()
        if not layers:
            raise RuntimeError("MoE forward produced no routing metadata")
        return LBLMetadata(
            num_tokens_per_expert=torch.stack([layer.num_tokens_per_expert.reshape(-1) for layer in layers]),
            num_tokens=torch.stack([layer.num_tokens.reshape(1) for layer in layers]),
            mean_router_prob_per_expert=torch.stack(
                [layer.mean_router_prob_per_expert.reshape(-1) for layer in layers]
            ),
            top_k=torch.stack([layer.top_k.reshape(1) for layer in layers]),
        )

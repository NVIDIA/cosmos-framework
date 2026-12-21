# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""HF Qwen3.5-MoE policy (Qwen3.5-35B-A3B, Qwen3.6-35B-A3B): the routing-replay capability.

`Qwen35MoePolicy` is the `HFModel` of a ``qwen3_5_moe`` checkpoint plus ``ForwardReplayPolicy``
(`model/protocol.py`): it pins the per-token top-k expert selection of every Transformers sparse block to
the routing the policy batch carries under ``FORWARD_REPLAY_BATCH_KEY`` (`schema/routing.py`).

Transformers' ``Qwen3_5MoeTopKRouter`` takes an fp32 softmax over all experts, keeps the top-k and
renormalizes them over the top-k. The bound router forward changes only the selection: with a pin staged it
gathers this forward's softmax probabilities at the pinned experts and renormalizes them over the pinned set
the same way, so the router keeps receiving gradients and only the dispatch is replayed (Rollout Routing
Replay, Ma et al., arXiv 2510.11370, section 4.1). A pin equal to the natural top-k therefore reproduces the
upstream outputs exactly. Without a pin the upstream forward runs unchanged.
"""

from __future__ import annotations

from types import MethodType
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cosmos_framework.posttrain.model.hf import HFModel
from cosmos_framework.posttrain.schema.routing import FORWARD_REPLAY_BATCH_KEY


def _routers(net: nn.Module) -> list[nn.Module]:
    """The sparse blocks' routers in module order (one per routed decoder layer)."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTopKRouter

    return [module for module in net.modules() if isinstance(module, Qwen3_5MoeTopKRouter)]


def pinned_router_forward(
    router: nn.Module, hidden_states: torch.Tensor, *, natural_forward: Any
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The routing-replay router forward: the staged pin, if any, decides the selection.

    Returns ``(router_logits [N,E], weights [N,K], indices [N,K])`` like upstream. Pinned experts can hold no
    softmax mass in this forward (an fp32 underflow), so the renormalizing sum is clamped away from zero: the
    row then dispatches with zero weights instead of producing NaN.
    """
    pinned = getattr(router, "_posttrain_routing_replay_indices", None)  # [N,K] | None
    if pinned is None:
        return natural_forward(hidden_states)
    hidden_states = hidden_states.reshape(-1, router.hidden_dim)  # [N,H]
    if pinned.shape != (hidden_states.shape[0], router.top_k):
        raise ValueError(
            f"the staged routing pin has shape {tuple(pinned.shape)} but this forward routes "
            f"{hidden_states.shape[0]} tokens at top_k={router.top_k}; the replayed routing does not describe it"
        )
    router_logits = F.linear(hidden_states, router.weight)  # [N,E]
    router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)  # [N,E]
    indices = pinned.to(device=router_logits.device, dtype=torch.long)  # [N,K]
    weights = router_probs.gather(1, indices)  # [N,K]
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)  # [N,K]
    return router_logits, weights.to(router_logits.dtype), indices


def install_routing_replay(net: nn.Module) -> int:
    """Bind `pinned_router_forward` on every router instance (no class swap: state-dict names and
    ``type(module)`` are unchanged); returns the number of routers. Runs before FSDP wrapping."""
    routers = _routers(net)
    for router in routers:
        if getattr(router, "_posttrain_routing_replay", False):
            continue
        natural = router.forward

        def forward(self: nn.Module, hidden_states: torch.Tensor, _natural: Any = natural) -> Any:
            return pinned_router_forward(self, hidden_states, natural_forward=_natural)

        router.forward = MethodType(forward, router)
        router._posttrain_routing_replay = True
        router._posttrain_routing_replay_indices = None
    return len(routers)


class Qwen35MoePolicy(HFModel):
    """`HFModel` of a ``qwen3_5_moe`` checkpoint that owns ``ForwardReplayPolicy``.

    ``prepare_policy_batch`` is the only writer of the pin (the protocol's single-writer rule): every
    prepared batch restages it, to the routing the batch carries or to ``None``, so a pin never outlives the
    forwards of its batch, including the activation-checkpoint recompute inside its backward.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.hf_config.model_type != "qwen3_5_moe":
            raise ValueError(f"Qwen35MoePolicy needs a qwen3_5_moe checkpoint, got {self.hf_config.model_type!r}")
        if install_routing_replay(self.model) == 0:
            raise ValueError("the qwen3_5_moe model holds no Qwen3_5MoeTopKRouter")
        self._replay_pinned = False
        self._replay_pinned_extent = (0, 0)

    def _geometry(self) -> tuple[list[nn.Module], int, int]:
        routers = _routers(self.model)
        geometries = {(int(router.top_k), int(router.num_experts)) for router in routers}
        if len(geometries) != 1:
            raise ValueError(f"Qwen3.5-MoE routers disagree on (top_k, num_experts): {sorted(geometries)}")
        ((top_k, num_experts),) = geometries
        return routers, top_k, num_experts

    def prepare_policy_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """`HFModel.prepare_policy_batch`, then stage the routing the batch carries as every router's pin.

        Raises:
            ValueError: the routing does not describe this model (router count, top-k, expert ids outside
                ``[0, num_experts)``, an expert repeated within a row) or this batch (``B*T`` token rows), or is
                not an integer tensor. Every check runs before any router is touched.
        """
        batch = dict(batch)
        routing = batch.pop(FORWARD_REPLAY_BATCH_KEY, None)  # [B,T,L,K] | None
        prepared = super().prepare_policy_batch(batch)
        routers, top_k, num_experts = self._geometry()
        rows = int(prepared["input_ids"].numel())
        pins = None if routing is None else self._validated(routing, rows, len(routers), top_k, num_experts)
        for layer, router in enumerate(routers):
            router._posttrain_routing_replay_indices = None if pins is None else pins[:, layer, :]  # [N,K]
        self._replay_pinned = pins is not None
        self._replay_pinned_extent = (rows, len(routers)) if pins is not None else (0, 0)
        return prepared

    def _validated(self, routing: Any, rows: int, layers: int, top_k: int, num_experts: int) -> torch.Tensor:
        if not isinstance(routing, torch.Tensor) or routing.is_floating_point() or routing.dtype == torch.bool:
            raise ValueError(f"{FORWARD_REPLAY_BATCH_KEY} must be an integer tensor of expert ids, got {routing!r}")
        if routing.ndim != 4 or (routing.shape[0] * routing.shape[1], routing.shape[2], routing.shape[3]) != (
            rows,
            layers,
            top_k,
        ):
            raise ValueError(
                f"{FORWARD_REPLAY_BATCH_KEY} has shape {tuple(routing.shape)} but this batch routes {rows} tokens "
                f"through {layers} sparse blocks at top_k={top_k} ([B,T,blocks,top_k])"
            )
        flat = routing.reshape(rows, layers, top_k)  # [N,L,K]
        if flat.numel():
            lowest, highest = int(flat.min()), int(flat.max())
            if lowest < 0 or highest >= num_experts:
                raise ValueError(
                    f"{FORWARD_REPLAY_BATCH_KEY} holds expert ids {lowest}..{highest}; this model has {num_experts}"
                )
            ordered = flat.sort(dim=-1).values  # [N,L,K]
            if bool((ordered[..., 1:] == ordered[..., :-1]).any()):
                raise ValueError(f"{FORWARD_REPLAY_BATCH_KEY} repeats an expert within a top-{top_k} row")
        device = next(self.net.parameters()).device
        return flat.to(device)  # [N,L,K]

    # ---------------------------------------------------------------- ForwardReplayPolicy

    def replay_pinned(self) -> bool:
        return self._replay_pinned

    def replay_pinned_extent(self) -> tuple[int, int]:
        return self._replay_pinned_extent

    def replay_identity(self) -> dict[str, Any]:
        routers, top_k, num_experts = self._geometry()
        return {"kind": "qwen3_5_moe_top_k_experts", "blocks": len(routers), "top_k": top_k, "num_experts": num_experts}

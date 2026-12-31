# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""BF16 CuTe MoK: fused expert-parallel dispatch, SwiGLU experts and combine.

The public cuDNN forward/backward operators have no autograd wrapper. Keep their
per-call tensors in save_for_backward so non-reentrant activation checkpointing
can discard and regenerate them. Plans alone are shared across sequential layers;
never retain an FSDP parameter or per-forward activation in that cache.
"""

import importlib
import math
from dataclasses import fields
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.distributed.device_mesh import DeviceMesh
from torch.utils._python_dispatch import _disable_current_modes

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native import NativeMoEExperts
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.parallelism.strategies import ep_backends

# Public cuDNN state types are deliberately opaque here; importing cuDNN is opt-in.
_PLANS: dict[tuple[Any, ...], tuple[Any, Any, Any, dist.ProcessGroup]] = {}


def close_cudnn_mok() -> None:
    """Release symmetric allocations collectively before their process groups disappear."""
    if not _PLANS:
        return
    torch.cuda.synchronize()
    groups = {entry[3].group_name: entry[3] for entry in _PLANS.values()}
    for group in groups.values():
        dist.barrier(group=group)
    _PLANS.clear()


def _plan(
    group: dist.ProcessGroup,
    device: torch.device,
    tokens: int,
    hidden: int,
    intermediate: int,
    experts: int,
    topk: int,
    num_sms: int,
) -> tuple[Any, Any, Any]:
    key = (group.group_name, device, tokens, hidden, intermediate, experts, topk, num_sms)
    if key not in _PLANS:
        try:
            api = importlib.import_module("cudnn.moe_ep.cutemok")
        except ImportError as error:
            raise RuntimeError("cudnn_mok requires cuDNN frontend 1.34.0; use cosmos-framework_v12.0.3") from error
        # The library's default (0.5) does not cover worst-case routing. Cover every
        # rank routing every token here, plus each local expert's 256-row padding.
        capacity = 1.0 + experts * 256 / (tokens * topk * group.size())
        config = api.CuteMoKConfig(
            schedule_capacity_multiplier=capacity,
            # The gather chunk must divide each rank's int32 route buffer. A
            # 256-aligned budget with odd top-k can need 1024 instead of 2048.
            all_gather_top_experts_chunk_bytes=math.gcd(2048, tokens * topk * 4),
            fwd_num_comm_sms=num_sms,
            bwd_num_comm_sms=num_sms,
            bwd_recompute_num_comm_sms=num_sms,
        )
        with _disable_current_modes():
            plan = api.cutemok_prepare(
                config,
                group,
                device=device,
                max_tokens_per_rank=tokens,
                hidden_size=hidden,
                intermediate_size=intermediate,
                num_local_experts=experts,
                topk=topk,
                has_shared=False,
                backward=True,
                routed_precision="bf16",
            )
        _PLANS[key] = (api, plan, config, group)
        distributed.register_pre_destroy_hook(close_cudnn_mok)
    api, plan, config, _ = _PLANS[key]
    return api, plan, config


def _pack_state(states: tuple[Any, ...]) -> tuple[list[torch.Tensor], list[tuple[Any, list[tuple[str, int | None]]]]]:
    """Flatten the BF16 schedule/context without importing cuDNN's private classes.

    BF16 routed-only state fields are tensors or None. Reconstruct with the
    returned object's type; saving tensors on ctx directly would bypass AC.
    """
    tensors: list[torch.Tensor] = []
    specs: list[tuple[Any, list[tuple[str, int | None]]]] = []
    for state in states:
        slots: list[tuple[str, int | None]] = []
        for field in fields(state):
            value = getattr(state, field.name)
            if value is not None and not isinstance(value, torch.Tensor):
                raise TypeError(f"Unexpected CuTe MoK BF16 state field {field.name}: {type(value)}")
            slots.append((field.name, None if value is None else len(tensors)))
            if value is not None:
                tensors.append(value)
        specs.append((type(state), slots))
    return tensors, specs


class _MoK(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,  # [T,H]
        scores: torch.Tensor,  # [T,K] fp32
        ids: torch.Tensor,  # [T,K] int32
        gate_up: torch.Tensor,  # [E_local,2I,H]
        down: torch.Tensor,  # [E_local,H,I]
        api: Any,
        plan: Any,
        config: Any,
    ) -> torch.Tensor:  # [T,H]
        # Hide library scratch and collectives from selective AC's dispatch cache;
        # our explicit saved tensors still participate in saved_tensors_hooks.
        with _disable_current_modes():
            result = api.cutemok_forward(
                x, ids, scores, None, None, None, gate_up, gate_up, down, plan=plan, config=config
            )
        tensors, ctx.state_specs = _pack_state((result["schedule"], result["forward_context"]))
        ctx.save_for_backward(x, scores, gate_up, down, *tensors)
        ctx.api, ctx.plan, ctx.config = api, plan, config
        return result["output"]  # [T,H]

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[Any, ...]:  # dy: [T,H]
        x, scores, gate_up, down, *tensors = ctx.saved_tensors
        schedule, saved = [
            cls(**{name: None if index is None else tensors[index] for name, index in slots})
            for cls, slots in ctx.state_specs
        ]
        with _disable_current_modes():
            grads = ctx.api.cutemok_backward(
                dy.contiguous(),
                x,
                scores,
                None,
                None,
                None,
                gate_up,
                gate_up,
                down,
                schedule,
                saved,
                plan=ctx.plan,
                config=ctx.config,
            )
        # The library returns the two FC1 halves; autograd owns one combined parameter.
        d_gate_up = torch.cat((grads["d_w_routed_gate"], grads["d_w_routed_up"]), dim=1)  # [E_local,2I,H]
        return grads["d_x"], grads["d_router_weights"], None, d_gate_up, grads["d_w_routed_down"], None, None, None


class CuDNNMoKTransport:
    """Routed-only BF16 MoK; the MoT block keeps its own router and shared expert."""

    def __init__(self, device_mesh: DeviceMesh, config: "ep_backends.ExpertParallelBackendConfig") -> None:
        self.device_mesh: DeviceMesh = device_mesh
        self.config: ep_backends.ExpertParallelBackendConfig = config
        if device_mesh.size() not in (1, 4, 8, 16, 32, 64):
            raise ValueError("cudnn_mok supports EP sizes 1, 4, 8, 16, 32 or 64")

    @torch.compiler.disable
    def forward(
        self,
        experts: NativeMoEExperts,
        hidden_states: torch.Tensor,  # [T,H]
        topk_scores: torch.Tensor,  # [T,K]
        expert_indices: torch.Tensor,  # [T,K]
        num_tokens_per_expert: torch.Tensor,  # [E], scheduling stays inside MoK
        token_mask: torch.Tensor | None,  # [T]
    ) -> torch.Tensor:  # [T,H]
        tokens = hidden_states.shape[0]
        budget = self.config.max_tokens_per_rank
        if tokens > budget:
            raise ValueError(f"cudnn_mok received {tokens} tokens, exceeding max_tokens_per_rank={budget}")
        gate_up, down = (
            ep_backends._local(experts.gate_up_proj),
            ep_backends._local(experts.down_proj),
        )  # [E_local,2I,H], [E_local,H,I]
        if any(t.dtype != torch.bfloat16 for t in (hidden_states, gate_up, down)):
            raise ValueError("cudnn_mok requires BF16 activations and expert compute weights")
        x, scores, ids = ep_backends._routes(
            hidden_states, topk_scores, expert_indices, token_mask
        )  # [T,H], [T,K], [T,K]
        # Every rank calls MoK with the same static T, including empty/masked ranks.
        # Unused slots route nowhere and cannot propagate NaNs from padded inputs.
        x = F.pad(x, (0, 0, 0, budget - tokens)).contiguous()  # [budget,H]
        scores = F.pad(scores.float(), (0, 0, 0, budget - tokens)).contiguous()  # [budget,K]
        ids = F.pad(ids.to(torch.int32), (0, 0, 0, budget - tokens), value=-1).contiguous()  # [budget,K]
        api, plan, config = _plan(
            self.device_mesh.get_group(),
            x.device,
            budget,
            x.shape[1],
            down.shape[2],
            down.shape[0],
            ids.shape[1],
            24 if self.config.num_sms is None else self.config.num_sms,
        )
        output = _MoK.apply(x, scores, ids, gate_up, down, api, plan, config)  # [budget,H]
        return output[:tokens]  # [T,H]

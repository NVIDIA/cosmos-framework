# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Expert sharding and optional EP execution for native experts."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn as nn
from torch.distributed._functional_collectives import all_to_all_single, all_to_all_single_autograd
from torch.distributed.tensor import DeviceMesh, Shard, distribute_module, distribute_tensor
from torch.distributed.tensor.parallel import ParallelStyle

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native import (
    NativeMoEExperts,
    _is_silu,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native_kernels import (
    EP_TOKEN_GROUP_ALIGN_SIZE_M,
    _permute,
    _unpermute,
)
from cosmos_framework.parallelism.strategies.ep_backends import (
    ExpertParallelBackendConfig,
    HybridEpTransport,
    create_transport,
    local_experts,
)

__all__ = ["ExpertParallel", "ExpertParallelTransport", "local_experts"]


@dataclass(frozen=True)
class DispatchContext:
    """Per-forward information needed to reverse dispatch, including its padding."""

    input_splits: list[int]
    output_splits: list[int]
    input_shape: torch.Size
    permuted_indices: torch.Tensor  # [P]


@dataclass(frozen=True)
class DispatchPlan:
    """A dispatch's split sizes, agreed with the EP group before its routed rows are gathered."""

    input_splits: list[int]  # rows this rank sends to each EP rank
    output_splits: list[int]  # rows this rank receives from each EP rank
    num_tokens_per_expert_group: torch.Tensor  # [E], rank-major local expert counts


def _reorder_tokens(
    top_k: int,
    topk_scores: torch.Tensor,  # [num_tokens,top_k]
    expert_indices: torch.Tensor,  # [num_tokens,top_k]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reorder tokens into expert-grouped order via argsort.

    Returns:
        topk_scores_sorted: [num_tokens*top_k] scores in expert-grouped order.
        token_indices_sorted: [num_tokens*top_k] original token indices in
            expert-grouped order.
    """
    token_indices_sorted = torch.argsort(expert_indices.reshape(-1), stable=True)  # [num_tokens*top_k]
    topk_scores_sorted = topk_scores.reshape(-1)[token_indices_sorted]  # [num_tokens*top_k]
    token_indices_sorted = token_indices_sorted // top_k  # [num_tokens*top_k]
    return topk_scores_sorted, token_indices_sorted


def _check_call_tags(
    call_tag: tuple[int, int, int],
    peer_tags: list[tuple[int, ...]],
    device_mesh: DeviceMesh,
    compare_call_count: bool = True,
) -> None:
    """Raise unless every rank of the EP group dispatched the same MoE call (see ``ExpertParallelTransport``).

    ``compare_call_count=False`` (a recompute) compares only the experts module and the grad mode.
    """
    compared = (0, 1, 2) if compare_call_count else (0, 2)
    mismatched_ranks = [rank for rank, peer in enumerate(peer_tags) if any(peer[i] != call_tag[i] for i in compared)]
    if not mismatched_ranks:
        return
    fields = ("module", "call", "requires_grad")
    mismatched = {rank: dict(zip(fields, peer_tags[rank], strict=True)) for rank in mismatched_ranks}
    raise RuntimeError(
        f"Expert-parallel ranks diverged: EP rank {device_mesh.get_local_rank()} dispatched "
        f"{dict(zip(fields, call_tag, strict=True))}, but EP ranks {mismatched} dispatched other calls. Every rank "
        "of an EP group must run the same MoE calls in the same order and grad mode (no rank-local MoE branches, "
        "forwards on a subset of ranks, or routed inputs that require grad on some ranks only)."
    )


class ExpertParallelTransport:
    """EP execution and all-to-all transport that :class:`ExpertParallelExperts` runs its routes through.

    The transport stores the device mesh, its local-experts callable and a call count. Each
    dispatch returns its own splits and permutation for combine, so subsequent or
    recomputed forwards cannot overwrite another call's state.

    Every rank of an EP group must run the same MoE calls in the same order, in the same
    grad mode: each call's all-to-alls pair with whatever call the peers are in. A rank that
    skips or adds a MoE call (a rank-local branch, a forward on a subset of ranks) would hang
    the group or exchange another layer's tokens, and a rank whose routed input alone requires
    grad would hang in backward. Dispatch planning therefore sends a call tag (``module_index``,
    the module's call count, whether the routed input requires grad) with the expert counts it
    already exchanges, and raises on every rank of the group when the tags differ. The tag
    rides on the count exchange and its existing device-to-host copy, so the check adds no
    collective or synchronization.

    Lifecycle per forward pass::

        MoeBlock.forward
          ├─ routing (gate)  →  expert IDs, scores, num_tokens_per_expert
          └─ experts.forward
                ├─ plan_dispatch
                │     └─ all-to-all on counts       →  remote counts, split sizes (one host sync)
                ├─ sort/gather selected routes (real routes only, cut by the split sizes)
                ├─ dispatch
                │     ├─ all-to-all on routed_input →  tokens on correct EP rank
                │     └─ _permute                   →  alignment-padded layout
                ├─ local_experts (local weight slices, _run_experts_grouped_mm)
                ├─ combine
                │     ├─ _unpermute → undo padding
                │     └─ all-to-all → return outputs to source ranks
                └─ weight/scatter outputs into original token order
    """

    device_mesh: DeviceMesh
    local_experts_fn: Callable[..., torch.Tensor]
    module_index: int
    num_calls: int

    def __init__(self, device_mesh: DeviceMesh, module_index: int = 0) -> None:
        self.device_mesh = device_mesh
        # ``ep_backends.local_experts``, or its compiled form (``parallelism.strategies.mot.apply_compile``).
        self.local_experts_fn = local_experts
        # Which experts module of the model this transport serves (``apply_ep`` numbers them),
        # and how many dispatches it has run: the call tag the EP group checks in each dispatch.
        self.module_index = module_index
        self.num_calls = 0

    def forward(
        self,
        experts: NativeMoEExperts,
        hidden_states: torch.Tensor,  # [T,D]
        topk_scores: torch.Tensor,  # [T,K]
        expert_indices: torch.Tensor,  # [T,K]
        num_tokens_per_expert: torch.Tensor,  # [E]
        token_mask: torch.Tensor | None,  # [T]
    ) -> torch.Tensor:  # [T,D]
        """Run the same public routed interface with expert-parallel communication.

        Padding belongs to a sentinel group after the last expert, matching the
        local native backend. Remove those assignments before all-to-all so
        split sizes count real routes only and masked NaNs never reach the GEMMs.
        """
        if token_mask is not None:
            expert_indices = expert_indices.masked_fill(~token_mask.unsqueeze(1), experts.num_experts)  # [T,K]
        # Agree the split sizes with the EP group first. Their device-to-host copy is the call's only host
        # sync, and this rank's input splits sum to its real routes, which cuts the padding without another.
        # The routed input gathered below requires grad exactly when grad mode is on and hidden_states does.
        plan = self.plan_dispatch(num_tokens_per_expert, torch.is_grad_enabled() and hidden_states.requires_grad)
        topk_scores_sorted, token_indices_sorted = _reorder_tokens(
            experts.top_k, topk_scores, expert_indices
        )  # 2x[T*K]
        if token_mask is not None:
            num_routes = sum(plan.input_splits)
            topk_scores_sorted = topk_scores_sorted[:num_routes]  # [R], real assignments only
            token_indices_sorted = token_indices_sorted[:num_routes]  # [R], real assignments only

        # Gather routed inputs in expert-grouped order. Explicit dispatch/combine
        # perform all-to-all communication and local GEMM alignment padding.
        routed_input = hidden_states.index_select(0, token_indices_sorted)  # [R,D]
        routed_input, counts, context = self.dispatch(routed_input, num_tokens_per_expert, plan)  # [P,D], [E_local]
        # The local experts, unweighted: the scores apply after combine, in the source token order.
        routed_output = self.local_experts_fn(experts, routed_input, counts, None)  # [P,D]
        routed_output = self.combine(routed_output, context)  # [R,D]

        # Apply top-k combine weights after down_proj. Scaling by a per-token
        # scalar commutes with that linear projection, as in the original EP path.
        # The fp32 scores weight the rows in fp32; each token's top-k rows are summed in fp32 and rounded
        # once to the activation dtype, as the local native combine does.
        routed_output = routed_output * topk_scores_sorted.unsqueeze(-1)  # [R,D] fp32
        routed_out = torch.zeros_like(hidden_states, dtype=torch.float32)  # [T,D] fp32
        return routed_out.index_add(0, token_indices_sorted, routed_output).to(hidden_states.dtype)  # [T,D]

    def plan_dispatch(
        self,
        num_tokens_per_expert: torch.Tensor,  # [E]
        requires_grad: bool,
    ) -> DispatchPlan:
        """Exchange the expert counts and call tags with the EP group, and read the split sizes back.

        Args:
            num_tokens_per_expert: Global expert counts, excluding masked assignments.
            requires_grad: Whether this call's routed input requires grad (its call tag's grad mode).

        Returns:
            Both all-to-alls' split sizes and the received rank-major local expert counts.
        """
        # The mesh defines the global-to-local expert layout for dispatch.
        device_mesh = self.device_mesh
        ep_size = device_mesh.shape[0]
        num_experts_per_ep_rank = num_tokens_per_expert.shape[0] // ep_size
        # An activation-checkpoint recompute runs inside backward. Its count exchange can return the
        # forward's saved output (``save_ops_regex`` keeping ``all_to_all_single``), whose tags carry the
        # forward's call count, so a recompute neither advances nor compares the count.
        recomputing = torch._C._current_graph_task_id() != -1
        if not recomputing:
            self.num_calls += 1
        call_tag = (self.module_index, self.num_calls, int(requires_grad))

        # generate the input splits and output splits for all-to-all
        with torch.no_grad():
            # Each peer's expert counts, followed by this call's tag (filled on the device, so building
            # it does not synchronize the stream).
            tag = num_tokens_per_expert.new_empty((ep_size, len(call_tag)))  # [ep_size,3]
            for column, value in enumerate(call_tag):
                tag[:, column].fill_(value)
            send = torch.cat([num_tokens_per_expert.view(ep_size, -1), tag], dim=1)  # [ep_size,E_local+3]
            # Perform all-to-all to get the number of tokens per expert group, and each peer's call tag.
            received = all_to_all_single(
                send.reshape(-1),
                None,
                None,
                group=device_mesh.get_group(),
            ).view(ep_size, -1)  # [ep_size,E_local+3], rank-major local expert counts then tags

            # Need to wait explicitly because it is used by a Triton kernel later
            # which doesn't realize that AsyncCollectiveTensor needs unwrapping
            received = torch.ops._c10d_functional.wait_tensor(received)  # [ep_size,E_local+3]
            # Contiguous: the permute-index kernel reads the counts as consecutive values. With one local
            # expert, the reshape is a view with stride E_local+3, whose next value is a call tag.
            num_tokens_per_expert_group = received[:, :num_experts_per_ep_rank].reshape(-1).contiguous()  # [E]
            peer_tags = received[:, num_experts_per_ep_rank:]  # [ep_size,3]


            # and output_splits are used by all-to-all. Both splits and the peers' call tags come back
            # in one copy.
            host = torch.cat(
                [
                    num_tokens_per_expert.view(ep_size, -1).sum(dim=1, keepdim=True),
                    num_tokens_per_expert_group.view(ep_size, -1).sum(dim=1, keepdim=True),
                    peer_tags,
                ],
                dim=1,
            ).to(torch.device("cpu"), non_blocking=False)  # [ep_size,2+3]
            _check_call_tags(
                call_tag, [tuple(row) for row in host[:, 2:].tolist()], device_mesh, compare_call_count=not recomputing
            )
        return DispatchPlan(host[:, 0].tolist(), host[:, 1].tolist(), num_tokens_per_expert_group)

    def dispatch(
        self,
        routed_input: torch.Tensor,  # [R,D]
        num_tokens_per_expert: torch.Tensor,  # [E]
        plan: DispatchPlan | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, DispatchContext]:  # [P,D], [E_local], context
        """All-to-all dispatch: send tokens to the EP rank hosting their expert.

        Args:
            routed_input: Real assignments sorted by global expert ID.
            num_tokens_per_expert: Global expert counts, excluding masked assignments.
            plan: This call's :meth:`plan_dispatch`, or ``None`` to plan it here.

        Returns:
            Padded input and counts ready for grouped_mm on the local experts,
            plus the context needed to reverse this dispatch.
        """
        if plan is None:
            plan = self.plan_dispatch(num_tokens_per_expert, routed_input.requires_grad)
        # The mesh defines the global-to-local expert layout for dispatch.
        device_mesh = self.device_mesh
        ep_size = device_mesh.shape[0]
        num_experts_per_ep_rank = num_tokens_per_expert.shape[0] // ep_size

        # Perform all-to-all to route the input to the experts.
        routed_input = all_to_all_single_autograd(
            routed_input,
            plan.output_splits,
            plan.input_splits,
            device_mesh.get_group(),
        )  # [R_received,D]


        # However, the num_tokens_per_expert_group is not of the final target format
        # [#tokens for local expert 0, #tokens for local expert 1, ...]
        # Rather, it is of the format
        # [#tokens for local expert 0 from EP rank 0, #tokens for local expert 1 from EP rank 0, ...,
        #  #tokens for local expert 0 from EP rank 1, #tokens for local expert 1 from EP rank 1, ...]
        # We need to perform another shuffle to get the correct layout, via the _permute function
        # below, which also does padding to make sure the number of tokens each expert gets locally
        # is a multiple of EP_TOKEN_GROUP_ALIGN_SIZE_M.
        # Note that this will create side effects when wrapping the for-loop implementation
        # of GroupedExperts, as it does not need padding.
        (
            input_shape,
            routed_input,
            permuted_indices,
            num_tokens_per_expert_group,
        ) = _permute(
            routed_input,
            plan.num_tokens_per_expert_group,
            num_experts_per_ep_rank,
            alignment=EP_TOKEN_GROUP_ALIGN_SIZE_M,
            ep_size=ep_size,
        )  # shape, [P,D], [P], [E_local]

        context = DispatchContext(plan.input_splits, plan.output_splits, input_shape, permuted_indices)
        return routed_input, num_tokens_per_expert_group, context

    def combine(
        self,
        routed_output: torch.Tensor,  # [P,D]
        context: DispatchContext,
    ) -> torch.Tensor:  # [R,D]
        """All-to-all combine: return expert outputs to their originating EP ranks.

        Reverses the padding/permutation applied in ``dispatch``, then performs
        the inverse all-to-all (swapping input/output splits) so each rank gets
        back the outputs for the tokens it originally dispatched.
        """
        routed_output = _unpermute(routed_output, context.input_shape, context.permuted_indices)  # [R_received,D]
        routed_output = all_to_all_single_autograd(
            routed_output,
            context.input_splits,
            context.output_splits,
            self.device_mesh.get_group(),
        )  # [R,D]
        return routed_output


class ExpertParallelExperts(NativeMoEExperts):
    """The expert-parallel form of a native experts module, which :func:`install_transport` switches it to.

    It runs the selected routes through its transport (dispatch, local experts, combine): an
    :class:`ExpertParallelTransport` or HybridEP's ``ep_backends.HybridEpTransport``, in place of the
    local computation; everything else, including the experts class's own
    ``forward`` and its input checks, is unchanged. The switch is a change of class on the same module,
    as ``fully_shard`` makes, so its parameters, their names and the module tree stay as they are.
    """

    is_expert_parallel: ClassVar[bool] = True
    transport: "ExpertParallelTransport | HybridEpTransport"

    def _compute_routes(
        self,
        hidden_states: torch.Tensor,  # [T,D]
        topk_scores: torch.Tensor,  # [T,K]
        expert_indices: torch.Tensor,  # [T,K]
        num_tokens_per_expert: torch.Tensor,  # [E]
        token_mask: torch.Tensor | None,  # [T]
    ) -> torch.Tensor:  # [T,D]
        return self.transport.forward(
            self, hidden_states, topk_scores, expert_indices, num_tokens_per_expert, token_mask
        )  # [T,D]


# One expert-parallel class per experts class, so modules of the same class share it.
_EXPERT_PARALLEL_CLASSES: dict[type[NativeMoEExperts], type[ExpertParallelExperts]] = {}


def install_transport(
    module: NativeMoEExperts, transport: "ExpertParallelTransport | HybridEpTransport"
) -> ExpertParallelExperts:
    """Switch ``module`` to the expert-parallel form of its class, in place, running its routes through ``transport``.

    A module that is already expert-parallel keeps its class and takes the new transport.
    """
    cls = type(module)
    if not issubclass(cls, ExpertParallelExperts):
        ep_cls = _EXPERT_PARALLEL_CLASSES.get(cls)
        if ep_cls is None:
            ep_cls = type(f"ExpertParallel{cls.__name__}", (ExpertParallelExperts, cls), {})
            _EXPERT_PARALLEL_CLASSES[cls] = ep_cls
        module.__class__ = ep_cls
    assert isinstance(module, ExpertParallelExperts)
    module.transport = transport
    return module


class ExpertParallel(ParallelStyle):
    """Shard expert weights on dim 0 and switch the existing experts module to its expert-parallel form.

    The module's routes then run through its transport (:class:`ExpertParallelExperts`). Installing
    EP preserves its public arguments and adds no input/output hooks or weight-owning child modules.
    FSDP still wraps the same experts module.

    ``ep_backend_config`` selects the communication backend: the default
    ``all_to_all`` uses :class:`ExpertParallelTransport` (host-synced splits,
    with the EP group's call-tag check); ``hybrid_ep`` uses the HybridEP
    transport in ``ep_backends``.
    """

    @staticmethod
    def _partition_fn(name: str, module: nn.Module, device_mesh: DeviceMesh) -> None:
        """Shard each expert parameter on dim-0 (the expert count dimension).

        After this, each EP rank only materializes ``num_experts // ep_size``
        experts locally, reducing per-rank memory proportionally.
        """
        for param_name, param in module.named_parameters(recurse=False):
            dist_param = nn.Parameter(
                distribute_tensor(param, device_mesh, [Shard(0)]), requires_grad=param.requires_grad
            )  # [E,...], with E sharded across EP ranks
            module.register_parameter(param_name, dist_param)

    def __init__(self, module_index: int = 0, ep_backend_config: ExpertParallelBackendConfig | None = None) -> None:
        super().__init__()
        self.module_index = module_index
        self.ep_backend_config = ep_backend_config or ExpertParallelBackendConfig()

    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:
        """Partition parameters and install explicit transport without changing the forward interface."""
        backend_config = getattr(module, "backend_config", None)
        if backend_config is not None and backend_config.backend not in {"native", "auto"}:
            raise ValueError("Expert parallelism requires the native MoE backend")
        for name, param in module.named_parameters():
            if param.shape[0] % device_mesh.size() != 0:
                raise ValueError(
                    f"Expert count {param.shape[0]} for {name} must be divisible by EP size {device_mesh.size()}"
                )
        if not isinstance(module, NativeMoEExperts):
            raise TypeError(f"Expert parallelism requires native experts, got {type(module).__name__}")
        if self.ep_backend_config.fixed_capacity and not _is_silu(module.act_fn):
            # Only the SiLU kernel (ep_backends.static_capacity_experts) bounds the expert step to a static
            # buffer's routed rows; any other activation would run, and score, the whole worst-case buffer.
            raise ValueError(
                f"Sync-free {self.ep_backend_config.backend} dispatch requires SiLU experts, got "
                f"{module.act_fn!r}; use host-synced dispatch (sync_free=False)"
            )
        # Drop any prepared local inference weights before installing EP shards.
        close = getattr(module, "close", None)
        if close is not None:
            close()
        distribute_module(
            module,
            device_mesh,
            partition_fn=ExpertParallel._partition_fn,
        )
        if self.ep_backend_config.backend == "all_to_all":
            install_transport(module, ExpertParallelTransport(device_mesh, self.module_index))
        else:
            install_transport(module, create_transport(device_mesh, self.ep_backend_config))
        return module

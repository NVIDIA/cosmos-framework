# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Expert sharding and optional EP execution for native experts."""

import types
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import torch
import torch.nn as nn
from torch.distributed._functional_collectives import all_to_all_single, all_to_all_single_autograd
from torch.distributed.tensor import DeviceMesh, Shard, distribute_module, distribute_tensor
from torch.distributed.tensor.parallel import ParallelStyle, parallelize_module

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native import (
    NativeMoEExperts,
    _is_silu,
    _run_experts_grouped_mm,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native_kernels import (
    EP_TOKEN_GROUP_ALIGN_SIZE_M,
    _permute,
    _unpermute,
)
from cosmos_framework.parallelism.strategies.cudnn_mok import CuDNNMoKTransport
from cosmos_framework.parallelism.strategies.ep_backends import (
    ExpertParallelBackendConfig,
    HybridEpTransport,
    create_transport,
    local_experts,
    mark_routed_rows_unbacked,
    static_capacity_experts,
)

if TYPE_CHECKING:
    from torch.distributed.fsdp._fully_shard._fsdp_common import ShardPlacementResult

__all__ = [
    "ExpertParallel",
    "ExpertParallelRegionCompiler",
    "ExpertParallelTransport",
    "average_expert_gradients_over_world",
    "expert_shard_placement_fn",
    "local_experts",
    "parallelize_experts",
]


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
    :class:`ExpertParallelTransport`, HybridEP's ``ep_backends.HybridEpTransport``, or CuTe MoK's
    ``cudnn_mok.CuDNNMoKTransport``, in place of the
    local computation; everything else, including the experts class's own
    ``forward`` and its input checks, is unchanged. The switch is a change of class on the same module,
    as ``fully_shard`` makes, so its parameters, their names and the module tree stay as they are.
    """

    is_expert_parallel: ClassVar[bool] = True
    transport: "ExpertParallelTransport | HybridEpTransport | CuDNNMoKTransport"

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
    module: NativeMoEExperts, transport: "ExpertParallelTransport | HybridEpTransport | CuDNNMoKTransport"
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
            # CuTe MoK also implements only SiLU.
            # Only the SiLU kernel (ep_backends.static_capacity_experts) bounds the expert step to a static
            # buffer's routed rows; any other activation would run, and score, the whole worst-case buffer.
            raise ValueError(
                f"Sync-free {self.ep_backend_config.backend} dispatch requires SiLU experts, got "
                f"{module.act_fn!r}; choose a compatible backend/activation"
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


def parallelize_experts(
    moe_blocks: Iterable[nn.Module],
    ep_mesh: DeviceMesh,
    ep_backend_config: ExpertParallelBackendConfig | None = None,
) -> None:
    """Shard each MoE block's ``experts`` over ``ep_mesh`` and route them through an EP transport.

    Experts that are not native modules yet (the Reasoner's grouped-MM HF experts) are adapted with
    the same parameter objects, routing interface and checkpoint names. Each experts module gets its
    own index, which every dispatch checks across the EP group (see ``ExpertParallelTransport``): all
    ranks of a group must run the same MoE calls, so every rank must pass the blocks in the same order.
    """
    for module_index, block in enumerate(moe_blocks):
        block.experts = NativeMoEExperts.from_experts(block.experts, top_k=block.experts.top_k)
        parallelize_module(
            module=block.experts,
            device_mesh=ep_mesh,
            parallelize_plan=ExpertParallel(module_index, ep_backend_config),
        )


def expert_shard_placement_fn(
    experts_modules: Iterable[nn.Module], moe_mesh: DeviceMesh
) -> "Callable[[nn.Parameter], ShardPlacementResult | None]":
    """Per-parameter FSDP placement that puts the given experts on the expert-FSDP mesh.

    Expert parallelism already shards each stacked expert weight on dim 0 (experts) over
    the EP mesh; FSDP shards its dim 2 (input features: experts are stored output-first,
    ``gate_up_proj [E,2I,D]`` / ``down_proj [E,D,I]``) over ``moe_mesh["dp_shard"]``. Dim 2,
    not dim 1, keeps each ``gate_up_proj`` slice's gate and up rows together, which the
    split gate/up optimizer path needs. With an expert replicate axis (``moe_mesh["dp_replicate"]``)
    the experts are HSDP: sharded within each replica and gradient all-reduced across replicas. Every
    other parameter returns ``None``, i.e. ``fully_shard``'s default mesh and ``Shard(0)``.
    """
    # Imported here, not at module level: per-param FSDP meshes are torch >= 2.12 and not
    # re-exported publicly, while this module must stay importable on older torch builds
    # (e.g. the posttrain adapter environment) that never enable expert parallelism.
    from torch.distributed.fsdp._fully_shard._fsdp_common import FSDPMeshInfo, HSDPMeshInfo, ShardPlacementResult

    expert_params = {param for experts in experts_modules for param in experts.parameters()}
    # FSDP rejects a ``Shard(2)`` whose dimension the expert-FSDP group does not divide, deep inside
    # ``fully_shard``; name the constraint here instead (e.g. 24 ranks at EP4 leave a 6-rank group, which
    # divides neither H=4096 nor I=1536).
    expert_fsdp_size = moe_mesh["dp_shard"].size()
    for param in expert_params:
        if param.ndim == 3 and param.shape[2] % expert_fsdp_size != 0:
            raise ValueError(
                f"Expert FSDP shards dim 2 of each stacked expert weight over the {expert_fsdp_size}-rank expert-FSDP "
                f"group (expert_data_parallel_shard_degree), which must divide it: a weight of shape "
                f"{tuple(param.shape)} has {param.shape[2]} there. Choose expert parallel and expert data parallel "
                f"degrees that leave a group size dividing the hidden size and the expert intermediate size."
            )
    if "dp_replicate" in (moe_mesh.mesh_dim_names or ()):
        expert_mesh_info: FSDPMeshInfo = HSDPMeshInfo(
            mesh=moe_mesh["dp_replicate", "dp_shard"], shard_mesh_dim=1, replicate_mesh_dim=0
        )
    else:
        expert_mesh_info = FSDPMeshInfo(mesh=moe_mesh["dp_shard"], shard_mesh_dim=0)

    def shard_placement_fn(param: nn.Parameter) -> ShardPlacementResult | None:
        if param in expert_params:
            return ShardPlacementResult(placement=Shard(2), mesh_info=expert_mesh_info)
        return None

    return shard_placement_fn


def average_expert_gradients_over_world(unit: nn.Module, world_size: int) -> None:
    """Make the FSDP ``unit`` holding expert-parallel experts average their gradients over the whole world.

    Dispatch already sums expert gradients over EP ranks. Average them over the full world rather
    than only over the smaller expert-FSDP group (which would scale them by ep). The factor applies to
    every param group of the unit; a dense group that averages over the whole world by default keeps
    its average.
    """
    unit.set_gradient_divide_factor(world_size)  # pyright: ignore[reportAttributeAccessIssue]
    # A factor that differs from a group's reduce-scatter size makes FSDP reduce with PREMUL_SUM,
    # which returns zeros for bf16 on torch 2.13 (nv26.06): those gradients are lost under a
    # bf16 reduce dtype. Groups that reduce-scatter therefore sum and divide afterwards. A
    # one-rank shard group (e.g. the experts with ep == world_size) only copies its gradient and
    # divides it by the factor there, so forcing SUM on it would divide a second time.
    for param_group in unit._get_fsdp_state()._fsdp_param_groups:  # pyright: ignore[reportAttributeAccessIssue]
        one_rank = param_group.mesh_info.shard_mesh_size == 1
        # FSDP reduces in reduce_dtype, else in the gradients' dtype: the compute dtype, else the
        # parameters' own. A group without trainable parameters reduces nothing.
        trainable = [p.sharded_param for p in param_group.fsdp_params if p.sharded_param.requires_grad]
        policy = param_group.mp_policy
        reduce_dtype = policy.reduce_dtype or policy.param_dtype or trainable[0].dtype if trainable else None
        # Other dtypes (fp16) always get FSDP's overflow pre/post scaling, whose product is the
        # factor; a one-rank group also divides its copy by the factor, so it would divide twice.
        if one_rank and reduce_dtype not in (None, torch.float32, torch.bfloat16):
            raise ValueError(
                f"Expert parallelism does not support FSDP gradient reduction in {reduce_dtype} on "
                "one-rank shard groups (e.g. ep == world_size, or dp_shard == 1): FSDP would divide "
                "their gradients by the world size twice. Reduce in float32 or bfloat16."
            )
        param_group.force_sum_reduction_for_comms = not one_rank


class ExpertParallelRegionCompiler:
    """Compiles decoder layers whose MoE experts run expert-parallel, one region at a time.

    Under EP a MoE layer cannot be compiled whole: the EP transport's dispatch and combine are not
    traceable (https://github.com/pytorch/torchtitan/issues/1940). Around them, a MoE block names the
    functions it calls before and after its experts in ``_ep_compiled_regions`` (attributes holding
    plain functions that take the block first, e.g. its routing), and each compiles as its own
    region. The local experts between dispatch and combine (``ep_backends.local_experts``: local
    weight slices, grouped GEMMs, SwiGLU and, where the transport hands them over, the row scores)
    compile as one more region inside the transport. Every other child of the layer (attention,
    RMSNorm, also when held in a ``ModuleDict`` or ``ModuleList``) compiles its forward in place;
    the rest of the layer runs eagerly.

    All regions compile with ``fullgraph=True``, so a graph break fails instead of running eagerly.
    The forwards compile in place rather than behind ``OptimizedModule`` wrappers, so every parameter
    keeps its name and the optimizers' name patterns select the same parameters with and without EP.
    Each region compiles from the original function, so applying this again does not nest compiles,
    and every layer shares one compiled callable per function.
    """

    def __init__(self, *, dynamic: bool, options: dict[str, Any] | None = None) -> None:
        # PyTorch 2.12 fullgraph tracing captures scalar outputs without changing global Dynamo config.
        # The token count of every EP region changes from call to call, also where the rest of the model
        # compiles static (``dynamic=False``, e.g. AR inference, whose CUDA graphs EP disables): there
        # automatic dynamic shapes (``None``) recompile once on a new count and then keep the count
        # symbolic, instead of recompiling for every count until the Dynamo limit.
        self._compile_kwargs: dict[str, Any] = dict(fullgraph=True, dynamic=True if dynamic else None, options=options)
        self._compiled: dict[Callable[..., Any], Callable[..., Any]] = {}
        self._local_experts = mark_routed_rows_unbacked(self.compile(local_experts))
        # Sync-free HybridEP's SiLU experts on the static-capacity buffer: the same region, stopping SwiGLU
        # at the routed rows.
        self._static_capacity_experts = self.compile(static_capacity_experts)

    def compile(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """The compiled form of ``fn``, compiled once from the original function (also when ``fn`` is compiled)."""
        fn = getattr(fn, "_ep_region_original", fn)
        if fn not in self._compiled:
            compiled = torch.compile(fn, **self._compile_kwargs)
            compiled._ep_region_original = fn  # pyright: ignore[reportFunctionMemberAccess]
            self._compiled[fn] = compiled
        return self._compiled[fn]

    def compile_layer(self, layer: nn.Module) -> None:
        """Compile ``layer``'s MoE regions and its other children's forwards in place."""
        for child in layer.children():
            if isinstance(child, nn.ModuleDict | nn.ModuleList):
                # A container is never called; the layer calls the modules it holds (e.g. a
                # per-pass attention ``ModuleDict``), so those compile.
                self.compile_layer(child)
                continue
            regions: tuple[str, ...] | None = getattr(child, "_ep_compiled_regions", None)
            if regions is None:
                # The forward is compiled unbound and bound as a method: ``copy.deepcopy`` rebinds a
                # method to the copied module, whereas a compiled bound method would keep calling the
                # original module, and so its parameters, from every copy. ``nn.Module.compile`` would
                # compile ``_call_impl``, a frame Dynamo skips under selective activation checkpointing's
                # dispatch mode; a bound forward compiles like the regions. A forward patched onto the
                # instance is the one compiled.
                forward = child.__dict__.get("forward")
                function = forward.__func__ if isinstance(forward, types.MethodType) else type(child).forward
                child.forward = types.MethodType(self.compile(function), child)
                continue
            for name in regions:
                setattr(child, name, self.compile(getattr(child, name)))
            experts = child.experts
            # The expert GEMMs are traced inside the local-experts region, not compiled on their own.
            experts._run_experts = _run_experts_grouped_mm
            if isinstance(experts, ExpertParallelExperts):
                transport = experts.transport
                # Split EP transports: all_to_all and HybridEP. MoK fuses the whole expert call.
                if hasattr(transport, "local_experts_fn"):
                    transport.local_experts_fn = self._local_experts
                if hasattr(transport, "static_capacity_experts_fn"):
                    # HybridEP, whose sync-free dispatch hands the experts a static-capacity buffer.
                    transport.static_capacity_experts_fn = self._static_capacity_experts

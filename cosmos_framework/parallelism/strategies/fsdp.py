# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""FSDP2 data-parallel wrapping shared by every training consumer, and scoped reshard deferral."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from cosmos_framework.parallelism.mesh import ParallelDims, fsdp_mesh

# Set (True) on an FSDP2 parameter group whose unit runs several times per backward with different parameters in
# use. ``parallelism.context.ddp_sync_grad`` turns FSDP2's zero-fill of unused parameters on for such a group
# when a micro-batch defers the all-reduce: only then does FSDP2 add a call's reduced gradients to the result it
# kept from earlier calls, which needs the same parameters from every call.
ZERO_FILL_UNUSED_WHEN_ALL_REDUCE_IS_DEFERRED = "_zero_fill_unused_when_all_reduce_is_deferred"


def shard_blocks_then_root(
    root: nn.Module,
    blocks: Sequence[nn.Module],
    parallel_dims: ParallelDims,
    *,
    param_dtype: torch.dtype | None,
    reduce_dtype: torch.dtype | None,
    cast_block_forward_inputs: bool = True,
    ignored_params: Iterable[nn.Parameter] | None = None,
    shard_placement_fns: Mapping[nn.Module, Callable[[nn.Parameter], Any]] | None = None,
) -> int:
    """Wrap ``blocks`` in order, then ``root`` once, as FSDP2 units on the configured data-parallel layout.

    This is the one place a training consumer turns a ``dp_replicate × dp_shard`` layout into
    ``fully_shard`` calls: the framework Reasoner path and posttrain's causal-policy models both go
    through it, so HSDP, replicate-only and pure-FSDP all behave the same wherever the model came from.

    Mesh: :func:`fsdp_mesh` — the 2-D ``dp`` mesh when a replicate axis exists (``fully_shard``
    reads a 2-D mesh as HSDP; a shard dim of size 1 makes replicate-only runs DDP-equivalent through
    the FSDP2 machinery), else the 1-D shard mesh, which keeps pure FSDP off the HSDP path and its
    one-rank all-reduce per unit per step. A training ``ParallelDims`` always has one of them, degree
    1 included (:attr:`ParallelDims.dp_enabled` is unconditional in training because the wrap is what
    installs the precision policy), so a ``(1, 1)`` layout is wrapped on its singleton shard mesh,
    not skipped. The only ``ParallelDims`` without a data-parallel mesh is an inference-mode one
    without CPU offload; handing that over is a caller error and is refused rather than wrapped on
    nothing. This helper is therefore not a single-device guard: a consumer that wants to skip or
    cast at degree 1 decides that before calling.

    Order: ``blocks`` exactly as given (callers pass them leaf-first so a nested block is sharded
    before any collected ancestor), then ``root`` — ``fully_shard`` groups a module's parameters
    EXCEPT those an earlier call already claimed, so the root wrap covers only what remains
    (embeddings, norms, heads, projectors) and the per-block all-gathers keep their overlap.
    Callers must not include ``root`` in ``blocks``: a second ``fully_shard`` on an FSDP2 module
    corrupts its parameter state.

    Precision: the same parameter and reduction dtypes for every unit. Blocks may skip
    input casts to preserve FP32 side inputs when the root already emits cast activations.
    ``param_dtype=None`` is FSDP2's documented "no cast" (parameters and forward inputs stay in
    their storage dtype; only ``reduce_dtype`` acts), which is how an autocast-driven consumer keeps
    the wrap dtype-transparent. ``ignored_params`` are left out of the root unit (FSDP2's
    ``ignored_params``), for parameters a consumer manages outside data parallelism.

    ``shard_placement_fns`` gives a block its own per-parameter placement (FSDP2's
    ``shard_placement_fn``), e.g. :func:`~cosmos_framework.parallelism.strategies.expert_parallel.expert_shard_placement_fn`
    for the experts of an expert-parallel block.

    Returns the number of ``fully_shard`` calls made (``len(blocks) + 1``).
    """
    mesh = fsdp_mesh(parallel_dims)
    if mesh is None:
        raise ValueError(
            "shard_blocks_then_root needs a data-parallel mesh, but this ParallelDims built none "
            "(dp is disabled: inference mode without CPU offload); "
            f"got dp_replicate={parallel_dims.dp_replicate}, dp_shard={parallel_dims.dp_shard}"
        )
    if any(block is root for block in blocks):
        raise ValueError("the root module must not be listed among the blocks; it is wrapped once, last")
    fsdp_kwargs: dict[str, Any] = {
        "mesh": mesh,
        "mp_policy": MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype),
    }
    block_kwargs = fsdp_kwargs
    if not cast_block_forward_inputs:
        block_kwargs = dict(
            fsdp_kwargs,
            mp_policy=MixedPrecisionPolicy(
                param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=False
            ),
        )
    for block in blocks:
        placement_fn = shard_placement_fns.get(block) if shard_placement_fns is not None else None
        if placement_fn is None:
            fully_shard(block, **block_kwargs)
        else:
            fully_shard(block, shard_placement_fn=placement_fn, **block_kwargs)
    ignored = set(ignored_params) if ignored_params is not None else set()
    if ignored:
        fully_shard(root, ignored_params=ignored, **fsdp_kwargs)
    else:
        # Preserve the pre-``ignored_params`` call surface exactly when nothing is ignored.
        fully_shard(root, **fsdp_kwargs)
    return len(blocks) + 1


def prefetch_neighbor_blocks(blocks: Sequence[nn.Module]) -> None:
    """Prefetch each FSDP block's neighbor explicitly: the next block in forward, the previous one in backward.

    Used with expert parallelism, whose dispatch reads token counts back to the host: the CPU stall
    would otherwise delay the implicit prefetch FSDP2 issues from the next block's own hooks.
    """
    for block, next_block in zip(blocks, blocks[1:]):
        block.set_modules_to_forward_prefetch([next_block])  # pyright: ignore[reportAttributeAccessIssue]
        next_block.set_modules_to_backward_prefetch([block])  # pyright: ignore[reportAttributeAccessIssue]


@contextmanager
def defer_fsdp_reshard(
    model: torch.nn.Module,
    *,
    after_forward: bool = False,
    after_backward: bool = False,
    reshard_root_on_exit: bool = False,
) -> Iterator[None]:
    """Keep FSDP2 parameters unsharded across repeated forwards or backwards.

    This scope is opt-in because retaining full parameters increases peak device
    memory. Descendant reshard policies are restored on exit and those modules
    are explicitly resharded. Modules are selected by capability so tests and
    non-FSDP configurations do not require importing PyTorch's private
    composable-FSDP type. The model root is not changed for forward deferral:
    FSDP2 resolves its default policy to ``False`` so root parameters remain
    gathered through backward. Policies that are already disabled are left
    untouched, including their gathered parameters. Partial (integer) forward
    policies, mixed policies within a module, and unknown FSDP state layouts are
    rejected before any policies are changed. Callers must not nest these scopes.

    ``reshard_root_on_exit`` is intended for frozen/no-grad networks that have
    no subsequent backward to release the root parameters.
    """
    root_reshard = getattr(model, "reshard", None)
    forward_modules: list[Any] = (
        [
            module
            for module in model.modules()
            if module is not model
            and callable(getattr(module, "set_reshard_after_forward", None))
            and callable(getattr(module, "reshard", None))
        ]
        if after_forward
        else []
    )
    backward_modules: list[Any] = (
        [
            module
            for module in model.modules()
            if callable(getattr(module, "set_reshard_after_backward", None))
            and callable(getattr(module, "reshard", None))
        ]
        if after_backward
        else []
    )
    # FSDP2 exposes setters but no public getters. Inspect the same state they
    # update, and validate every candidate before mutating any policies.
    forward_policies: list[tuple[Any, Any, bool | None]] = []
    backward_policies: list[Any] = []
    for module in dict.fromkeys([*forward_modules, *backward_modules]):
        get_state = getattr(module, "_get_fsdp_state", None)
        if not callable(get_state):
            raise RuntimeError("Cannot preserve reshard policies without FSDP2 state access")
        state = get_state()
        # PyTorch 2.12 supports multiple parameter groups per FSDP module;
        # earlier versions expose only the singular parameter-group attribute.
        if hasattr(state, "_fsdp_param_groups"):
            groups = state._fsdp_param_groups
            if not isinstance(groups, list):
                raise RuntimeError("Cannot preserve reshard policies with an unknown FSDP2 parameter-group layout")
        elif hasattr(state, "_fsdp_param_group"):
            group = state._fsdp_param_group
            groups = [group] if group is not None else []
        else:
            raise RuntimeError("Cannot preserve reshard policies with an unknown FSDP2 state layout")
        if not groups:
            continue  # Parameterless FSDP modules have no reshard policy to change.
        if module in forward_modules:
            policies: set[bool] = set()
            for group in groups:
                if not hasattr(group, "post_forward_mesh_info") or not hasattr(group, "mesh_info"):
                    raise RuntimeError("Cannot preserve the FSDP2 forward reshard policy")
                if group.post_forward_mesh_info is not None and group.post_forward_mesh_info != group.mesh_info:
                    raise ValueError("Reshard deferral does not support partial (integer) forward reshard policies")
                policies.add(group.post_forward_mesh_info is not None)
            if len(policies) != 1:
                raise ValueError("Reshard deferral does not support mixed forward reshard policies within a module")
            if True in policies:
                auto_policy = getattr(state, "_auto_reshard_after_forward", None)
                if auto_policy is not None and not isinstance(auto_policy, bool):
                    raise RuntimeError("Cannot preserve the FSDP2 automatic forward reshard policy")
                forward_policies.append((module, state, auto_policy))
        if module in backward_modules:
            policies = set()
            for group in groups:
                policy = getattr(group, "reshard_after_backward", None)
                if not isinstance(policy, bool):
                    raise RuntimeError("Cannot preserve the FSDP2 backward reshard policy")
                policies.add(policy)
            if len(policies) != 1:
                raise ValueError("Reshard deferral does not support mixed backward reshard policies within a module")
            if True in policies:
                backward_policies.append(module)

    disabled_forward_modules: list[tuple[Any, Any, bool | None]] = []
    disabled_backward_modules: list[Any] = []
    entered = False
    try:
        for module, state, auto_policy in forward_policies:
            disabled_forward_modules.append((module, state, auto_policy))
            module.set_reshard_after_forward(False, recurse=False)
        for module in backward_policies:
            disabled_backward_modules.append(module)
            module.set_reshard_after_backward(False, recurse=False)
        entered = True
        yield
    finally:
        for module, state, auto_policy in disabled_forward_modules:
            module.set_reshard_after_forward(True, recurse=False)
            if auto_policy is not None:
                state._auto_reshard_after_forward = auto_policy
        for module in disabled_backward_modules:
            module.set_reshard_after_backward(True, recurse=False)
        reshard_modules = list(
            dict.fromkeys([*(module for module, _, _ in disabled_forward_modules), *disabled_backward_modules])
        )
        for module in reshard_modules:
            module.reshard()
        if entered and reshard_root_on_exit and callable(root_reshard):
            root_reshard()

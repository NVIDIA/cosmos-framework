# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""EP / FSDP / activation-checkpointing / torch.compile pass for the unified MoT.

The activation-checkpointing implementation here mirrors the torchtitan SAC
design (``torchtitan/distributed/activation_checkpoint.py``):

  * Per-op selective AC saves a curated set of compute and communication ops
    (SDPA variants, FlexAttention, ``aten.linear``, NCCL collectives,
    DeepEP/HybridEP) and recomputes everything else.
"""

import re
import types
from typing import TYPE_CHECKING, Any, Callable, cast

import torch
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper as ptd_checkpoint_wrapper,
)
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
    OffloadPolicy,
    fully_shard,
    register_fsdp_forward_method,
)
from torch.distributed.tensor import Shard
from torch.distributed.tensor.parallel import parallelize_module
from torch.utils.checkpoint import (
    CheckpointPolicy,
    create_selective_checkpoint_contexts,
)

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.model.attention.activation_marks import enable_marking, is_mark_op
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import (
    Qwen3VLMoeTextSparseMoeBlock,
    record_routing_stats,
    route_tokens,
    run_shared_expert,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import native
from cosmos_framework.parallelism.mesh import ParallelDims, fsdp_mesh
from cosmos_framework.parallelism.strategies.activation_offloading import (
    checkpoint_with_flattened_inputs,
    offload_checkpoint_inputs,
)
from cosmos_framework.runtime.logging import log

if TYPE_CHECKING:
    from torch.distributed.fsdp._fully_shard._fsdp_common import ShardPlacementResult

    from cosmos_framework.parallelism.strategies.ep_backends import ExpertParallelBackendConfig


def _to_empty_preserving_buffers(
    module: nn.Module,
    *,
    device: torch.device | str,
    recurse: bool,
) -> None:
    """Materialize a module without discarding buffers that already hold valid values."""
    descendants = module.modules() if recurse else (module,)
    buffers = [
        (descendant, name, buffer)
        for descendant in descendants
        for name, buffer in descendant.named_buffers(recurse=False)
        if not buffer.is_meta
    ]
    module.to_empty(device=device, recurse=recurse)  # parameters and buffers: [*shape]
    for descendant, name, buffer in buffers:
        setattr(descendant, name, buffer)


def materialize_non_offloaded_state(module: nn.Module, *, device: torch.device | str) -> None:
    """Materialize remaining meta state without revisiting CPU-offloaded FSDP units."""
    if getattr(module, "_fsdp_cpu_offloaded", False):
        # Each marked decoder block was materialized as one bounded CUDA unit
        # before fully_shard() converted it into FSDP-owned CPU DTensor shards.
        # A later device conversion would disturb that established placement.
        return

    _to_empty_preserving_buffers(module, device=device, recurse=False)
    for child in module.children():
        materialize_non_offloaded_state(child, device=device)


def uses_moe(block: nn.Module) -> bool:
    """Check whether a decoder block uses MoE (vs a dense MLP).

    The Unified MoT has separate MLP paths for understanding (``block.mlp``)
    and generation (``block.mlp_moe_gen``).  Both must be consistently MoE or
    dense — this function asserts that invariant and returns the result.
    """
    assert isinstance(block.mlp, Qwen3VLMoeTextSparseMoeBlock) == isinstance(
        block.mlp_moe_gen, Qwen3VLMoeTextSparseMoeBlock
    )
    return isinstance(block.mlp, Qwen3VLMoeTextSparseMoeBlock)


def _expert_shard_placement_fn(
    block: nn.Module, moe_dp_mesh: DeviceMesh
) -> "Callable[[nn.Parameter], ShardPlacementResult | None]":
    """Per-parameter FSDP placement that puts a MoE block's experts on the expert-FSDP mesh.

    Expert parallelism already shards each stacked expert weight on dim 0 (experts) over
    the EP mesh; FSDP shards its dim 2 (input features: experts are stored output-first,
    ``gate_up_proj [E,2I,D]`` / ``down_proj [E,D,I]``) over ``moe_mesh["dp_shard"]``. Dim 2,
    not dim 1, keeps each ``gate_up_proj`` slice's gate and up rows together, which the
    split gate/up optimizer path needs. Every other
    parameter returns ``None``, i.e. ``fully_shard``'s default mesh and ``Shard(0)``.
    """
    # Imported here, not at module level: per-param FSDP meshes are torch >= 2.12 and not
    # re-exported publicly, while this module must stay importable on older torch builds
    # (e.g. the posttrain adapter environment) that never enable expert parallelism.
    from torch.distributed.fsdp._fully_shard._fsdp_common import FSDPMeshInfo, ShardPlacementResult

    expert_params = {
        param for experts in (block.mlp.experts, block.mlp_moe_gen.experts) for param in experts.parameters()
    }
    # FSDP rejects a ``Shard(2)`` whose dimension the expert-FSDP group does not divide, deep inside
    # ``fully_shard``; name the constraint here instead (e.g. 24 ranks at EP4 leave a 6-rank group, which
    # divides neither H=4096 nor I=1536).
    expert_fsdp_size = moe_dp_mesh.size()
    for param in expert_params:
        if param.ndim == 3 and param.shape[2] % expert_fsdp_size != 0:
            raise ValueError(
                f"Expert FSDP shards dim 2 of each stacked expert weight over the {expert_fsdp_size}-rank expert-FSDP "
                f"group (world size / expert_parallel_shard_degree), which must divide it: a weight of shape "
                f"{tuple(param.shape)} has {param.shape[2]} there. Choose an expert_parallel_shard_degree that leaves "
                f"a group size dividing the hidden size and the expert intermediate size."
            )
    expert_mesh_info = FSDPMeshInfo(mesh=moe_dp_mesh, shard_mesh_dim=0)

    def shard_placement_fn(param: nn.Parameter) -> ShardPlacementResult | None:
        if param in expert_params:
            return ShardPlacementResult(placement=Shard(2), mesh_info=expert_mesh_info)
        return None

    return shard_placement_fn


def apply_ep(
    model: nn.Module,
    parallel_dims: ParallelDims,
    ep_backend_config: "ExpertParallelBackendConfig | None" = None,
) -> None:
    """Apply Expert Parallelism to all MoE layers in the model.

    For each MoE decoder block, this shards the expert weights across EP ranks
    and enables explicit all-to-all dispatch/combine inside the native experts
    so tokens are routed to the correct rank before expert computation.

    Both the understanding path (``block.mlp.experts``) and the generation path
    (``block.mlp_moe_gen.experts``) are parallelized identically.

    No-op if ``parallel_dims.ep_enabled`` is False.

    Args:
        model: The full model containing ``model.model.layers``.
        parallel_dims: Must have ``ep_enabled=True`` and provide ``moe_mesh["ep"]``.
        ep_backend_config: EP communication backend; ``None`` keeps the default
            ``all_to_all`` transport.
    """
    if not parallel_dims.ep_enabled:
        return

    from cosmos_framework.parallelism.strategies.expert_parallel import ExpertParallel

    ep_mesh = parallel_dims.moe_mesh["ep"]

    # Each experts module gets its own index, which every dispatch checks across the EP group
    # (see ``ExpertParallelTransport``): all ranks of a group must run the same MoE calls.
    module_index = 0
    for _, block in model.model.layers.named_children():
        if not uses_moe(block):
            continue

        # Retain native expert modules in place. Legacy experts are adapted with
        # the same parameter objects, public routing interface and checkpoint names.
        for mlp in (block.mlp, block.mlp_moe_gen):
            mlp.experts = native.NativeMoEExperts.from_experts(mlp.experts, top_k=mlp.top_k)
            parallelize_module(
                module=mlp.experts,
                device_mesh=ep_mesh,
                parallelize_plan=ExpertParallel(module_index, ep_backend_config),
            )
            module_index += 1


def make_selective_ac_policy(
    save_ops_regex: list[re.Pattern[str]], save_only_marked_ops: bool = False
) -> Callable[..., CheckpointPolicy]:
    """The policy selective AC consults for every op inside a checkpointed block.

    ``save_ops_regex`` says which ops are eligible to be kept. With
    ``save_only_marked_ops``, an eligible op is kept only where the model asked for it
    with :func:`~cosmos_framework.model.attention.activation_marks.mark_next_activation`
    -- which is how four calls running the same kernel can be told apart, since a
    name cannot tell them apart. Without it every eligible op is kept, which is
    what every existing config does.

    A pending mark is consumed by the next *eligible* op rather than the next op.
    At the real call site, the gathers for Q and V and the clone made by the attention
    frontend all dispatch between the marker and the kernel; consuming the mark on
    the next op of any kind puts the mark on a gather, not the kernel.
    """
    # Per region: ``context_fn`` is called once per checkpointed forward, so a
    # mark cannot leak from one block into the next.
    marked = {"armed": False}

    def wrapped_policy(ctx: Any, func: Callable[..., Any], *args: Any, **kwargs: Any) -> CheckpointPolicy:
        op_name = getattr(func, "__name__", str(func))
        if is_mark_op(op_name):
            marked["armed"] = True
            # The marker is a copy, not something worth keeping.
            return CheckpointPolicy.MUST_RECOMPUTE
        if not any(pattern.search(op_name) for pattern in save_ops_regex):
            return CheckpointPolicy.MUST_RECOMPUTE
        if not save_only_marked_ops:
            return CheckpointPolicy.MUST_SAVE
        if marked["armed"]:
            marked["armed"] = False
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.MUST_RECOMPUTE

    return wrapped_policy


def _apply_selective_ac(
    module: nn.Module,
    ac: ActivationCheckpointingConfig,
) -> nn.Module:
    """Apply per-op selective activation checkpointing to ``module``."""
    save_ops_regex = [re.compile(pattern) for pattern in ac.save_ops_regex]
    if ac.save_only_marked_ops:
        # Here rather than at the call sites: this is the one place that knows the
        # policy wants marks, and it runs before the first forward, so the marker is
        # a pass-through for every model that does not ask for it.
        enable_marking()

    return ptd_checkpoint_wrapper(
        module,
        checkpoint_fn=checkpoint_with_flattened_inputs if ac.offload_to_cpu else None,
        context_fn=lambda: create_selective_checkpoint_contexts(
            make_selective_ac_policy(save_ops_regex, save_only_marked_ops=ac.save_only_marked_ops)
        ),
        preserve_rng_state=ac.preserve_rng_state,
        determinism_check=ac.determinism_check,
    )


def _apply_full_ac(
    module: nn.Module,
    config: ActivationCheckpointingConfig,
) -> nn.Module:
    """Apply full activation checkpointing to ``module``."""
    return ptd_checkpoint_wrapper(
        module,
        checkpoint_fn=checkpoint_with_flattened_inputs if config.offload_to_cpu else None,
        preserve_rng_state=config.preserve_rng_state,
        determinism_check=config.determinism_check,
    )


def apply_ac_to_module(
    module: nn.Module,
    config: ActivationCheckpointingConfig,
) -> nn.Module:
    """Wrap one module in the checkpoint wrapper that ``config.mode`` selects.

    Nothing here is specific to a transformer block, so the VFM side reuses it
    for the standalone modules that sit outside ``model.layers`` (see
    ``parallelize_vfm_network``). ``config.mode == "none"`` is rejected rather
    than treated as a no-op: the callers decide whether AC applies at all, and
    silently returning an unwrapped module would hide a miswired policy.
    """
    if config.mode == "full":
        return _apply_full_ac(module, config)
    elif config.mode == "selective":
        return _apply_selective_ac(module, config)
    else:
        raise ValueError(f"Invalid AC mode: {config.mode}.")


def apply_ac(
    model: nn.Module,
    config: ActivationCheckpointingConfig,
) -> None:
    """Apply activation checkpointing to ``model.model.layers``.

    Args:
        model: The unified MoT model whose ``model.layers.*`` blocks will be
            wrapped (or whose compiled region will be tagged with a memory
            budget for the partitioner).
        config: AC policy (``OmniMoTModelConfig.activation_checkpointing``).
    """
    if config.mode == "none":
        return

    layers = model.model.layers
    for layer_id, transformer_block in layers.named_children():
        transformer_block = apply_ac_to_module(
            transformer_block,
            config,
        )
        layers.register_module(layer_id, transformer_block)


def _route_transfer_compiled_forward(
    block: nn.Module,
    forward: Callable,
    *,
    dynamic: bool,
    transfer_options: dict[str, Any],
) -> Callable:
    """Keep the ordinary compiled module as owner; cache Transfer's callable separately.

    Both callables use the same original block and parameters. Only the ordinary
    OptimizedModule is registered, so FSDP still owns one module and state dict.
    Selection uses call metadata rather than changing shared module attributes.
    """
    transfer_forward: Callable | None = None

    def routed(*args: Any, **kwargs: Any) -> Any:
        nonlocal transfer_forward
        memory_value = kwargs.get("memory_value", args[4] if len(args) > 4 else None)
        if (
            getattr(memory_value, "preserve_transfer_numerics", False)
            and not block.training
            and not torch.is_grad_enabled()
        ):
            if transfer_forward is None:
                # Keep this wrapper in the closure, never in the module tree.
                transfer_block = torch.compile(
                    block,
                    fullgraph=True,
                    dynamic=dynamic,
                    options=transfer_options or None,
                )
                assert isinstance(transfer_block, nn.Module), "Transfer compilation must retain its module wrapper"
                transfer_forward = transfer_block.forward
            return transfer_forward(*args, **kwargs)
        return forward(*args, **kwargs)

    return routed


def apply_compile(
    model: nn.Module,
    config: CompileConfig,
    fullgraph: bool = True,
    *,
    parallel_dims: ParallelDims | None = None,
) -> None:
    """
    Apply torch.compile to each TransformerBlock, which makes compilation efficient due to
    repeated structure. Alternatively one can compile the whole model (after applying DP).

    ``fullgraph=False`` lets Dynamo break the graph where a block calls an FSDP unit that is
    nested inside it (``fsdp_separate_reasoner_mlp``): the hooks of that unit are skipped functions,
    which ``fullgraph=True`` rejects.
    """
    compile_options: dict[str, Any] = {}
    if config.max_autotune_pointwise:
        compile_options["max_autotune_pointwise"] = True
    if config.coordinate_descent_tuning:
        compile_options["coordinate_descent_tuning"] = True

    # A whole-forward CUDA-graph capture replays the compiled block's wrapper as recorded GPU work
    # only.  With symbolic shapes inductor materialises Python floats (e.g. RMSNorm epsilons) and
    # sizes through CPU code plus a pinned host->device copy inside that wrapper; on replay the
    # CPU side never runs and the copy reads freed host memory.  Static shapes bake those values
    # into the kernels, so forward scope forces ``dynamic=False`` (as the post-saturation static
    # compile already does).
    forward_scope_capture = config.use_cuda_graphs and config.cuda_graph_scope == "forward"
    block_graphs = config.use_cuda_graphs and config.cuda_graph_scope == "block"
    transfer_options = dict(compile_options)
    if config.use_cuda_graphs:
        if block_graphs:
            transfer_options.update(torch._inductor.list_mode_options("reduce-overhead"))
        transfer_options["emulate_precision_casts"] = True
    ep_enabled = parallel_dims is not None and parallel_dims.ep_enabled

    # PyTorch 2.12 fullgraph tracing captures scalar outputs without changing global Dynamo config.
    # The token count of every EP region changes from call to call, also where the rest of the model
    # compiles static (``compile_dynamic=False``, e.g. AR inference, whose CUDA graphs EP disables):
    # there automatic dynamic shapes (``None``) recompile once on a new count and then keep the count
    # symbolic, instead of recompiling for every count until the Dynamo limit.
    ep_compile_options: dict[str, Any] = dict(
        fullgraph=True, dynamic=True if config.compile_dynamic else None, options=compile_options or None
    )

    def ep_compile(fn: Callable[..., Any]) -> Callable[..., Any]:
        return torch.compile(fn, **ep_compile_options)

    # Under EP a MoE block cannot be compiled whole: the EP transport's dispatch and combine are not
    # traceable (https://github.com/pytorch/torchtitan/issues/1940). Around them, each MoE call
    # compiles as two regions: the routing before dispatch (``route_tokens``: padding mask, router,
    # top-k, combine weights, expert counts) and the local experts after it
    # (``ep_backends.local_experts``: local weight slices, grouped GEMMs, SwiGLU and, where the
    # transport hands them over, the row scores). The shared
    # expert compiles on its own, and so do the training forward's routing statistics
    # (``record_routing_stats``), which stay out of the routing region so an activation-checkpoint
    # recompute runs the forward's own routing graph. All are compiled functions, and the attention and RMSNorm
    # modules compile their forwards in place rather than behind ``OptimizedModule`` wrappers,
    # so every parameter keeps its name: the optimizers' name patterns (orthogonalization, weight decay,
    # Hyperball, shared-expert splitting) select the same parameters with and without EP.
    # The compiled callables live on this model's modules, so other models keep their own options or
    # eager execution; each starts from the original function, so applying this again does not nest
    # compiles.
    compiled_route_fn = compiled_local_experts_fn = compiled_shared_expert_fn = compiled_record_stats_fn = None
    compiled_static_capacity_experts_fn = None
    if ep_enabled:
        from cosmos_framework.parallelism.strategies.ep_backends import (
            local_experts,
            mark_routed_rows_unbacked,
            static_capacity_experts,
        )
        from cosmos_framework.parallelism.strategies.expert_parallel import ExpertParallelExperts

        compiled_route_fn = ep_compile(route_tokens)
        compiled_local_experts_fn = mark_routed_rows_unbacked(ep_compile(local_experts))
        # Sync-free HybridEP's SiLU experts on the static-capacity buffer: the same region, stopping SwiGLU
        # at the routed rows.
        compiled_static_capacity_experts_fn = ep_compile(static_capacity_experts)
        compiled_shared_expert_fn = ep_compile(run_shared_expert)
        compiled_record_stats_fn = ep_compile(record_routing_stats)

    for layer_id, block in model.model.layers.named_children():
        if ep_enabled and uses_moe(block):
            if isinstance(block, CheckpointWrapper):
                _block = block._checkpoint_wrapped_module
            else:
                _block = block

            # MoE + EP: compile the attention and RMSNorm modules, the MoE routing, the local
            # experts and the shared expert individually; the rest of the layer runs eagerly.
            for submod in _block.children():
                if isinstance(submod, Qwen3VLMoeTextSparseMoeBlock):
                    assert compiled_route_fn is not None and compiled_local_experts_fn is not None
                    assert compiled_shared_expert_fn is not None and compiled_record_stats_fn is not None
                    submod._route_fn = compiled_route_fn
                    experts = cast(native.NativeMoEExperts, submod.experts)
                    # The expert GEMMs are traced inside the local-experts region, not compiled on their own.
                    experts._run_experts = native._run_experts_grouped_mm
                    if isinstance(experts, ExpertParallelExperts):
                        transport = experts.transport
                        # Every EP transport: all_to_all and HybridEP.
                        transport.local_experts_fn = compiled_local_experts_fn
                        if hasattr(transport, "static_capacity_experts_fn"):
                            # HybridEP, whose sync-free dispatch hands the experts a static-capacity buffer.
                            transport.static_capacity_experts_fn = compiled_static_capacity_experts_fn
                    submod._shared_expert_fn = compiled_shared_expert_fn
                    submod._record_stats_fn = compiled_record_stats_fn
                else:
                    # Compile the Attention and RMSNorm forwards in place, keeping the modules and so their
                    # parameter names. ``nn.Module.compile`` would compile ``_call_impl``, a frame Dynamo
                    # skips under selective activation checkpointing's dispatch mode; a bound forward
                    # compiles like the functions above. Binding the class's forward each time keeps a
                    # second application from compiling the compiled forward.
                    # The class's forward is compiled unbound and bound as a method: ``copy.deepcopy``
                    # rebinds a method to the copied module, whereas a compiled bound method would keep
                    # calling the original module, and so its parameters, from every copy.
                    submod.forward = types.MethodType(ep_compile(type(submod).forward), submod)
            model.model.layers.register_module(layer_id, block)
            continue
        compiled_block = torch.compile(
            block,
            fullgraph=fullgraph,
            dynamic=False if forward_scope_capture else config.compile_dynamic,
            # Keep the ordinary model's original compilation settings.
            mode="reduce-overhead" if block_graphs else None,
            options=compile_options or None,
        )
        assert isinstance(compiled_block, nn.Module), "Compiling a decoder block must retain its module wrapper"
        compiled_block.forward = _route_transfer_compiled_forward(
            block,
            compiled_block.forward,
            dynamic=False if forward_scope_capture else config.compile_dynamic,
            transfer_options=transfer_options,
        )
        block = compiled_block
        model.model.layers.register_module(layer_id, block)


def apply_cp(
    model: nn.Module,
    parallel_dims: ParallelDims,
    *,
    dispatch_factory: Callable,
) -> nn.Module:
    """Install :class:`ContextParallelDispatch` on every attention layer.

    Walks the unified-MoT decoder stack and wraps each
    ``self_attn.dispatch_attention_fn`` with a CP-aware dispatcher that
    pre/post-pends Ulysses-style all-to-all communication around the
    inner attention.  The wrapper carries its own reference to
    ``cp_mesh`` (captured in :meth:`ContextParallelDispatch.__init__`),
    so the CP-aware dispatch path never has to read a mesh attribute
    off the attention module itself.

    Must run BEFORE :func:`apply_ac`, :func:`apply_compile`, and
    :func:`apply_fsdp` so the activation-checkpoint wrapper / compiled
    graph / FSDP unit each see the CP-aware dispatch in place; rewiring
    ``dispatch_attention_fn`` after compile would silently regress to
    the non-CP path inside the traced kernel.

    Args:
        model: The unified-MoT model whose
            ``model.model.layers[*].self_attn`` will be CP-wrapped.
        parallel_dims: Parallelism dims with ``cp_enabled`` already
            checked by the caller; ``cp_mesh`` is guaranteed non-``None``
            here because ``build_meshes`` populates it whenever
            ``cp_enabled``.
    """
    cp_mesh = parallel_dims.cp_mesh
    for _, block in model.model.layers.named_children():
        attn = block.self_attn
        # Ulysses scatters query heads across ranks; KV heads can be repeated for GQA.
        if attn.num_attention_heads % parallel_dims.cp != 0:
            raise ValueError(
                f"Query heads ({attn.num_attention_heads}) must be divisible by "
                f"CP (Context Parallelism) size ({parallel_dims.cp})."
            )
        attn.dispatch_attention_fn = dispatch_factory(
            cp_mesh,
            wrapped_dispatch=attn.dispatch_attention_fn,
        )
    return model


def apply_fsdp(
    model: nn.Module,
    parallel_dims: ParallelDims,
    mp_policy: MixedPrecisionPolicy | None = None,
) -> None:
    """
    Apply data parallelism (via FSDP2) to the model.

    Also registers each decoder block's ``reasoner_forward`` (used by the
    AR text-generation loop in ``unified_mot._impl_generate_reasoner_text``)
    as an FSDP2 forward-equivalent so its pre-forward unshard / post-forward
    reshard hooks fire on every call.  Without this registration the AR
    loop touches ``layer.input_layernorm.weight`` et al. while they are
    still ``DTensor`` shards and raises ``RuntimeError: aten.mul.Tensor:
    got mixed torch.Tensor and DTensor`` — the per-block companion to the
    top-level ``register_fsdp_forward_method(model, "generate_reasoner_text")``
    in ``parallelize_vfm_network``.

    The mesh comes from :func:`fsdp_mesh`, not ``parallel_dims.dp_mesh`` directly: the latter
    is 2-D even when ``dp_replicate == 1``, which silently puts a pure-FSDP run on FSDP2's
    HSDP path and pays a one-rank ``all_reduce`` per block per step.

    For CPU offload, each complete decoder block is materialized on the compute
    device immediately before it is wrapped. ``CPUOffloadPolicy`` then creates
    the FSDP-owned CPU-local shards before the next block is materialized, which
    bounds construction-time CUDA parameter memory to one decoder block.

    Args:
        model (nn.Module): The model to apply data parallelism to.
        parallel_dims (ParallelDims): The device mesh to use for data parallelism and expert parallel.
            Called whenever ``dp_enabled`` holds, which for training includes a single-rank
            ``(1, 1)`` mesh: the wrap is what installs ``mp_policy``, so it has to happen
            even where there is no cross-rank sharding to gain.
        parallel_dims.fsdp_separate_reasoner_mlp: wrap each block's ``mlp`` as a separate FSDP unit
            (see :class:`ParallelDims`).
        mp_policy (MixedPrecisionPolicy | None): Mixed-precision policy for each block's FSDP
            unit. ``None`` means FSDP2's default (no casting): the parameters are used for
            compute and gradient reduction in whatever dtype the module holds them. Pass a
            policy to keep the sharded parameters -- the ones the optimizer steps -- in a
            higher precision than the forward/backward, i.e. ``param_dtype`` is the compute
            (and all-gather) dtype and ``reduce_dtype`` the gradient-reduction dtype, which
            must match the dtype the module's parameters are stored in.
    """
    mesh = fsdp_mesh(parallel_dims)
    moe_dp_mesh = parallel_dims.moe_mesh["dp_shard"] if parallel_dims.ep_enabled else None
    num_separate_mlps = 0
    blocks = list(model.model.layers.children())
    block_limit = getattr(parallel_dims, "fsdp_cpu_offload_blocks", None)
    if block_limit is not None and block_limit > len(blocks):
        raise ValueError(f"Requested {block_limit} CPU-offloaded decoder blocks but the model has {len(blocks)}")
    if parallel_dims.fsdp_cpu_offload:
        log.info(f"Offloading {block_limit or len(blocks)}/{len(blocks)} FSDP decoder blocks to CPU between forwards")
    for block_index, block in enumerate(blocks):
        offload_block = parallel_dims.fsdp_cpu_offload and (block_limit is None or block_index < block_limit)
        # Backward starts with the last block, so resharding it after forward only makes its
        # pre-backward all-gather an exposed stall between the loss and the first backward kernel
        # (torchtitan applies the same exception). Keeping it gathered holds one block's full
        # parameters through the loss, below the backward-start peak where they are gathered
        # anyway. A no-grad forward (e.g. sampling) leaves it gathered until the next backward.
        # Inference never runs that backward, so the exception would only pin one block's full
        # parameters (~10 GiB/GPU on the largest checkpoints) for the whole job, crowding VAE decode
        # and forcing every other block's all-gather to free and re-allocate; inference therefore
        # reshards every block. CPU offload keeps the default because it exists to minimize device
        # memory.
        reshard_block_after_forward = (
            parallel_dims.fsdp_cpu_offload or parallel_dims.enable_inference_mode or block_index < len(blocks) - 1
        )
        if offload_block:
            parameters = list(block.parameters())
            meta_parameters = [parameter for parameter in parameters if parameter.is_meta]
            if meta_parameters:
                if len(meta_parameters) != len(parameters):
                    raise ValueError("FSDP CPU-offload blocks must be entirely meta or entirely materialized.")
                compute_device = torch.device(mesh.device_type)
                if compute_device.type == "cuda":
                    compute_device = torch.device("cuda", torch.cuda.current_device())
                _to_empty_preserving_buffers(block, device=compute_device, recurse=True)
        offload_policy = CPUOffloadPolicy() if offload_block else OffloadPolicy()

        # With EP, the experts are not FSDP units of their own: the block's unit holds them
        # in a second param group on the expert-FSDP mesh (EP owns dim 0, FSDP shards dim 2),
        # as torchtitan does. Nested units would sit inside the block's checkpoint wrapper,
        # where their FSDP hooks gather the experts inside the selectively checkpointed
        # region in the recompute but not always in the forward (the forward prefetches
        # them outside it), and torch rejects the mismatch in backward.
        ep_block = parallel_dims.ep_enabled and uses_moe(block)
        shard_placement_fn = _expert_shard_placement_fn(block, moe_dp_mesh) if ep_block else None

        if parallel_dims.fsdp_separate_reasoner_mlp:
            # Shard the reasoner MLP first: the block's own unit then excludes its
            # parameters, so a generator-only forward never gathers them.
            fully_shard(
                module=block.mlp,
                mesh=mesh,
                mp_policy=mp_policy or MixedPrecisionPolicy(),
                offload_policy=offload_policy,
                reshard_after_forward=True,
                shard_placement_fn=shard_placement_fn,
            )
            num_separate_mlps += 1

        fully_shard(
            module=block,
            mesh=mesh,
            mp_policy=mp_policy or MixedPrecisionPolicy(),
            offload_policy=offload_policy,
            reshard_after_forward=reshard_block_after_forward,
            shard_placement_fn=shard_placement_fn,
        )
        if ep_block:
            # Dispatch already sums expert gradients over EP ranks. Average them over the
            # full world rather than only over the smaller expert-FSDP group (which would
            # scale them by ep). The factor applies to every param group of the unit; the
            # dense groups average over dp_replicate * dp_shard == world_size by default,
            # so it leaves their average unchanged.
            for unit in (block.mlp, block) if parallel_dims.fsdp_separate_reasoner_mlp else (block,):
                unit.set_gradient_divide_factor(parallel_dims.world_size)
                # A factor that differs from a group's reduce-scatter size makes FSDP reduce with PREMUL_SUM,
                # which returns zeros for bf16 on torch 2.13 (nv26.06): those gradients are lost under a
                # bf16 reduce dtype. Groups that reduce-scatter therefore sum and divide afterwards. A
                # one-rank shard group (e.g. the experts with ep == world_size) only copies its gradient and
                # divides it by the factor there, so forcing SUM on it would divide a second time.
                for param_group in unit._get_fsdp_state()._fsdp_param_groups:
                    one_rank = param_group.mesh_info.shard_mesh_size == 1
                    # FSDP reduces in reduce_dtype, else in the gradients' dtype: the compute dtype, else the
                    # parameters' own. A group without trainable parameters reduces nothing.
                    trainable = [p.sharded_param for p in param_group.fsdp_params if p.sharded_param.requires_grad]
                    policy = param_group.mp_policy
                    reduce_dtype = (
                        policy.reduce_dtype or policy.param_dtype or trainable[0].dtype if trainable else None
                    )
                    # Other dtypes (fp16) always get FSDP's overflow pre/post scaling, whose product is the
                    # factor; a one-rank group also divides its copy by the factor, so it would divide twice.
                    if one_rank and reduce_dtype not in (None, torch.float32, torch.bfloat16):
                        raise ValueError(
                            f"Expert parallelism does not support FSDP gradient reduction in {reduce_dtype} on "
                            "one-rank shard groups (e.g. ep == world_size, or dp_shard == 1): FSDP would divide "
                            "their gradients by the world size twice. Reduce in float32 or bfloat16."
                        )
                    param_group.force_sum_reduction_for_comms = not one_rank

        setattr(block, "_fsdp_cpu_offloaded", offload_block)
        register_fsdp_forward_method(block, "reasoner_forward")

    if parallel_dims.fsdp_separate_reasoner_mlp:
        log.info(f"FSDP separate reasoner MLP: wrapped {num_separate_mlps} block.mlp units as separate FSDP units")

    # Set up explicit prefetching when EP is enabled, as D2H syncs
    # in EP could interfere with implicit prefetching in FSDP
    if not parallel_dims.ep_enabled:
        return

    # --- Explicit prefetch schedule (EP only) ---
    # Forward: while block[i] computes, prefetch block[i+1]'s parameters.
    blocks = list(model.model.layers)
    next_blocks = blocks[1:] + [None]

    # A block's unit also gathers its experts, so whole blocks are the only targets.
    for block, next_block in zip(blocks, next_blocks):
        if next_block is not None:
            block.set_modules_to_forward_prefetch([next_block])

    # Backward: while block[i] computes grads, prefetch block[i-1]'s params.
    reversed_blocks = list(reversed(list(model.model.layers)))
    prev_reversed_blocks = reversed_blocks[1:] + [None]

    for block, prev_block in zip(reversed_blocks, prev_reversed_blocks):
        if prev_block is not None:
            block.set_modules_to_backward_prefetch([prev_block])


def parallelize_unified_mot(
    model: nn.Module,
    parallel_dims: ParallelDims | None,
    compile_config: CompileConfig,
    ac_config: ActivationCheckpointingConfig,
    attention_io_layout: str = "sequence_sharded",
    mp_policy: MixedPrecisionPolicy | None = None,
    *,
    sequence_cp_installer: Callable,
    replicated_cp_installer: Callable,
    ep_backend_config: "ExpertParallelBackendConfig | None" = None,
) -> nn.Module:
    """Optimize the model using CP, FSDP, activation checkpointing, and torch.compile.

    Expert placement is installed first, then context parallelism (before AC / compile / FSDP),
    so the CP-aware ``dispatch_attention_fn`` is captured by every
    downstream wrapper.  FSDP reduces memory usage by sharding the model
    parameters across multiple GPUs.  Activation checkpointing reduces
    memory usage by selectively checkpointing only the outputs of each
    layer. Torch.compile compiles the model for faster training.

    Args:
        model: The unified MoT (typically ``omni_model.language_model``).
        parallel_dims: Device mesh / parallelism descriptor.
        compile_config: Compile switches (enabled, dynamic, autotune).
        ac_config: Selective activation-checkpointing policy. ``None`` falls
            back to the dataclass defaults (mode="selective", save the
            ``save_ops_regex`` ops, mode="full", save only the outputs of
            each transformer block).
        attention_io_layout: Tensor layout at the attention boundary under CP.
        mp_policy: FSDP2 mixed-precision policy, forwarded to :func:`apply_fsdp`.
            ``None`` keeps FSDP2's default of no casting.
        ep_backend_config: EP communication backend, forwarded to :func:`apply_ep`.

    """
    if parallel_dims is not None:
        apply_ep(model, parallel_dims, ep_backend_config)
    if parallel_dims is not None and parallel_dims.cp_enabled:
        if attention_io_layout == "sequence_sharded":
            sequence_cp_installer(model, parallel_dims)
        elif attention_io_layout == "replicated":
            replicated_cp_installer(model, parallel_dims)
        else:
            raise ValueError(f"Unsupported attention_io_layout={attention_io_layout!r}")
    apply_ac(model, ac_config)
    if compile_config.enabled:
        apply_compile(
            model,
            compile_config,
            parallel_dims=parallel_dims,
            fullgraph=not (parallel_dims is not None and parallel_dims.fsdp_separate_reasoner_mlp),
        )
    if ac_config.mode != "none" and ac_config.offload_to_cpu:
        for block in model.model.layers.children():
            offload_checkpoint_inputs(block, min_cgroup_memory_free_fraction=ac_config.min_cgroup_memory_free_fraction)
    if parallel_dims is not None and parallel_dims.dp_enabled:
        apply_fsdp(model, parallel_dims, mp_policy)
    return model


def apply_vfm_compile(model: torch.nn.Module, config: CompileConfig) -> None:
    """Apply torch.compile to the VFM encode/decode heads.

    The MoT-side ``compile_dynamic`` knob on ``CompileConfig`` intentionally
    does **not** propagate here.  The VFM encode/decode paths have no graph
    breaks and their input shapes are stable across a prompt, so we always
    trace them as a single dynamic graph (``fullgraph=True, dynamic=True``).
    This keeps AR inference (which sets ``compile_dynamic=False`` on MoT for
    shape-specialized kernels) from accidentally regressing the VFM compile.
    """

    inductor_options = {}
    if config.max_autotune_pointwise:
        inductor_options["max_autotune_pointwise"] = True
    if config.coordinate_descent_tuning:
        inductor_options["coordinate_descent_tuning"] = True

    # Whole-forward CUDA graphs (``cuda_graph_scope="forward"``) capture these heads inside the
    # recorded AR forward: per-region CUDA-graph trees cannot replay inside that capture, and a
    # symbolic-shape wrapper would stage host values through pinned memory that a replay later
    # reads after it is freed.  That scope therefore compiles the heads like the decoder blocks
    # (inductor only, static shapes); every other configuration keeps the dynamic single graph.
    forward_scope_capture = config.use_cuda_graphs and config.cuda_graph_scope == "forward"
    compile_options = {
        "fullgraph": True,
        "dynamic": not forward_scope_capture,
        "mode": "reduce-overhead" if (config.use_cuda_graphs and not forward_scope_capture) else None,
        "options": inductor_options or None,
    }

    model._encode_text = torch.compile(model._encode_text, **compile_options)
    model._encode_vision = torch.compile(model._encode_vision, **compile_options)
    model._encode_action = torch.compile(model._encode_action, **compile_options)
    model._decode_vision = torch.compile(model._decode_vision, **compile_options)
    model._decode_action = torch.compile(model._decode_action, **compile_options)
    return model


# Modules outside ``language_model`` that are worth recomputing rather than
# saving. ``apply_ac`` in ``parallelize_unified_mot`` only reaches the repeated
# decoder blocks, so anything named here would otherwise keep every
# intermediate activation alive from its forward until its backward.
#
# ``time_embedder``: its MLP is two ``[N, hidden]`` matmuls over *one row per
# noised token*, run under a float32 autocast. At the 45k-token-per-rank
# packing budgets used for multiview AV training that is ~0.6M rows, the
# ``nn.Linear`` output and the ``nn.SiLU`` output are ~8.8 GiB *each* in fp32,
# and several packs' worth are live at once across the microbatch. Recomputing
# them costs two small matmuls -- tens of milliseconds against a step measured
# in seconds.
_AC_MODULE_ATTRS = ("time_embedder",)


def apply_vfm_ac(model: torch.nn.Module, config: ActivationCheckpointingConfig) -> None:
    """Checkpoint the VFM-level modules listed in ``_AC_MODULE_ATTRS``, in place.

    The ``language_model`` blocks are handled separately by
    ``parallelize_unified_mot.apply_ac``; this covers what that pass cannot see.
    Attributes are optional because the heads they belong to are conditional --
    ``time_embedder`` only exists when ``config.vision_gen`` is set.
    """
    if config.mode == "none":
        return

    for attr in _AC_MODULE_ATTRS:
        module = getattr(model, attr, None)
        if module is None:
            continue
        setattr(model, attr, apply_ac_to_module(module, config))


def parallelize_vfm_network(
    model: torch.nn.Module,
    parallel_dims: ParallelDims | None,
    compile_config: CompileConfig,
    ac_config: ActivationCheckpointingConfig,
    attention_io_layout: str = "sequence_sharded",
    mp_policy: MixedPrecisionPolicy | None = None,
    *,
    sequence_cp_installer: Callable,
    replicated_cp_installer: Callable,
    sequence_execution_binder: Callable,
    ep_backend_config: "ExpertParallelBackendConfig | None" = None,
) -> torch.nn.Module:
    """Optimize the model using FSDP, CP, activation checkpointing, and torch.compile.

    FSDP reduces memory usage by sharding the model parameters across multiple GPUs.
    Activation checkpointing reduces memory usage by selectively checkpointing only
    the outputs of each layer. Torch.compile compiles the model for faster training.

    Args:
        model: The Cosmos3 VFM network.
        parallel_dims: Device mesh / parallelism descriptor. FSDP is applied whenever its
            ``dp_enabled`` holds, which for training includes a single-rank ``(1, 1)`` mesh
            -- at that degree the wrap buys no memory, but it is what installs ``mp_policy``,
            without which the parameters would be computed with in their storage dtype
            rather than cast down.
        compile_config: Compile switches (enabled, compiled_region, etc.).
        ac_config: Activation-checkpointing policy, typically
            ``OmniMoTModelConfig.activation_checkpointing``. Forwarded to
            ``parallelize_unified_mot`` for the decoder blocks, and applied here
            to the VFM-level modules in ``_AC_MODULE_ATTRS``.
        attention_io_layout: Tensor layout at the attention boundary under CP.
        mp_policy: FSDP2 mixed-precision policy applied to every FSDP unit (the
            per-decoder-layer ones inside ``parallelize_unified_mot`` and the root wrap
            here). ``None`` keeps FSDP2's default of no casting, i.e. compute and gradient
            reduction happen in the dtype the parameters are stored in. Pass
            ``MixedPrecisionPolicy(param_dtype=<compute dtype>, reduce_dtype=<param storage
            dtype>)`` to run a low-precision forward/backward over higher-precision
            parameters; the module must already hold its parameters in ``reduce_dtype``
            when this is called, since each FSDP unit records their dtype as it is built.
        ep_backend_config: EP communication backend, forwarded to ``parallelize_unified_mot``.
            ``None`` keeps the default ``all_to_all`` transport.
    """
    multiview_backend = getattr(model, "multiview_backend", None)
    if multiview_backend not in (None, "maskless") and attention_io_layout != "sequence_sharded":
        raise ValueError(
            f"Multiview Flex backend {multiview_backend!r} requires attention_io_layout='sequence_sharded'."
        )

    model.attention_io_layout = attention_io_layout
    if parallel_dims is not None and parallel_dims.cp_enabled:
        model.parallel_dims = parallel_dims

    sequence_execution_binder(model)

    model.language_model = parallelize_unified_mot(
        model.language_model,
        parallel_dims=parallel_dims,
        compile_config=compile_config,
        ac_config=ac_config,
        attention_io_layout=attention_io_layout,
        mp_policy=mp_policy,
        sequence_cp_installer=sequence_cp_installer,
        replicated_cp_installer=replicated_cp_installer,
        ep_backend_config=ep_backend_config,
    )
    apply_vfm_ac(model, ac_config)

    if compile_config.enabled and compile_config.compiled_region == "all":
        model = apply_vfm_compile(model, compile_config)

    if ac_config.mode != "none" and ac_config.offload_to_cpu:
        for attr in _AC_MODULE_ATTRS:
            module = getattr(model, attr, None)
            if module is not None:
                offload_checkpoint_inputs(
                    module, min_cgroup_memory_free_fraction=ac_config.min_cgroup_memory_free_fraction
                )

    if parallel_dims is not None and parallel_dims.dp_enabled:
        # Same mesh as the per-block wrapping in ``parallelize_unified_mot.apply_fsdp`` (see
        # ``fsdp_mesh``): the root and the blocks must agree, or one model ends up with a
        # mix of HSDP and pure-FSDP units whose gradient reductions differ.
        model = fully_shard(
            module=model,
            mesh=fsdp_mesh(parallel_dims),
            mp_policy=mp_policy or MixedPrecisionPolicy(),
        )

        # Make ``model.generate_reasoner_text(...)`` trigger the same
        # pre-forward unshard / post-forward reshard hooks that
        # ``model.forward(...)`` does.  Without this, the AR-loop
        # reasoner path (``Cosmos3VFMNetwork.generate_reasoner_text``)
        # accesses top-level submodules — ``language_model.model.embed_tokens``,
        # ``language_model.model.norm``, ``language_model.lm_head`` —
        # while their parameters are still ``DTensor`` shards.  Mixing
        # a plain ``input_ids`` tensor with a ``DTensor`` weight raises
        # ``aten.embedding.default: got mixed torch.Tensor and DTensor,
        # need to convert all torch.Tensor to DTensor before calling
        # distributed operators!`` from ``DTensor._op_dispatcher``.
        # ``register_fsdp_forward_method`` is the canonical PyTorch
        # API for opting non-``forward`` entry points (HF ``generate``,
        # custom AR loops, etc.) into FSDP2's unshard/reshard
        # lifecycle, so the AR loop sees fully-materialized weights
        # and standard tensor dispatch on every call.
        #
        # The per-decoder-layer FSDP units (each ``block`` in
        # ``language_model.model.layers``) carry their own params and are
        # handled by the companion
        # ``register_fsdp_forward_method(block, "reasoner_forward")`` in
        # ``parallelize_unified_mot.apply_fsdp``; together the two
        # registrations cover every FSDP-wrapped weight touched on the
        # AR path.
        register_fsdp_forward_method(model, "generate_reasoner_text")

    return model

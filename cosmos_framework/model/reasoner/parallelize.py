# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Activation checkpointing, ``torch.compile`` and FSDP2 for Cosmos3 VLM ``HFModel``s.

Hosts the single VLM-specific ``parallelize`` entry point used by
``vlm_model.VLMModel._init_vlm``.  Lives under ``model/reasoner/`` beside ``hf_model.py``
so the FSDP wrapping concern sits next to the model class it operates on
(mirroring the layout of ``model/mot/parallelize.py`` for the
MoT path).

Pure parallelism plumbing — :class:`~cosmos_framework.parallelism.mesh.ParallelDims`
and its meshes — stays in ``parallelism/mesh.py``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from functools import partial
from types import MethodType
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper as ptd_checkpoint_wrapper,
)
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.utils.checkpoint import (
    CheckpointPolicy,
    create_selective_checkpoint_contexts,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.configs.base.defaults.moe import MoEConfig
from cosmos_framework.configs.base.defaults.parallelism import (
    PRECISION_TO_TORCH_DTYPE,
    ParallelismConfig,
)
from cosmos_framework.model.reasoner.parallel_spec import ContextParallelBatchPolicy
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import (
    configure_moe_grouped_gemm,
)
from cosmos_framework.model.reasoner.qwen35_caption.parallel_spec import qwen35_fp32_decay_modules
from cosmos_framework.parallelism.mesh import ParallelDims, fsdp_mesh
from cosmos_framework.parallelism.strategies.fsdp import (
    ZERO_FILL_UNUSED_WHEN_ALL_REDUCE_IS_DEFERRED,
    prefetch_neighbor_blocks,
    shard_blocks_then_root,
)
from cosmos_framework.parallelism.vlm_context_parallel import (
    sequence_all_to_all_dtensor,
    shard_decoder_inputs,
)
from cosmos_framework.runtime.logging import log

if TYPE_CHECKING:
    from cosmos_framework.model.attention.flex.cudnn import FlexCudnnPlan

    # Annotations only: these functions read a model's attributes and never build or test for an ``HFModel``, so a
    # caller with its own wrapper (posttrain's native policies) does not import ``hf_model`` and what it imports.
    from cosmos_framework.model.reasoner.hf_model import HFModel

# (parent, attribute name, module) — the module currently registered at that slot, plus what
# is needed to swap in a replacement. Each pass in `parallelize` replaces the module with a
# wrapper around it (checkpoint wrapper, then OptimizedModule) and hands the updated slots on.
_BlockSlot = tuple[nn.Module, str, nn.Module]


def apply_cp(
    model: HFModel,
    group: dist.ProcessGroup,
    *,
    allow_multimodal: bool = False,
    compile_cp_mesh: DeviceMesh | None = None,
) -> None:
    """Attach context parallelism to the bound decoder attention and inputs."""
    spec = model.context_parallel_spec()
    if not (spec.fused_ce_enabled or spec.external_objective):
        raise ValueError("VLM CP requires fused weighted CE or a caller-declared external objective")
    if spec.fused_ce_enabled and spec.external_objective:
        raise ValueError("VLM CP cannot combine fused weighted CE with an external objective")
    if getattr(model.model, "_cosmos_cp_group", None) is not None:
        raise ValueError("VLM CP is already configured")
    config = spec.text_config
    if spec.require_default_rope and (config.rope_scaling or {}).get("rope_type", "default") != "default":
        raise NotImplementedError("This native CP integration requires default RoPE")
    size = dist.get_world_size(group)
    if config._attn_implementation != "cosmos":
        raise ValueError("VLM CP requires cosmos attention")
    if size not in (2, 4, 8, 16, 32, 64):
        raise NotImplementedError("VLM CP supports degrees 2, 4, 8, 16, 32 and 64")
    kv_heads = config.num_key_value_heads
    if config.num_attention_heads % size or config.num_attention_heads % kv_heads:
        raise ValueError("Query head count must be divisible by CP and by the KV head count")
    kv_repeats = max(1, size // kv_heads)
    if kv_heads * kv_repeats % size:
        raise ValueError("CP must evenly partition KV heads or replicate each KV head equally")
    if getattr(config, "attention_dropout", 0.0) != 0.0:
        raise ValueError("VLM CP requires attention_dropout=0")
    if not spec.attention_modules:
        raise ValueError("VLM CP requires explicit native decoder attention modules")

    if spec.keep_full_inputs:

        def shard_native_decoder_inputs(
            module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> tuple[tuple[Any, ...], dict[str, Any]]:
            if args or kwargs.get("input_ids") is not None:
                raise ValueError("CP expects native fused embeddings at decoder entry")
            if spec.decoder_packing_key is not None and kwargs.get(spec.decoder_packing_key) is None:
                raise ValueError("CP requires global native packed boundaries")
            if kwargs.get("past_key_values") is not None or kwargs.get("use_cache"):
                raise ValueError("CP does not support a KV cache")
            output = shard_decoder_inputs(kwargs, group, position_axes=spec.position_axes)
            if output.get("cache_position") is not None:
                raise ValueError("CP does not support explicit cache positions")
            return args, output

        spec.decoder.register_forward_pre_hook(shard_native_decoder_inputs, with_kwargs=True)
    setattr(model.model, "_cosmos_cp_group", group)
    if allow_multimodal and spec.fusion_module is not None:
        setattr(spec.fusion_module, "_cosmos_multimodal_cp_group", group)
    # The vision forward sees the complete row when the slice is deferred to decoder entry or to the
    # fusion module; each rank then encodes only the frames of its own token span.
    if spec.vision_module is not None and (
        spec.keep_full_inputs or (allow_multimodal and spec.fusion_module is not None)
    ):
        setattr(spec.vision_module, "_cosmos_cp_local_vision_group", group)
    # The audio forward merges audio into the complete row ahead of the decoder-entry slice, so it
    # likewise encodes only the clips of this rank's token span.
    if spec.keep_full_inputs and getattr(model.model, "sound_und_model", None) is not None:
        setattr(model.model, "_cosmos_cp_local_audio_group", group)
    # Balanced vision: the same complete row, but the row's frames are spread evenly over the group and
    # an all-to-all returns each visual token to its span. DeepStack towers keep span-local encoding.
    visual = getattr(spec.vision_module, "visual", None)
    if (
        getattr(spec.vision_module, "_cosmos_cp_local_vision_group", None) is group
        and visual is not None
        and not getattr(visual, "deepstack_visual_indexes", None)
    ):
        setattr(spec.vision_module, "_cosmos_cp_balanced_vision", True)
    for attention in spec.attention_modules:
        setattr(attention, "_cosmos_cp_group", group)
        if kv_repeats > 1:
            setattr(attention, "_cosmos_cp_kv_repeats", kv_repeats)
        if compile_cp_mesh is not None:
            setattr(attention, "_cosmos_cp_mesh", compile_cp_mesh)
    model.context_parallel_batch_policy = ContextParallelBatchPolicy(
        position_axes=spec.position_axes,
        allow_multimodal=allow_multimodal,
        keep_full_inputs=spec.keep_full_inputs,
        requires_packed=spec.requires_packed,
    )




def _moe_blocks(module: nn.Module) -> list[nn.Module]:
    """The MoE blocks under ``module`` that expert parallelism shards, in module order.

    A MoE block marks itself by naming the functions it calls around its experts in
    ``_ep_compiled_regions`` (``ExpertParallelRegionCompiler``): the reasoner's native sparse block, and
    Qwen3-VL-MoE's once ``patch_qwen3_vl_moe_grouped_mm_experts`` has patched it.
    """
    return [submodule for submodule in module.modules() if hasattr(submodule, "_ep_compiled_regions")]


def apply_ep(model: HFModel, parallel_dims: ParallelDims, parallelism_config: ParallelismConfig) -> None:
    """Shard every MoE block's experts over the EP mesh and route their tokens through an EP transport.

    Runs first in :func:`parallelize`, before the checkpoint and compile wrappers. Every rank walks
    the same module tree, so the experts modules are numbered alike on all ranks of an EP group.
    """
    # Imported here: the EP transports import Triton kernels that dense runs need not load.
    from cosmos_framework.parallelism.strategies.ep_backends import expert_parallel_backend_config
    from cosmos_framework.parallelism.strategies.expert_parallel import parallelize_experts

    moe_blocks = _moe_blocks(model.model)
    if not moe_blocks:
        raise ValueError(
            f"Expert parallelism needs MoE decoder blocks, but {type(model.model).__name__} has none; "
            "set expert_parallel_shard_degree=1"
        )
    if any(block.experts.top_k >= block.experts.gate_up_proj.shape[0] for block in moe_blocks):  # [E,2I,D], unsharded
        # Routing every token to every expert selects with a plain top-k that the compiled routing region fails to
        # compile under dynamic shapes, and no recipe routes that way. Eager EP could run it but is refused too,
        # so the rule does not depend on whether the model is compiled.
        raise ValueError(
            "Expert parallelism needs each token routed to fewer experts than there are (num_experts_per_tok < "
            "num_experts); set expert_parallel_shard_degree=1"
        )
    parallelize_experts(moe_blocks, parallel_dims.moe_mesh["ep"], expert_parallel_backend_config(parallelism_config))
    log.info(f"parallelize: expert parallelism applied to {len(moe_blocks)} MoE block(s)")


def _collect_repeated_blocks(inner: nn.Module) -> tuple[list[_BlockSlot], set[str]]:
    """Collect the repeated transformer blocks by their ORIGINAL type name.

    Matches ``inner._no_split_modules`` — the decoder layers (+ vision blocks for
    VLMs, e.g. Qwen3-VL ``visual.blocks``). MUST run before any ``fully_shard``
    call: ``fully_shard`` mutates each block's ``__class__`` to a dynamically
    created ``FSDP<OrigName>`` type, after which the typename match finds nothing.
    :func:`apply_ac` replaces each block with a ``CheckpointWrapper``, which also
    defeats the typename match, so this runs exactly ONCE per ``parallelize`` and the
    resulting list is threaded through the later passes.

    ``_no_split_modules`` is unioned over the root AND every submodule, mirroring
    ``PreTrainedModel._get_no_split_modules``. Composite VLMs declare it on the sub-model
    that owns the blocks rather than on the root they are assembled into — Nemotron-3-Dense-VL
    declares it only on its nested ``Siglip2VisionTransformer``, so a root-only lookup would
    find nothing for that family.

    A name match alone is NOT enough to make a module a block. HF's attribute means "never
    split these types across devices under ``device_map``", so a declaration legitimately
    names singletons — embeddings, pooling heads, projectors — beside the repeated layers.
    Treating a singleton as a block is wasted work at best, and ``fully_shard``-ing one breaks
    any parent that reads its parameters outside the child's ``forward``, where FSDP has
    already resharded them. So a match is kept only when it is a child of an ``nn.ModuleList``
    — the shape every supported family uses for its repeated layers, and one that still holds
    for a single-layer config where an "appears more than once" test would collect nothing.

    Returns ``(parent, attr_name, block)`` triples — the parent and attribute name are
    what :func:`apply_ac` needs to swap in the checkpoint wrapper — plus the
    ``_no_split_modules`` names (reported in :func:`apply_ac`'s no-blocks raise so a
    misconfiguration is visible).
    """
    no_split_names: set[str] = set()
    for module in inner.modules():
        no_split_names.update(getattr(module, "_no_split_modules", None) or [])
    collected: list[_BlockSlot] = []
    for name, module in inner.named_modules():
        if type(module).__name__ not in no_split_names:
            continue
        # rpartition splits the dotted path into owner + attribute; get_submodule("") returns
        # inner itself, which the ModuleList check below then rejects — a module registered
        # directly on the root is a singleton, not one of a repeated stack.
        parent_path, _, attr_name = name.rpartition(".")
        parent = inner.get_submodule(parent_path)
        if not isinstance(parent, nn.ModuleList):
            continue
        collected.append((parent, attr_name, module))
    return collected, no_split_names


def _replace_blocks(slots: list[_BlockSlot], transform: Callable[[nn.Module], nn.Module]) -> list[_BlockSlot]:
    """Swap each slot's module for ``transform(module)`` and return the updated slots.

    Shared by :func:`apply_ac` and :func:`apply_compile` so both wrap-and-re-register the
    same way, and so the slot list handed to the next pass always points at the module that
    is actually registered in the tree.
    """
    replaced: list[_BlockSlot] = []
    for parent, attr_name, module in slots:
        replacement = transform(module)
        # register_module, not setattr: nn.ModuleList children are keyed by the stringified
        # index ("0", "1", ...), which is not a settable attribute.
        parent.register_module(attr_name, replacement)
        replaced.append((parent, attr_name, replacement))
    return replaced


def _resolve_reduce_dtype(parallelism_config: ParallelismConfig) -> torch.dtype:
    """Resolve ``MixedPrecisionPolicy.reduce_dtype`` for the gradient reduce-scatter.

    ``fsdp_reduce_dtype`` wins when set; ``None`` falls back to ``fsdp_master_dtype`` so
    the reduction happens in the master-parameter dtype.

    Letting the two differ is safe: FSDP2's ``foreach_reduce`` casts the reduce-scatter
    output back to the sharded parameter's dtype before assigning ``.grad``
    (``_to_dtype_if_needed(reduce_output, orig_dtype)``), so a lower ``reduce_dtype``
    changes only the collective and its staging buffer, not the master copy the optimizer
    steps on.
    """
    return PRECISION_TO_TORCH_DTYPE[parallelism_config.fsdp_reduce_dtype or parallelism_config.fsdp_master_dtype]


def _collect_ignored_audio_params(model: HFModel) -> set[nn.Parameter]:
    """Return immutable audio parameters that must stay outside FSDP.

    Frozen artifact-backed audio parameters stay replicated, while trainable
    encoder parameters remain FSDP-managed. The projector stays in the raw HF root
    even when it is frozen, matching the existing vision merger/projector
    lifecycle and keeping checkpoint tensor layouts uniform.
    """
    if not model.sound_und:
        return set()
    return {parameter for parameter in model.model.sound_und_model.encoder.parameters() if not parameter.requires_grad}


def _whole_encoder_units(model: HFModel) -> list[nn.Module]:
    """Return the encoder modules ``fsdp_whole_encoders`` wraps as one FSDP unit each.

    Each unit must be the module the model actually calls, because FSDP2 unshards a unit's
    parameters in that module's own forward hooks: the vision tower (``model.visual``, called
    once per step on every rank, with a dummy image on text-only batches) and the sound encoder
    (``sound_und_model.encoder``, which the no-audio path calls directly in
    ``audio/adapters.py::_encoder_dummy_zero``). The sound projector stays in the root unit, as
    in the per-layer layout. A sound encoder without trainable parameters is left out: its
    frozen parameters already stay outside FSDP (:func:`_collect_ignored_audio_params`).

    Qwen3.5 is refused: it calls its vision tower zero, one or two times per step depending on
    the modalities, which a separately wrapped tower would turn into mismatched collectives.
    """
    if model.hf_config.model_type == "qwen3_5":
        raise ValueError("fsdp_whole_encoders does not support Qwen3.5, whose vision calls vary per step")
    inner = model.model
    units: list[nn.Module] = []
    visual = getattr(getattr(inner, "model", None), "visual", None)
    if visual is not None:
        units.append(visual)
    if model.sound_und:
        encoder = inner.sound_und_model.encoder
        if any(parameter.requires_grad for parameter in encoder.parameters()):
            units.append(encoder)
    if not units:
        raise ValueError("fsdp_whole_encoders is set, but the model has no vision tower or trainable sound encoder")
    return units


def _reshard_after_forward_without_grad(module: nn.Module, args: tuple[Any, ...]) -> None:
    """Forward pre-hook for an FSDP unit kept gathered from forward to backward (a whole encoder, or the last decoder
    layer under expert parallelism): reshard after forward only when no backward can follow.

    With grad enabled (training) the unit stays gathered until its backward, which needs the same full weights and would
    otherwise gather them a second time. Without grad (validation) nothing would free them before the next backward,
    since FSDP2 reshards a unit that keeps its weights after forward only in post-backward.
    """
    cast(FSDPModule, module).set_reshard_after_forward(not torch.is_grad_enabled(), recurse=False)


def _compile_kwargs(compile_config: CompileConfig) -> dict[str, Any]:
    """Build torch.compile options from the compile configuration."""
    options: dict[str, bool] = {}
    if compile_config.max_autotune_pointwise:
        options["max_autotune_pointwise"] = True
    if getattr(compile_config, "emulate_precision_casts", False):
        options["emulate_precision_casts"] = True
    if compile_config.coordinate_descent_tuning:
        options["coordinate_descent_tuning"] = True
    return {
        "fullgraph": False,
        "dynamic": compile_config.compile_dynamic,
        "options": options or None,
    }


def _apply_selective_ac(module: nn.Module, ac: ActivationCheckpointingConfig) -> nn.Module:
    """Apply per-op selective activation checkpointing to ``module``.

    Mirrors ``parallelize_unified_mot._apply_selective_ac``: ops whose name matches
    ``save_ops_regex`` are saved, everything else is recomputed.
    """
    save_ops_regex = [re.compile(pattern) for pattern in ac.save_ops_regex]

    def _get_custom_policy():
        def wrapped_policy(ctx, func, *args, **kwargs) -> CheckpointPolicy:
            op_name = getattr(func, "__name__", str(func))
            if any(pattern.search(op_name) for pattern in save_ops_regex):
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.MUST_RECOMPUTE

        return wrapped_policy

    return ptd_checkpoint_wrapper(
        module,
        context_fn=lambda: create_selective_checkpoint_contexts(_get_custom_policy()),
        preserve_rng_state=ac.preserve_rng_state,
        determinism_check=ac.determinism_check,
    )


def _apply_full_ac(module: nn.Module, ac: ActivationCheckpointingConfig) -> nn.Module:
    """Apply full activation checkpointing to ``module``."""
    return ptd_checkpoint_wrapper(
        module,
        preserve_rng_state=ac.preserve_rng_state,
        determinism_check=ac.determinism_check,
    )


def _apply_ac_to_transformer_block(module: nn.Module, ac: ActivationCheckpointingConfig) -> nn.Module:
    if ac.mode == "full":
        return _apply_full_ac(module, ac)
    elif ac.mode == "selective":
        return _apply_selective_ac(module, ac)
    else:
        raise ValueError(f"Invalid AC mode: {ac.mode}.")


def apply_ac(model: HFModel, ac: ActivationCheckpointingConfig) -> list[_BlockSlot]:
    """Wrap each repeated transformer block in a ``CheckpointWrapper``, if enabled.

    Owns activation checkpointing for the VLM path, replacing HF's
    ``gradient_checkpointing_enable``. Same strategy as the MoT path
    (``parallelize_unified_mot.apply_ac``): the block is swapped for a
    ``ptd_checkpoint_wrapper`` around itself, re-registered under its original attribute
    name so the module tree keeps its shape.

    Why not HF's API. ``GradientCheckpointingLayer.__call__`` invokes the checkpoint from
    INSIDE the block, so the only place left to hang ``torch.compile`` is
    ``_compiled_call_impl``, i.e. inside the checkpoint. That nesting makes the eager
    checkpoint machinery compare its own saved tensors against a separately-traced
    recompute, tripping ``_CheckpointFrame.check_recomputed_tensors_match`` with
    ``CheckpointError: Recomputed values ... have different metadata``. It surfaced in the
    Qwen3-VL vision blocks (``saved dtype: bfloat16`` vs ``recomputed dtype: float32``),
    where ``apply_rotary_pos_emb_vision`` round-trips q/k through float32 and the two
    tracing contexts disagree about which dtype to save; ``Qwen3VLTextRMSNorm`` has the same
    float32 round-trip shape, so restricting compile to one model path would only relocate it.
    A module wrapper inverts the nesting for free: :func:`apply_compile` compiles the
    WRAPPER, so the ``checkpoint`` call is inside the traced region where Dynamo lowers it
    to the activation-checkpoint higher-order op and the compiler owns forward and recompute
    together (Note: [torch.compile and checkpoint] in ``torch/utils/checkpoint.py``).

    It also puts FSDP2's forward hooks OUTSIDE the checkpoint, since :func:`apply_fsdp`
    shards this wrapper (or the compiled wrapper around it, never the block within).
    HF checkpoints ``__call__`` precisely to keep the hooks inside
    (forcing a re-all-gather on recompute); here the backward pre-hook has already
    re-all-gathered by the time the recompute runs, so the collective is not repeated and
    one fewer opaque region sits inside the compiled graph.

    ``CheckpointWrapper`` is transparent to the checkpoint/resume path: its state_dict hooks
    strip ``_checkpoint_wrapped_module.`` on save and re-add it on load, and
    ``safetensors_loader.load_vlm_model`` strips the same prefix itself.

    Two behaviours HF's ``GradientCheckpointingLayer.__call__`` supplied are dropped, both
    harmless here: its ``self.training`` gate (non-reentrant checkpoint is a passthrough
    when grad is disabled, so eval only pays the wrapper call) and its ``use_cache`` /
    ``past_key_values`` sanitization (``HFModel.forward`` already pins
    ``use_cache=False``).

    ``ptd_checkpoint_wrapper`` defaults to ``CheckpointImpl.NO_REENTRANT``. Native block
    output interfaces are prepared by the model integration before the first execution;
    the parallelization passes only own checkpointing, compilation and FSDP wrapping.

    Args:
        model: HFModel whose ``model._no_split_modules`` blocks (decoder layers + vision
               blocks for VLMs) are wrapped in place.
        ac:    AC policy (``VLMModelConfig.activation_checkpointing``).

    Returns:
        The block slots the later passes must operate on — holding the checkpoint wrappers
        when AC is enabled, the original blocks when ``mode == "none"``.

    Raises:
        ValueError: No repeated blocks are discoverable. Checked BEFORE the ``mode == "none"``
                    early return, so it gates every run rather than only AC-enabled ones: the
                    declaration this depends on is the same one :func:`apply_compile` and
                    :func:`apply_fsdp` need, so a run that gets past here uncheckpointed would
                    also be uncompiled and sharded as one flat group. Being the first pass in
                    :func:`parallelize` makes this the single startup gate for all three.
    """
    collected, no_split_names = _collect_repeated_blocks(model.model)

    if not collected:
        raise ValueError(
            f"No repeated blocks were found to wrap (_no_split_modules={no_split_names!r} on "
            f"{type(model.model).__name__}); declare _no_split_modules on the model, naming the "
            "repeated layer types. Only nn.ModuleList children qualify, so a declaration that "
            "names solely singletons (embeddings, pooling heads) also lands here. This is "
            "fatal for every activation_checkpointing.mode, 'none' included: the same missing "
            "declaration leaves apply_compile with nothing to compile and apply_fsdp sharding "
            "the root as one flat parameter group for the whole model."
        )

    if ac.mode == "none":
        return collected

    def wrap(block: nn.Module) -> nn.Module:
        return _apply_ac_to_transformer_block(block, ac)

    self_checkpointed: list[nn.Module] = []
    wrapped = _replace_blocks(collected, wrap)
    log.info(
        f"parallelize: {ac.mode} activation checkpointing applied to {len(wrapped) - len(self_checkpointed)} block(s)"
        + (f"; {len(self_checkpointed)} left to their loop's own checkpointing" if self_checkpointed else "")
    )
    return wrapped


def _qwen_decoder_checkpoint_forward(self: CheckpointWrapper, *args: Any, **kwargs: Any) -> Any:
    """Checkpoint a Qwen decoder block using a decoder-specific code object."""
    return self.checkpoint_fn(self._checkpoint_wrapped_module, *args, **kwargs)


def _qwen_vision_checkpoint_forward(self: CheckpointWrapper, *args: Any, **kwargs: Any) -> Any:
    """Checkpoint a Qwen vision block with a vision-only Dynamo code object.

    ``args[0]`` is the flat patch stream [N,D]. All VLM checkpoint wrappers use
    non-reentrant checkpointing, whose ``CheckpointWrapper.forward`` calls this
    configured function directly. Keeping the call here preserves full/selective
    checkpoint policies without tracing the shared PyTorch forward code object.
    """
    return self.checkpoint_fn(self._checkpoint_wrapped_module, *args, **kwargs)


# Replaces transformers 4.57.x Qwen3OmniMoeAudioAttention.forward in
# modeling_qwen3_omni_moe.py. Recheck this copy and the length bound when HF changes it.
def _qwen3_omni_audio_attention_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,  # [N_audio,D]
    cu_seqlens: torch.Tensor | None = None,  # [N_segments+1]
    attention_mask: torch.Tensor | None = None,
    **kwargs: Any,
) -> torch.Tensor:  # [N_audio,D]
    """Use the encoder's fixed chunk bound for compiled FlashAttention varlen calls."""
    if cu_seqlens is None:
        raise ValueError("Qwen3-Omni audio attention requires packed sequence boundaries")
    seq_length = hidden_states.shape[0]
    query_states = self.q_proj(hidden_states).reshape(seq_length, self.num_heads, -1)  # [N_audio,H,D_head]
    key_states = self.k_proj(hidden_states).reshape(seq_length, self.num_heads, -1)  # [N_audio,H,D_head]
    value_states = self.v_proj(hidden_states).reshape(seq_length, self.num_heads, -1)  # [N_audio,H,D_head]
    query_states = query_states.transpose(0, 1).unsqueeze(0)  # [1,H,N_audio,D_head]
    key_states = key_states.transpose(0, 1).unsqueeze(0)  # [1,H,N_audio,D_head]
    value_states = value_states.transpose(0, 1).unsqueeze(0)  # [1,H,N_audio,D_head]
    # FSDP can lift fixed module integers into symbols. Keep only the token axis
    # dynamic: symbolic head axes can create self-referential FA2 backward copies
    # in Inductor. These annotations retain guards for each model's head geometry.
    torch._dynamo.mark_static(query_states, 1)
    torch._dynamo.mark_static(query_states, 3)
    max_seqlen: int = self._cosmos_compile_max_seqlen
    attn_output, _ = ALL_ATTENTION_FUNCTIONS["flash_attention_2"](
        self,
        query_states,
        key_states,
        value_states,
        attention_mask=attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        cu_seq_lens_q=cu_seqlens,
        cu_seq_lens_k=cu_seqlens,
        max_length_q=max_seqlen,
        max_length_k=max_seqlen,
        is_causal=False,
        **kwargs,
    )  # [1,N_audio,H,D_head]
    attn_output = attn_output.reshape(seq_length, -1).contiguous()  # [N_audio,D]
    return self.out_proj(attn_output)  # [N_audio,D]




def apply_compile(
    slots: list[_BlockSlot], compile_config: CompileConfig | None, *, expert_parallel: bool = False
) -> list[_BlockSlot]:
    """Compile the checkpoint-wrapped blocks before sharding them."""
    if compile_config is None or not compile_config.enabled:
        return slots

    compile_kwargs = _compile_kwargs(compile_config)
    compiled_count = 0
    ep_compiler = None
    if expert_parallel:
        from cosmos_framework.parallelism.strategies.expert_parallel import (
            ExpertParallelRegionCompiler,
        )

        ep_compiler = ExpertParallelRegionCompiler(dynamic=compile_kwargs["dynamic"], options=compile_kwargs["options"])

    def compile_block(block: nn.Module) -> nn.Module:
        nonlocal compiled_count
        decoder: nn.Module = block._checkpoint_wrapped_module if isinstance(block, CheckpointWrapper) else block
        if ep_compiler is not None and _moe_blocks(decoder):
            ep_compiler.compile_layer(decoder)
            compiled_count += 1
            return block
        block_type = type(decoder).__name__
        audio_flash = False
        if block_type == "Qwen3OmniMoeAudioEncoderLayer":
            attention = getattr(decoder, "self_attn")
            if attention.config._attn_implementation == "flash_attention_2":
                from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import _get_feat_extract_output_lengths

                audio_flash = True
                config = attention.config
                chunk_size = config.n_window * 2
                if chunk_size <= 0 or config.n_window_infer < chunk_size:
                    raise ValueError("Qwen3-Omni audio compile needs positive encoder windows")
                # Match the output length HF uses to build the packed audio mask. HF's
                # attention grouping spans at most n_window_infer/chunk_size chunks.
                # Compute the Python integer before tracing the audio block.
                full_chunk_length = torch.tensor([chunk_size])  # [1]
                full_chunk_output_length = _get_feat_extract_output_lengths(full_chunk_length)  # [1]
                tokens_per_chunk = int(full_chunk_output_length[0])
                max_seqlen = tokens_per_chunk * (config.n_window_infer // chunk_size)
                setattr(attention, "_cosmos_compile_max_seqlen", max_seqlen)
                attention.forward = MethodType(_qwen3_omni_audio_attention_forward, attention)
        if isinstance(block, CheckpointWrapper):
            # Every stock CheckpointWrapper uses the same forward code object, which
            # Dynamo uses to cache compiled variants. Qwen vision passes [N,D] while
            # text passes [B,T,D], so sharing that cache causes rank-mismatch guards
            # and makes the two paths compete for one recompile budget. Bind distinct
            # but equivalent forwards: each path gets its own cache, while all its
            # layers share variants and retain the configured checkpoint function.
            # Other model families (and those audio blocks) keep the stock wrapper forward.
            if block_type in {"Qwen3VLVisionBlock", "Qwen3VLMoeVisionBlock"}:
                block.forward = MethodType(_qwen_vision_checkpoint_forward, block)
            elif block_type in {"Qwen3VLTextDecoderLayer", "Qwen3VLMoeTextDecoderLayer"}:
                block.forward = MethodType(_qwen_decoder_checkpoint_forward, block)
        # CheckpointWrapper forwards this model-owned policy from the native decoder.
        block_kwargs = dict(compile_kwargs, fullgraph=getattr(block, "_compile_fullgraph", compile_kwargs["fullgraph"]))
        if audio_flash:
            # Fail if attention or another part of the audio block leaves the graph.
            block_kwargs["fullgraph"] = True
        compiled_count += 1
        return torch.compile(block, **block_kwargs)

    compiled = _replace_blocks(slots, compile_block)
    log.info(
        f"parallelize: torch.compile applied to {compiled_count} block(s) "
        f"(dynamic={compile_kwargs['dynamic']}, options={compile_kwargs['options']})"
    )
    return compiled


def apply_fsdp(
    model: HFModel,
    slots: list[_BlockSlot],
    parallel_dims: ParallelDims,
    parallelism_config: ParallelismConfig,
    precision: str,
) -> None:
    """Apply FSDP2 to an HFModel in-place.

    Uses torch.distributed.fsdp.fully_shard (FSDP2).  Each transformer block is
    sharded individually for fine-grained memory savings; the outer model is then
    wrapped to cover remaining parameters (embeddings, layer norms, lm_head).

    Supported architectures:
    - Language models: ``inner.model.layers`` (standard HF LLM structure)
    - Vision-language models: additionally ``inner.visual.blocks`` (Qwen3-VL)

    No-op only when there is no data-parallel axis at all (single process). Replicate-only
    (``dp_replicate > 1, dp_shard == 1``) is handled here rather than by a separate DDP path:
    :func:`fsdp_mesh` hands over the 2-D mesh, ``fully_shard`` reads a 2-D mesh as HSDP, and a
    shard dim of size 1 makes each rank's "shard" the whole parameter while gradients are
    all-reduced over the replicate dim — DDP semantics through the FSDP2 machinery.

    Preferred over wrapping in DDP because everything downstream keeps working unchanged:
    parameters stay ``DTensor``s (so ``safetensors_loader`` and DCP see one layout in every
    parallelism mode), and the ``MixedPrecisionPolicy`` below still casts parameters to
    ``precision`` for compute and reduces gradients in ``fsdp_reduce_dtype``, which plain DDP
    would not do without extra hooks. The cost is that FSDP2 still runs its all-gather on the
    one-rank shard group, i.e. one copy of each parameter group per step that a DDP wrapper
    would not pay.

    Args:
        model:              HFModel instance (``model`` attribute must be on meta or CPU device).
        slots:              The units to shard individually, as returned by
                            :func:`apply_compile` — outermost first: ``OptimizedModule`` when
                            compiled, else the ``CheckpointWrapper`` under AC, else the raw
                            block. Sharding the OUTERMOST wrapper is what keeps FSDP's
                            forward hooks outside both the compiled region and the
                            checkpoint; see :func:`apply_compile` and :func:`apply_ac`.
        parallel_dims:      ParallelDims with meshes already built via
                            :meth:`ParallelDims.build_meshes`.
        parallelism_config: Source of the gradient-reduction dtype threaded to
                            ``MixedPrecisionPolicy.reduce_dtype``: ``fsdp_reduce_dtype``
                            when set, else ``fsdp_master_dtype``, which is also the dtype
                            HFModel meta-init stored the sharded params in (see
                            :func:`_resolve_reduce_dtype`). With ``fsdp_whole_encoders``,
                            each encoder is one unit instead of one per layer (see
                            :func:`_whole_encoder_units`).
        precision:          FSDP MixedPrecisionPolicy parameter dtype
                            (``"bfloat16"``, ``"float16"``, or ``"float32"``).
    """
    if not parallel_dims.dp_enabled:
        # ``precision`` is normally delivered through MixedPrecisionPolicy, which
        # only gets attached by ``fully_shard`` below. Returning here leaves the
        # network in whatever dtype the checkpoint loaded as -- fp32 for a
        # Qwen3-VL base -- so every matmul dispatches to SIMT fp32 CUTLASS
        # kernels instead of tensor cores. On a GB300 that measured 3.97ms
        # against 0.14ms for the same bf16 GEMM, and fp32 ``aten::mm`` accounted
        # for 89% of training CUDA time. Multi-GPU runs never saw it because
        # dp_shard > 1 attaches the policy.
        #
        # Cast the FROZEN parameters to the configured compute dtype. Trainable
        # parameters are deliberately untouched so optimizer state keeps the
        # precision it was built with, which mirrors what MixedPrecisionPolicy
        # does for master weights.
        target_dtype = PRECISION_TO_TORCH_DTYPE[precision]
        converted = 0
        with torch.no_grad():
            for parameter in model.parameters():
                if (
                    not parameter.requires_grad
                    and parameter.dtype.is_floating_point
                    and parameter.dtype != target_dtype
                ):
                    parameter.data = parameter.data.to(target_dtype)
                    converted += 1
        log.info(
            f"parallelize: no data-parallel axis — skipping FSDP2 wrapping; cast "
            f"{converted} frozen parameters to {precision} so the compute dtype "
            f"still matches the configured precision"
        )
        return

    # ``fsdp_reduce_dtype`` overrides the gradient-reduction dtype; ``None`` follows the
    # master dtype, so the reduced gradient lands in the dtype of the shard it writes back
    # into -- the shard the optimizer steps, and the dtype HFModel meta-init stored it in.
    param_dtype = PRECISION_TO_TORCH_DTYPE[precision]
    reduce_dtype = _resolve_reduce_dtype(parallelism_config)

    inner = model.model

    # Qwen3.5 FP32-decay units are sharded BEFORE their parent decoder blocks, under their own
    # fp32 policy, so the block wrap below groups everything except them. They sit on the same
    # mesh :func:`shard_blocks_then_root` selects (2-D for HSDP, 1-D for pure FSDP; in the overlay
    # design cp does NOT fold into the FSDP shard axis — cp/cfgp are handled by separate meshes).
    fp32_mesh = fsdp_mesh(parallel_dims)
    for module in qwen35_fp32_decay_modules(inner):
        fully_shard(
            module,
            mesh=fp32_mesh,
            mp_policy=MixedPrecisionPolicy(
                param_dtype=torch.float32, reduce_dtype=torch.float32, cast_forward_inputs=False
            ),
        )
    # Qwen3.5 can invoke vision zero, one or two times for text/image/video mixtures.
    # Keep its vision parameters in the always-entered root unit so modality choice
    # cannot change the sequence of FSDP collectives across ranks.
    model_type = model.hf_config.model_type
    root_vision_blocks = set(inner.model.visual.blocks) if model_type == "qwen3_5" else set()

    # Blocks first, root last: fully_shard groups a module's parameters EXCEPT those an
    # earlier call on a submodule already claimed, so sharding the root first would absorb every
    # block into one flat group — one all-gather for the whole model, no layer-by-layer overlap.
    # reversed() covers nesting only, NOT sibling order (FSDP2 prefetches on runtime
    # post-forward order, not wrap order): _collect_repeated_blocks walks named_modules
    # pre-order, so reversing shards a collected block before any collected ANCESTOR of it —
    # which unioning _no_split_modules across submodules makes reachable.
    # Iterating the list threaded down from parallelize (not re-scanning by typename) is
    # required: the AC and compile passes replaced each block with a wrapper, and fully_shard
    # swaps each block's __class__ as it goes — any of those defeats a typename match (see
    # _collect_repeated_blocks).
    blocks = [block for _, _, block in reversed(slots) if block not in root_vision_blocks]
    # With EP, the experts are not FSDP units of their own: the decoder block's unit holds them in a
    # second parameter group on the expert-FSDP mesh (EP owns dim 0, FSDP shards dim 2), as the MoT
    # path does.
    expert_placements: dict[nn.Module, Callable[[nn.Parameter], Any]] = {}
    if parallel_dims.ep_enabled:
        from cosmos_framework.parallelism.strategies.expert_parallel import (
            average_expert_gradients_over_world,
            expert_shard_placement_fn,
        )

        for block in blocks:
            if moe_blocks := _moe_blocks(block):
                expert_placements[block] = expert_shard_placement_fn(
                    [moe_block.experts for moe_block in moe_blocks], parallel_dims.moe_mesh
                )
    ignored_audio_params = _collect_ignored_audio_params(model)
    if parallelism_config.fsdp_whole_encoders:
        # Each encoder as one unit, wrapped before its blocks would be: the unit claims all of its
        # parameters, so its blocks are dropped from the per-layer wrap below. Same mesh and
        # precision as every other unit (sharded over dp_shard). In training each unit stays
        # gathered from its forward to its backward, so each encoder costs one all-gather and one
        # gradient reduction per step, for its full compute-dtype weights held through the decoder
        units = _whole_encoder_units(model)
        for unit in units:
            fully_shard(
                unit,
                mesh=fsdp_mesh(parallel_dims),
                mp_policy=MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype),
                ignored_params={p for p in unit.parameters() if p in ignored_audio_params} or None,
            )
            unit.register_forward_pre_hook(_reshard_after_forward_without_grad)
        claimed = {id(parameter) for unit in units for parameter in unit.parameters()}
        blocks = [block for block in blocks if not any(id(parameter) in claimed for parameter in block.parameters())]
        log.info(f"parallelize: wrapped {len(units)} encoders as whole FSDP units")
    # The root unit covers the remaining parameters (embed_tokens, final layer norm, lm_head,
    # visual projector stem, etc.), leaving out the audio parameters managed outside data
    # parallelism when sound_und=True.

    # wired through to any active recipe and the path was untested; see the
    # comment in vlm_model._init_vlm meta-materialize block (search for
    # "FSDP-2 CPU offload") for how to re-enable it.
    shard_blocks_then_root(
        inner,
        blocks,
        parallel_dims,
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        ignored_params=ignored_audio_params or None,
        shard_placement_fns=expert_placements,
    )
    for block in expert_placements:
        # Their other parameters also average over dp_replicate * dp_shard == world_size.
        average_expert_gradients_over_world(block, parallel_dims.world_size)
    if expert_placements:
        # The EP dispatch reads token counts back to the host, so prefetch the decoder layers explicitly
        # (MoE and dense alike, in forward order): every layer in the lists that hold the MoE layers.
        decoder_lists = {id(parent) for parent, _, block in slots if block in expert_placements}
        decoders = [block for parent, _, block in slots if id(parent) in decoder_lists]
        prefetch_neighbor_blocks(decoders)
        # Backward starts with the last decoder layer: resharding it after a training forward only makes its
        # pre-backward all-gather a stall between the loss and the first backward kernel. It stays gathered until
        # its backward; forwards without grad still reshard, since no backward would free it.
        decoders[-1].register_forward_pre_hook(_reshard_after_forward_without_grad)
    log.info(f"Wrapped {len(slots)} sub-modules.")
    log.info("parallelize: FSDP2 applied to HFModel.model")


def parallelize(
    model: HFModel,
    parallel_dims: ParallelDims,
    parallelism_config: ParallelismConfig,
    precision: str,
    activation_checkpointing: ActivationCheckpointingConfig,
    compile_config: CompileConfig | None = None,
    allow_multimodal_cp: bool = False,
    moe_config: MoEConfig | None = None,
) -> None:
    """Optimize an HFModel in place: activation checkpointing, ``torch.compile``, FSDP2.

    Mirrors ``parallelize_unified_mot.parallelize``, including its pass ORDER, which is
    load-bearing rather than incidental:

    0. :func:`apply_ep` shards the MoE experts over the EP mesh when enabled.
       :func:`apply_cp` attaches shared CP to native decoder interfaces when enabled,
       preserving the integration's existing input-sharding stage.
    1. :func:`apply_ac` collects the repeated blocks while their original type names are
       intact and swaps each for a ``CheckpointWrapper``.
    2. :func:`apply_compile` wraps those in ``torch.compile``, so the ``checkpoint`` call
       sits inside the compiled region (the arrangement Dynamo can lower to the AC
       higher-order op) rather than around it. Native forward preparation and per-block
       compile policies are installed during model setup. The model's output-adaptation
       hook runs after compilation and also when compilation is disabled.
    3. :func:`apply_fsdp` shards the outermost wrapper, leaving FSDP's collective hooks
       outside both the compiled region and the checkpoint.

    Each pass hands the next the block slots it produced, so every pass wraps the artifact of
    the previous one and FSDP ends up outermost.

    Each optimization is skipped when its feature is disabled (AC when ``mode == "none"``,
    compile when ``compile_config`` is ``None``/disabled, FSDP when dp is off entirely).
    Model-owned block adaptation still runs when compilation is disabled. This is safe
    to call on the single-GPU path — where it is the only thing that enables
    activation checkpointing. The one unconditional failure is :func:`apply_ac` raising when
    the model exposes no repeated blocks, whatever the AC mode, since all three passes key off
    that same ``_no_split_modules`` declaration.

    Args:
        model:                    HFModel instance (``model`` attribute on meta or CPU
                                  device).
        parallel_dims:            ParallelDims with meshes already built via
                                  :meth:`ParallelDims.build_meshes`.
        parallelism_config:       Source of the FSDP master and gradient-reduction dtypes
                                  (``fsdp_master_dtype``, and ``fsdp_reduce_dtype``
                                  falling back to it).
        precision:                FSDP MixedPrecisionPolicy parameter dtype.
        activation_checkpointing: AC policy (mode, ``save_ops_regex``,
                                  ``preserve_rng_state``, ``determinism_check``).
        compile_config:           Optional ``CompileConfig``; ``None``/``enabled=False``
                                  skips compile.
        allow_multimodal_cp:       Enable replicated native media fusion for integrations
                                  with an opt-in multimodal path.
        moe_config:               Optional ``MoEConfig``; its ``grouped_gemm`` selects the routed
                                  experts' native grouped GEMM (``quack_dynamic`` falls back to
                                  ``torch`` with a warning where quack cannot run). ``None`` keeps
                                  ``torch._grouped_mm``.
    """
    compiled = compile_config is not None and compile_config.enabled
    if parallel_dims.ep_enabled and compiled and activation_checkpointing.mode == "selective":
        # Expert parallelism compiles each decoder child on its own inside the eager checkpoint (the dispatch and
        # combine cannot be traced), so an output the checkpoint saves can sit in a buffer the compiled graph
        # later reuses, or the recompute can run ops the forward did not (Inductor's first-call tuning); either
        # gives wrong gradients or a failed backward. Without expert parallelism the compile wraps the checkpoint.
        raise ValueError(
            "Compiled expert parallelism does not support selective activation checkpointing; "
            "set activation_checkpointing.mode='full'"
        )
    if parallel_dims.ep_enabled:
        apply_ep(model, parallel_dims, parallelism_config)
    if parallel_dims.cp_enabled:
        apply_cp(
            model,
            parallel_dims.cp_mesh.get_group(),
            allow_multimodal=allow_multimodal_cp,
            compile_cp_mesh=parallel_dims.cp_mesh if compiled else None,
        )
    # Per model: another model in the process keeps its own routed-expert grouped GEMM. Before compile, so the
    # compiled forward sees the choice. Where quack cannot run, it falls back to torch with a warning.
    if moe_config is not None:
        configure_moe_grouped_gemm(model, moe_config.grouped_gemm)
    slots = apply_ac(model, activation_checkpointing)
    slots = apply_compile(slots, compile_config, expert_parallel=parallel_dims.ep_enabled)
    slots = _replace_blocks(slots, model.adapt_block_outputs)
    apply_fsdp(model, slots, parallel_dims, parallelism_config, precision)

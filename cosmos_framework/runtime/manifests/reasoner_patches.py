# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import importlib
import itertools

import torch
import transformers
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLVisionAttention,
    Qwen3VLVisionModel,
)
from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import (
    Qwen3VLMoeTextSparseMoeBlock,
    Qwen3VLMoeVisionAttention,
    Qwen3VLMoeVisionModel,
)

from cosmos_framework.model.reasoner.adapters import (
    _make_qwen3_vl_moe_block_forward,
    _make_qwen3_vl_vision_batched_forward,
    _make_qwen3_vl_vision_forwards,
)
from cosmos_framework.model.reasoner.nemotron.adapters import _make_siglip2_position_embedding
from cosmos_framework.model.reasoner.qwen3_vl.qwen3_vl import (
    Qwen3VLVisionAttention as NativeQwen3VLVisionAttention,
)
from cosmos_framework.model.reasoner.qwen3_vl.qwen3_vl import (
    Qwen3VLVisionModel as NativeQwen3VLVisionModel,
)
from cosmos_framework.model.reasoner.qwen3_vl.single_vision_forward import (
    _TRANSFORMERS_VERSION_PREFIX,
    install_single_vision_forward,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import MoEBackendConfig
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.native import ROUTED_EXPERTS_MARK
from cosmos_framework.runtime.logging import log

# The one Transformers pin ("4.57.") for every installer here, shared with the single-vision-forward
# installer so a version bump cannot gate them on different versions.
_EXPECTED_TRANSFORMERS_VERSION_PREFIX = _TRANSFORMERS_VERSION_PREFIX


def patch_qwen3_vl_forward(model):
    """Monkey-patch a ``Qwen3VLModel`` / ``Qwen3VLMoeModel`` **instance's** forward:
       **Single visual forward per batch**: Under FSDP, every rank must call
       ``self.visual(...)`` the same number of times each forward step so that
       collective all-gather operations stay in sync. Image and video inputs are
       encoded together in one visual call. When a batch contains only text, a
       lightweight dummy image (16x16 zeros) is pushed through the full ViT ->
       merger -> deepstack pipeline, then outputs are sliced to ``[0:0]`` so
       they carry ``grad_fn`` but contribute no features.

       Handles both the dense (``Qwen3VLModel``) and MoE (``Qwen3VLMoeModel``)
       backbones: their ``self.visual`` return signature, ``get_placeholder_mask``,
       ``get_rope_index`` and language-model call signature are identical for the
       purposes of this patch; only the output dataclass differs (resolved by the
       installer).

    The Transformers 4.57.x version check, the Transformers ``Qwen3VLModel`` /
    ``Qwen3VLMoeModel`` instance check and the binding are done by
    ``model/reasoner/qwen3_vl/single_vision_forward.install_single_vision_forward``;
    this entry point accepts only the Transformers classes.

    Args:
        model: The ``Qwen3VLModel`` / ``Qwen3VLMoeModel`` instance (i.e.
            ``model.model.model`` when the outer model is ``HFModel``).
    """
    install_single_vision_forward(model, allow_native=False)
    log.critical(f"Patched {type(model).__name__} instance forward with one visual call per forward")


def patch_qwen3_vl_vision_attention(model) -> int:
    """Batch the vision tower's equal-length attention chunks into one call.

    Upstream ``Qwen3VLVisionAttention.forward`` reserves its packed path for
    FlashAttention-2, which consumes ``cu_seqlens`` directly and issues a single
    varlen kernel. Every other backend takes the fallback, which splits q/k/v on
    ``cu_seqlens`` and loops::

        splits = [torch.split(t, lengths.tolist(), dim=2) for t in (q, k, v)]
        attn_outputs = [attention_interface(self, q, k, v, ...) for q, k, v in zip(*splits)]

    That is one attention call per chunk per block. FlashAttention-2 is unavailable
    on this stack -- there is no aarch64 flash-attn wheel for the CUDA base image --
    so the fallback is what actually runs, and it dominates the step.

    Measured on a GB300 with Cosmos3-Nano at batch 31: 124 chunks x 27 blocks =
    3,348 attention calls per step, every one of shape ``[1, 16, 32, 72]``, costing
    161us of CPU dispatch for 3.6us of GPU work. The GPU sat idle roughly 90% of the
    step while the host queued kernels.

    When every chunk is the same length -- which holds whenever the batch is uniform
    in resolution and frame count -- the loop is exactly a batched attention over the
    chunk axis, so the chunks can be folded into dim 0 and issued as one call. This
    is an algebraic identity, not an approximation: attention does not mix across
    chunks in either form, and each chunk keeps its own softmax normalisation.

    Falls back to the stock implementation when chunk lengths differ, so a ragged
    batch stays correct rather than silently attending across chunk boundaries.

    Returns the number of attention modules patched.
    """
    batched_forward = _make_qwen3_vl_vision_batched_forward()

    patched = 0
    for module in model.modules():
        if type(module).__name__ == "Qwen3VLVisionAttention":
            module.forward = batched_forward.__get__(module, type(module))
            patched += 1
    log.critical(f"Patched {patched} Qwen3VLVisionAttention module(s) to batch equal-length chunks")
    return patched


def patch_qwen3_vl_moe_grouped_mm_experts(model: torch.nn.Module) -> int:
    """Monkey-patch every ``Qwen3VLMoeTextSparseMoeBlock`` **instance** under ``model`` to run
    its experts through ``torch._grouped_mm`` instead of HF's per-expert Python loop.

    HF's ``Qwen3VLMoeTextExperts.forward`` loops over every *hit* expert in training mode,
    issuing two small GEMMs plus a gather/``index_add_`` per expert (128 experts for
    30B-A3B, in all 48 MoE layers). ``Qwen3VLMoeTextExpertsGroupedMm`` instead sorts tokens
    into expert-contiguous order once and runs the whole layer as two ``torch._grouped_mm``
    calls.

    Patched in place, per MoE block:
    - ``block.experts.forward`` is bound from
      ``Qwen3VLMoeTextExpertsGroupedMm``. Those methods read ``gate_up_proj``
      ``[num_experts,2*moe_intermediate_size,hidden_size]``, ``down_proj``
      ``[num_experts,hidden_size,moe_intermediate_size]``, ``act_fn`` and ``top_k`` (the
      expert count comes from the canonical expert weights).
      The HF experts module already owns the parameters and ``act_fn`` under identical
      names, so the module object is reused and only ``top_k`` is attached. Its two expert
      weights are transposed from HF's layout; state-dict keys, the fused ``mlp.experts.*`` mapping in
      ``safetensors_loader.load_vlm_model``, and the FSDP dim-0 (expert-axis) shard plan are
      all untouched.
    - ``block.forward`` keeps HF's routing math (fp32 softmax → top-k → renormalize → cast),
      in ``block._route_fn`` so expert parallelism can compile it as its own region, but hands the top-k scores/indices straight to the experts instead of materializing
      the dense ``[num_tokens,num_experts]`` routing-weight matrix. It returns this layer's
      reduced load-balancing statistics alongside the expert output, which is far cheaper than HF's
      ``output_router_logits`` route, which keeps every layer's ``[num_tokens,num_experts]``
      logits alive to recompute the same softmax. The tuple's second slot contains these
      statistics instead of HF's flat ``router_logits``. ``output_router_logits=True`` is
      unsupported here and must fail rather than diverge from the statistics training uses.
      HF's decoder normally discards the second output, so ``HFModel`` installs a
      decoder forward that returns it through checkpointing, then publishes the statistics
      through a Python adapter outside compilation and checkpointing for
      ``moe_utils.collect_hf_moe_lbl_metadata``.
    - ``block.forward`` takes no mask argument (HF's signature is ``forward(hidden_states)``
      and its decoder layer calls it that way), so it reads the step's token mask off
      ``block.token_mask``, which ``moe_utils.set_hf_moe_token_mask`` publishes from the
      collate's ``attention_mask``. The mask keeps the padded rows out of the expert compute
      and out of every routing statistic; with no mask published, every row counts, which is
      what an unpadded stream wants.

    Requires CUDA (the permutation-index kernel is Triton) and bf16 activations, which
    ``torch._grouped_mm`` requires. Must run BEFORE ``parallelize()`` so FSDP captures the
    patched forwards.

    Args:
        model: Module containing ``Qwen3VLMoeTextSparseMoeBlock`` submodules — i.e. the raw
            HF model (``HFModel.model``, a ``Qwen3VLMoeForConditionalGeneration``).

    Returns:
        Number of MoE blocks patched.

    Raises:
        ValueError: On an unsupported transformers version, or when ``model`` contains no
            ``Qwen3VLMoeTextSparseMoeBlock`` (wrong model family — patching nothing would
            silently leave the slow path in place).
    """
    if not transformers.__version__.startswith(_EXPECTED_TRANSFORMERS_VERSION_PREFIX):
        raise ValueError(f"monkey patching transformers version {transformers.__version__} is not supported")

    Qwen3VLMoeTextExpertsGroupedMm, route, forward_with_lbl_metadata = _make_qwen3_vl_moe_block_forward()

    blocks = [module for module in model.modules() if isinstance(module, Qwen3VLMoeTextSparseMoeBlock)]
    if not blocks:
        raise ValueError(
            f"Found no Qwen3VLMoeTextSparseMoeBlock to patch under {type(model).__name__}; "
            "grouped_mm experts apply to Qwen3-VL-MoE backbones only"
        )

    for block in blocks:
        experts = block.experts
        # top_k and backend_config are the attributes the bound methods need that HF's experts module
        # lacks (HF keeps top_k on the block); the parameters and act_fn already match by name. The
        # bound forward runs its routes through ``_compute_routes``, bound alongside it below.
        experts.top_k = block.top_k
        # The bound forward reads the native grouped GEMM (``backend_config.grouped_gemm``) off the
        # experts module. The mark lets ``configure_moe_grouped_gemm`` find these HF objects, whose class is
        # not ``NativeMoEExperts``.
        experts.backend_config = MoEBackendConfig()
        setattr(experts, ROUTED_EXPERTS_MARK, True)
        # Seeded here so the attribute always exists: the patched forward reads it on every
        # call, and a first trace that saw no attribute at all would bake in the unmasked
        # branch and only notice the mask on a later recompile.
        block.token_mask = None
        block.lbl_metadata = None

        for name in ("gate_up_proj", "down_proj"):
            weight = getattr(experts, name)
            # Usually still on meta here; transposing keeps any values already loaded.
            setattr(experts, name, torch.nn.Parameter(weight.detach().mT.contiguous(), weight.requires_grad))
        experts.forward = Qwen3VLMoeTextExpertsGroupedMm.forward.__get__(experts, type(experts))
        experts._compute_routes = Qwen3VLMoeTextExpertsGroupedMm._compute_routes.__get__(experts, type(experts))
        block.forward = forward_with_lbl_metadata.__get__(block, type(block))
        # The forward routes through this function, which expert parallelism compiles as its own region
        # (``ExpertParallelRegionCompiler``); a plain function on the instance, so it takes the block first.
        block._route_fn = route
        block._ep_compiled_regions = ("_route_fn",)

    log.info(f"Patched {len(blocks)} Qwen3VLMoeTextSparseMoeBlock instance(s) with grouped_mm experts")
    return len(blocks)


# Set on each vision attention module that patch_qwen3_vl_vision_varlen_attention patched.
_VARLEN_VISION_ATTENTION_MARK = "_cosmos_packed_varlen_attention"


def patch_qwen3_vl_vision_varlen_attention(model: torch.nn.Module, *, max_padded_tokens: int = 0) -> int:
    """Configure the Qwen3-VL vision tower to use variable-length attention."""
    if max_padded_tokens < 0:
        raise ValueError("Vision attention padded-token budget must be nonnegative")

    tower_types = (Qwen3VLVisionModel, Qwen3VLMoeVisionModel, NativeQwen3VLVisionModel)
    towers = [module for module in model.modules() if isinstance(module, tower_types)]
    if not towers:
        raise ValueError(
            f"Found no supported Qwen3VLVisionModel or Qwen3VLMoeVisionModel to patch under {type(model).__name__}"
        )
    # Native towers own both forwards in-tree. Check the entire set before patching any HF tower.
    if not all(isinstance(tower, NativeQwen3VLVisionModel) for tower in towers):
        if not transformers.__version__.startswith(_EXPECTED_TRANSFORMERS_VERSION_PREFIX):
            raise ValueError(f"monkey patching transformers version {transformers.__version__} is not supported")

    # Local import: the adapter pulls in imaginaire.attention, which probes for flash/NATTEN
    # backends at module scope, and backbones that never reach this patch must not pay for that.
    from cosmos_framework.model.attention.hf_attention_cosmos import hf_attention_cosmos

    make_patched_vision_attention_forward, make_patched_vision_tower_forward = _make_qwen3_vl_vision_forwards(
        hf_attention_cosmos, max_padded_tokens
    )

    n_patched = 0
    attention_types = (Qwen3VLVisionAttention, Qwen3VLMoeVisionAttention, NativeQwen3VLVisionAttention)
    for tower in towers:
        attentions = [module for module in tower.modules() if isinstance(module, attention_types)]
        if not attentions:
            raise ValueError(f"Found no vision attention module under {type(tower).__name__}")

        # Runtime monkey patch of these upstream HF methods:
        # transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionAttention.forward
        # transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe.Qwen3VLMoeVisionAttention.forward
        # The tower.forward assignment below also wraps Qwen3VLVisionModel.forward /
        # Qwen3VLMoeVisionModel.forward from the corresponding upstream modules.
        # When upgrading Transformers, compare all four originals with
        # _make_qwen3_vl_vision_forwards and update the replacement/wrapper as needed:
        # QKV projection, rotary application, tensor layouts, packed frame boundaries,
        # forwarded kwargs and return contracts must remain aligned. Recheck the generic
        # adapter's scale and forward/backward parity before updating
        # _EXPECTED_TRANSFORMERS_VERSION_PREFIX; the version guard alone is not validation.
        # One tower's blocks are all the same class, so the rope helper is resolved once here.
        attention_module = importlib.import_module(type(attentions[0]).__module__)
        patched_forward = make_patched_vision_attention_forward(attention_module.apply_rotary_pos_emb_vision)
        for attention in attentions:
            attention.forward = patched_forward.__get__(attention, type(attention))
            # The warm-up (warm_up_qwen3_vl_vision_attention) looks for this mark: the batched SDPA/eager patch also
            # binds forward on the instance but never reaches the packed varlen backends.
            setattr(attention, _VARLEN_VISION_ATTENTION_MARK, True)
        n_patched += len(attentions)

        tower.forward = make_patched_vision_tower_forward(tower.forward)

    log.info(f"Patched {n_patched} Qwen3-VL vision attention module(s) with varlen attention")
    return n_patched


# Packed vision attention shapes, as (longest frame in patches, number of frames), that select each FA4
# (flash-attn-4 4.0.0b37) kernel variant on data-center Blackwell, where its query tiles are 128 rows. Two inputs
# pick the variant:
# - The longest frame: at most 128 (one tile per CTA), 129-256 (two tiles, statically scheduled) or over 256. The
#   backward has two variants, at most 128 and over 128.
# - The number of frames: over 256 (FA4's BIN_BATCH_SEARCH_THRESH) adds a batch-lookup aid to the varlen scheduler,
#   which changes the forward, backward, backward pre- and post-processing kernels and compiles two helper kernels.
#   A rank packs over 256 frames when a long video lands in its span.
# FA4 compiles each variant the first time a process needs it, in 1.4-3 s, so the first text-only pack on a rank (its
# 16x16 placeholder image is 256 patches), its first pack of small images or its first pack of over 256 frames would
# otherwise stall every other rank at the next collective. A call of n frames holds one frame of the longest length
# and n - 1 frames of one 2x2 merge block (4 patches): only the longest frame and the count select the variant.
_VISION_ATTENTION_WARMUP_SHAPES = tuple((longest, frames) for frames in (1, 257) for longest in (100, 200, 1024))
_VISION_ATTENTION_WARMUP_SHORT_FRAME = 4


def warm_up_qwen3_vl_vision_attention(model: torch.nn.Module, device: torch.device) -> int:
    """Compile the patched vision attention's kernels before training, once per kernel-selecting packed shape.

    Each distinct geometry of the vision attention that ``patch_qwen3_vl_vision_varlen_attention`` patched under
    ``model`` runs once per entry of ``_VISION_ATTENTION_WARMUP_SHAPES`` through the same adapter as the patched
    blocks, so the selected backend and its flags (including deterministic mode) match training and any kernels it
    compiles on first use are compiled here, on every rank, rather than mid-run. A call also runs a backward when
    training will: when a trainable parameter of its tower feeds some block's attention input (a run that trains
    only the mergers or what follows the last block's attention kernel never runs the kernel's backward). Call it after the trainable parameters are set.

    Inputs come from a private generator, so the warm-up leaves the default RNG state, and with it the initialization
    of anything built later, unchanged. Needs only the modules' geometry, so their weights may be unmaterialized or
    sharded. Returns the number of warm-up calls.
    """
    # Local import, as in patch_qwen3_vl_vision_varlen_attention: the adapter probes attention backends on import.
    from cosmos_framework.model.attention.hf_attention_cosmos import hf_attention_cosmos

    tower_types = (Qwen3VLVisionModel, Qwen3VLMoeVisionModel, NativeQwen3VLVisionModel)
    attention_types = (Qwen3VLVisionAttention, Qwen3VLMoeVisionAttention, NativeQwen3VLVisionAttention)
    # (heads, head dim) -> (a patched attention module of that geometry, whether training runs its backward)
    geometries: dict[tuple[int, int], tuple[torch.nn.Module, bool]] = {}
    for tower in (module for module in model.modules() if isinstance(module, tower_types)):
        # The attention kernel runs a backward only if a trainable parameter feeds some block's attention input (its
        # queries, keys and values): everything in the tower except the mergers (which read the blocks' outputs) and
        # the last block's output projection, norm2 and MLP (which follow its kernel). Modules, not names, since
        # wrappers (FSDP, compile, checkpointing) may rename parameters.
        blocks = [module for module in tower.modules() if isinstance(getattr(module, "attn", None), attention_types)]
        downstream = [tower.merger, getattr(tower, "deepstack_merger_list", None)]
        if blocks:
            downstream += [blocks[-1].attn.proj, blocks[-1].norm2, blocks[-1].mlp]
        skip = {id(parameter) for module in downstream if module is not None for parameter in module.parameters()}
        backward = any(parameter.requires_grad for parameter in tower.parameters() if id(parameter) not in skip)
        for module in tower.modules():
            # Only the varlen patch reaches the packed backends; unpatched or batched-patched towers are skipped.
            if isinstance(module, attention_types) and getattr(module, _VARLEN_VISION_ATTENTION_MARK, False):
                heads = module.num_heads
                geometry = (heads, module.qkv.out_features // (3 * heads))
                first, earlier_backward = geometries.get(geometry, (module, False))
                geometries[geometry] = (first, earlier_backward or backward)
    generator = torch.Generator(device=device).manual_seed(0)
    calls = 0
    for (heads, head_dim), (attention, backward) in geometries.items():
        for longest, frames in _VISION_ATTENTION_WARMUP_SHAPES:
            lengths = [longest] + [_VISION_ATTENTION_WARMUP_SHORT_FRAME] * (frames - 1)  # [frames]
            cu_seqlens = torch.tensor([0, *itertools.accumulate(lengths)], device=device, dtype=torch.int32)  # [F+1]
            total = sum(lengths)
            query, key, value = (
                torch.randn(
                    1, heads, total, head_dim, device=device, dtype=torch.bfloat16, generator=generator
                ).requires_grad_(backward)
                for _ in range(3)
            )  # [1,H,N,D] each, as the patched vision attention passes them
            output, _ = hf_attention_cosmos(
                attention,
                query,
                key,
                value,
                attention_mask=None,
                scaling=attention.scaling,
                dropout=0.0,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=longest,
                max_length_k=longest,
                is_causal=False,
            )  # [1,N,H,D]
            if backward:
                output.float().sum().backward()
            calls += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return calls


def patch_siglip2_pos_embed_antialias_off(vision_transformer) -> None:
    """Force the SigLIP2 vision tower's position-embedding resize to ``antialias=False``.

    The stock ``get_position_embedding`` interpolates the learned position embedding with
    ``F.interpolate(mode="bilinear", antialias=True)``. The antialiased backward
    (``upsample_bilinear2d_aa_backward``) has no deterministic CUDA implementation, so under
    ``torch.use_deterministic_algorithms(warn_only=True)`` it runs nondeterministically and
    perturbs vision-encoder grads run-to-run. ``antialias=False`` has a deterministic backward.
    Reimplements the method verbatim except for the flag; slightly changes pos-embed numerics
    vs the antialias=True baseline, so apply only for deterministic-repro runs.
    """
    get_position_embedding = _make_siglip2_position_embedding()

    vision_transformer.get_position_embedding = get_position_embedding.__get__(
        vision_transformer, type(vision_transformer)
    )
    log.critical(f"Patched {type(vision_transformer).__name__} get_position_embedding: antialias=False (deterministic)")

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Shared parameter-categorization for the orthogonalizing optimizers (Muon / Dion2).

Both ``MuonWithAuxAdamW`` and ``Dion2WithAuxAdamW`` only apply their
orthogonalized (Newton-Schulz) update to *hidden* ``nn.Linear`` weight matrices.
Everything else -- token / positional embeddings, the output head (``lm_head``),
layer-norm scales, biases, and any non-Linear parameter -- must use the auxiliary
AdamW.

The tricky part is reliably identifying the **embeddings** and the **output head**
across every model architecture in the repo (Qwen3, GPT-OSS, DeepSeekV3, Gemma4,
Qwen3-VL-MoE, unified MoT, ...). We do not rely on a single hard-coded name.
Instead :func:`split_orthogonalizable_params` combines four signals:

1. **Module type** -- ``nn.Embedding`` weights always go to AdamW (and they are
   never ``nn.Linear`` so they would never reach Muon anyway).
2. **Name keywords** -- a configurable set of substrings (default ``{"lm_head"}``,
   the convention used by every LLM in this repo) marks output-head Linears.
3. **Tied weights** -- a Linear whose ``weight`` tensor is *the same object* as an
   ``nn.Embedding`` weight (``tie_word_embeddings=True``) is the tied output head.
4. **Vocabulary shape** -- a Linear whose output dimension equals some
   ``nn.Embedding.num_embeddings`` (the vocab size) is treated as an output
   projection.

Signals (2)-(4) are OR-ed, so an output head is excluded from Muon/Dion2 even if a
new architecture names it differently or ties it to the embedding. The failure
mode of the heuristics is conservative: a misclassified weight falls back to
AdamW (always safe) rather than being orthogonalized.
"""

import contextlib
import math
import re
from collections.abc import Callable, Generator, MutableMapping
from dataclasses import dataclass, field
from functools import cache
from importlib.metadata import version
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn as nn
from torch.distributed.tensor import DTensor, Shard

from cosmos_framework.parallelism.context import get_local_tensor_if_DTensor
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.optimization.packed_shapes import DenseLayout

# Default regex patterns (matched with ``re.search`` against the dotted parameter
# name) that force an ``nn.Linear`` weight onto the AdamW side -- i.e. output heads.
# Every LLM in the repo names its head ``lm_head``; the extra entries cover common
# alternative names used elsewhere. Users add more (e.g. MoE routers) via
# ``orthogonalize_skip_patterns``; the two are concatenated into a single check.
DEFAULT_ORTHOGONALIZE_SKIP_PATTERNS: tuple[str, ...] = (r"lm_head", r"embed_out", r"output_layer")


def has_replicas(p: torch.Tensor) -> bool:
    """A size-one Replicate placement has no peer running a separate update."""
    return isinstance(p, DTensor) and any(
        placement.is_replicate() and p.device_mesh.size(mesh_dim=dim) > 1 for dim, placement in enumerate(p.placements)
    )


def split_orthogonalizable_params(
    model: nn.Module,
    optimizer_param_ids: set[int],
    expert_param_keywords: tuple[str, ...] = (),
    orthogonalize_skip_patterns: tuple[str, ...] = (),
) -> tuple[list[nn.Parameter], list[nn.Parameter], dict[nn.Parameter, str]]:
    """Split ``model``'s trainable params by whether they can be orthogonalized.

    Args:
        model: The (sub)module to walk -- typically the trainable ``net``.
        optimizer_param_ids: ``id()`` of every parameter actually owned by the
            optimizer's param groups. Only these are categorized, so that
            ``keys_to_select`` filtering is respected and ``state_dict`` stays
            consistent.
        expert_param_keywords: Name substrings that mark **stacked MoE expert**
            parameters -- raw ``nn.Parameter`` tensors of shape ``[num_experts, M,
            N]`` (e.g. ``gate_up_proj`` / ``down_proj``). When a 3-D+ param matches,
            it is routed to the orthogonalizable side so the optimizer can treat
            each expert slice as its own matrix. Empty (default) keeps expert
            params on AdamW, i.e. no behavior change.

            NOTE (sharding assumption): without expert parallelism, FSDP2 shards
            these on dim 0 (the expert axis), so whole expert matrices are local and
            the per-expert orthogonalization is communication-free. With expert
            parallelism, dim 0 is sharded along the EP axis and dim 2 (each
            output-first expert matrix's input features, i.e. the rows of its
            transpose) along the expert-FSDP axis, so each rank holds a slice of
            its experts. ``Dion2WithAuxAdamW`` supports that layout: it reassembles
            whole expert matrices with an all-to-all over the shard group before
            Newton-Schulz and returns the slices afterwards (see
            :func:`expert_row_shard_spec`). ``MuonWithAuxAdamW`` still supports only
            dim-0 sharding and rejects any other layout at step time.
        orthogonalize_skip_patterns: Extra regex patterns matched (``re.search``)
            against each 2-D ``nn.Linear`` weight's parameter name. Concatenated with
            the built-in ``DEFAULT_ORTHOGONALIZE_SKIP_PATTERNS`` (output heads) into a
            single check: any match forces that weight onto the auxiliary AdamW side
            (skips orthogonalization). The embedding-by-type / tied-weight (``id()``
            dedup) / stacked-expert rules are separate and still apply. This is the
            general, name-based way to keep specific Linear weights off Muon/Dion2 --
            e.g.
            ``r"\\.gate\\.weight$"`` for MoE router/gate weights (matches
            ``...mlp.gate.weight`` / ``...mlp_moe_gen.gate.weight`` but not
            ``gate_proj`` / ``gate_noise``). Empty (default) skips nothing extra
            (no behavior change).

    Returns:
        ``(orthogonalizable, unorthogonalizable, param_to_name)`` where
        ``orthogonalizable`` holds the hidden ``nn.Linear`` weights (2-D) and, when
        ``expert_param_keywords`` is set, the stacked expert tensors (3-D); the
        optimizer splits those by rank. ``unorthogonalizable`` is everything else
        (embeddings, output head, biases, norms, other non-Linear params), which
        uses the auxiliary AdamW.
    """
    orthogonalizable: list[nn.Parameter] = []
    unorthogonalizable: list[nn.Parameter] = []
    param_to_name: dict[nn.Parameter, str] = {}
    categorized: set[int] = set()

    # Precompile the orthogonalization-skip regexes once (matched against param names):
    # the built-in defaults (output heads) plus any user-specified extra patterns.
    ortho_skip_res = [
        re.compile(pat) for pat in DEFAULT_ORTHOGONALIZE_SKIP_PATTERNS + tuple(orthogonalize_skip_patterns)
    ]

    for name, param in model.named_parameters():
        if param.requires_grad:
            param_to_name[param] = name

    def _eligible(p: nn.Parameter) -> bool:
        return p.requires_grad and id(p) in optimizer_param_ids and id(p) not in categorized

    def _is_stacked_expert(param: nn.Parameter) -> bool:
        if not expert_param_keywords or param.ndim < 3:
            return False
        name = param_to_name.get(param, "")
        return any(keyword in name for keyword in expert_param_keywords)

    for module_name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # A Linear weight goes to AdamW if its parameter name matches any skip
            # pattern (built-in output-head defaults + user-specified extras such as
            # r"\.gate\.weight$" for MoE routers); otherwise it is orthogonalized.
            if _eligible(module.weight):
                skip_ortho = any(r.search(param_to_name[module.weight]) for r in ortho_skip_res)
                if skip_ortho:
                    unorthogonalizable.append(module.weight)
                else:
                    orthogonalizable.append(module.weight)
                categorized.add(id(module.weight))
            if module.bias is not None and _eligible(module.bias):
                unorthogonalizable.append(module.bias)
                categorized.add(id(module.bias))
        else:
            # Embeddings (nn.Embedding), norms, conv, and any raw nn.Parameter ->
            # unorthogonalizable (AdamW), except stacked MoE expert tensors when
            # opted in. ``recurse=False`` so each owning module handles its own
            # params exactly once.
            for param in module.parameters(recurse=False):
                if not _eligible(param):
                    continue
                (orthogonalizable if _is_stacked_expert(param) else unorthogonalizable).append(param)
                categorized.add(id(param))

    return orthogonalizable, unorthogonalizable, param_to_name


# -----------------------------------------------------------------------------
# Shared orthogonalization / momentum math (used by both MuonWithAuxAdamW and
# Dion2WithAuxAdamW). Kept here so the two optimizers do not duplicate them.
# -----------------------------------------------------------------------------


# Newton-Schulz coefficient sets: "keller_jordan" (one (a, b, c) for every iteration, the default) and
# "quintic" (Dion's per-iteration triples, as Megatron-LM MuonH ``--muon-coefficient-type quintic``).
NS_COEFFICIENT_SETS: tuple[str, ...] = ("keller_jordan", "quintic")
QUINTIC_NS_COEFFICIENTS: tuple[tuple[float, float, float], ...] = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


@torch.compile(fullgraph=True)
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G.

    Uses a quintic iteration whose coefficients are selected to maximize the slope at zero.
    This produces US'V^T where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which
    empirically does not hurt model performance relative to exact UV^T.

    Args:
        G: Input tensor of shape (m, n) where m, n >= 1.
        steps: Number of Newton-Schulz iterations.

    Returns:
        Orthogonalized tensor of same shape as G.
    """
    assert G.ndim == 2, "Input must be 2D"
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()

    # Transpose if tall matrix for numerical stability
    if G.size(0) > G.size(1):
        X = X.T

    # Ensure spectral norm is at most 1 (global norm, matching Moonlight)
    X = X / (X.norm() + 1e-7)

    # Perform Newton-Schulz iterations
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X

    # Transpose back if we transposed earlier
    if G.size(0) > G.size(1):
        X = X.T

    return X


@torch.compile(fullgraph=True)
def zeropower_via_newtonschulz5_batched(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Batched Newton-Schulz over a stack of matrices.

    Same quintic iteration as :func:`zeropower_via_newtonschulz5`, but applied to a
    batch ``G`` of shape ``[..., M, N]`` (e.g. stacked MoE experts ``[E, M, N]``)
    using batched matmuls. All matrices in the batch share ``M, N``, so the
    transpose-if-tall decision is uniform across the batch.
    """
    assert G.ndim >= 3, "Batched input must be at least 3D ([..., M, N])"
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()

    transposed = False
    if X.size(-2) > X.size(-1):
        X = X.mT
        transposed = True

    # Per-matrix spectral-norm normalization (norm over the last two dims).
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)

    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if transposed:
        X = X.mT

    return X


def _quintic_impl(G: torch.Tensor, steps: int = 5) -> torch.Tensor:  # G: [M,N] or [...,M,N]
    """Megatron-LM MuonH's ``newton_schulz_bf16`` with ``--muon-coefficient-type quintic``.

    Dion's per-iteration triples, eps 1e-8 in the normalization and ``b * A + c * (A @ A)``, for one
    matrix or a stack (one transpose-if-tall decision for the stack). Compiled apart from the
    Keller-Jordan helpers so the two coefficient sets do not share a recompile budget.
    """
    X = G.bfloat16()  # [...,M,N]
    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.mT  # [...,N,M]
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-8)
    for a, b, c in QUINTIC_NS_COEFFICIENTS[:steps]:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.mT if tall else X  # [...,M,N]


_quintic_compiled = torch.compile(_quintic_impl, fullgraph=True)


_REQUIRED_DETERMINISTIC_COMPILE_OPTIONS: dict[str, int | bool] = {
    "deterministic": True,
    "dynamic_scale_rblock": False,
    "max_autotune": False,
    "max_autotune_pointwise": False,
    "max_autotune_gemm": False,
    "coordinate_descent_tuning": False,
    "combo_kernels_autotune": 0,
    "benchmark_combo_kernel": False,
    "triton.autotune_pointwise": False,
    "triton.autotune_cublasLt": False,
    "triton.multi_kernel": 0,
    "benchmark_fusion": False,
}
_OPTIONAL_DETERMINISTIC_COMPILE_OPTIONS: dict[str, int | bool] = {
    "max_autotune_reduction": False,
    "max_autotune_foreach": False,
    # Older Inductor versions only control FMA via emulate_precision_casts,
    # which would also change intermediate BF16 rounding.
    "triton.enable_fp_fusion": False,
}


def deterministic_compile_options() -> dict[str, int | bool]:
    """Validate the compiler before any in-place momentum or parameter update."""
    supported = set(torch._inductor.list_options())
    missing = _REQUIRED_DETERMINISTIC_COMPILE_OPTIONS.keys() - supported
    if missing:
        raise RuntimeError(f"PyTorch {torch.__version__} lacks required Inductor options: {', '.join(sorted(missing))}")
    return {
        **_REQUIRED_DETERMINISTIC_COMPILE_OPTIONS,
        **{key: value for key, value in _OPTIONAL_DETERMINISTIC_COMPILE_OPTIONS.items() if key in supported},
    }


def deterministic_compile_signature() -> tuple[str, str, tuple[tuple[str, object], ...]]:
    """Return comparable compiler versions and options for distributed setup."""
    options = {**_PRE_NS_COMPILE_OPTIONS, **deterministic_compile_options()}
    return str(torch.__version__), version("triton"), tuple(sorted(options.items()))


@cache
def _deterministic_reduction(fn: Callable, *, combo: bool = False, static: bool = False) -> Callable:
    # Dynamo can reset the process-wide Inductor flags when it restores ATen state. Put the
    # options on each graph so they survive retracing, without changing unrelated kernels.
    options = dict(_PRE_NS_COMPILE_OPTIONS) if combo else {}
    options.update(deterministic_compile_options())
    # Only the whole-matrix reductions have a bounded set of layouts. Automatic
    # shape generalization there can change rounding after a different warmup.
    return torch.compile(fn, fullgraph=True, dynamic=False if static else None, options=options)


def zeropower_via_newtonschulz_quintic(
    G: torch.Tensor, steps: int = 5, *, deterministic: bool = False
) -> torch.Tensor:  # G/returns: [...,M,N]
    kernel = _deterministic_reduction(_quintic_impl, static=True) if deterministic else _quintic_compiled
    return kernel(G, steps)


def newton_schulz_batched(
    G: torch.Tensor, steps: int, coefficients: str = "keller_jordan", *, deterministic: bool = False
) -> torch.Tensor:
    """Orthogonalize a stack ``[..., M, N]`` with the named coefficient set."""
    if coefficients == "quintic":
        return zeropower_via_newtonschulz_quintic(G, steps=steps, deterministic=deterministic)
    return zeropower_via_newtonschulz5_batched(G, steps=steps)


def _compute_pre_ns_update_impl(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    momentum: float,
    nesterov: bool,
    output_dtype: torch.dtype | None,
) -> torch.Tensor:  # grad/momentum_buffer: [M,N], returns [M,N]
    """Tensor implementation shared by the single- and multi-parameter compiled entry points."""
    # SGD-style momentum: buf = momentum * buf + grad (matching Moonlight)
    momentum_buffer.mul_(momentum).add_(grad)  # [M,N]

    # Nesterov: g = g + momentum * buf, else just use buf
    if nesterov:
        pre_ns = grad.add(momentum_buffer, alpha=momentum)  # [M,N]
    else:
        pre_ns = momentum_buffer.clone()  # [M,N]
    if output_dtype is not None:
        pre_ns = pre_ns.to(output_dtype)  # [M,N]
    return pre_ns


_compute_pre_ns_update_compiled = torch.compile(_compute_pre_ns_update_impl, fullgraph=True)


def compute_pre_ns_update(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    momentum: float = 0.95,
    nesterov: bool = True,
    output_dtype: torch.dtype | None = None,
    *,
    deterministic: bool = False,
) -> torch.Tensor:  # grad/momentum_buffer: [M,N], returns [M,N]
    """
    Compute the pre-Newton-Schulz update (momentum + optional Nesterov).

    This is separated from NS so that momentum/Nesterov can be applied on shards
    before all-gathering for distributed NS.

    Args:
        grad: Gradient tensor.
        momentum_buffer: Momentum buffer (modified in-place).
        momentum: Momentum coefficient.
        nesterov: Whether to use Nesterov momentum.
        output_dtype: Optional dtype conversion fused into the compiled update.
        deterministic: Pin the graph's Inductor scheduling and tuning options.

    Returns:
        Pre-NS update tensor (same shape as grad).
    """
    kernel = _deterministic_reduction(_compute_pre_ns_update_impl) if deterministic else _compute_pre_ns_update_compiled
    return kernel(grad, momentum_buffer, momentum, nesterov, output_dtype)  # [M,N]


_PRE_NS_COMPILE_OPTIONS: dict[str, str | int | bool | Callable] = {
    name: value
    for name, value in {
        "combo_kernels": True,
        "benchmark_combo_kernel": False,
        "combo_kernel_max_num_nodes": 64,
        "combo_kernel_max_num_args": 250,
        "aggressive_fusion": True,
    }.items()
    if hasattr(torch._inductor.config, name)
}


def _compute_pre_ns_updates_and_pack_impl(
    grads: list[torch.Tensor],
    momentum_buffers: list[torch.Tensor],
    active_indices: list[int],
    local_param_shard: torch.Tensor,
    actual_batch_size: int,
    batch_capacity: int,
    momentum: float,
    nesterov: bool,
    output_dtype: torch.dtype,
) -> torch.Tensor:  # grads/momentum_buffers/local_param_shard: [M,N] each, returns [S,M,N]
    """Compute active pre-NS updates and pack active, inactive, and padding slots in one graph."""
    pre_ns_updates = [
        _compute_pre_ns_update_impl(grad, momentum_buffer, momentum, nesterov, output_dtype)
        for grad, momentum_buffer in zip(grads, momentum_buffers)
    ]  # [M,N] each
    pre_ns_by_index = dict(zip(active_indices, pre_ns_updates, strict=True))
    zero = local_param_shard.new_zeros(local_param_shard.shape, dtype=output_dtype)  # [M,N]
    slots = [
        pre_ns_by_index[index] if index < actual_batch_size and index in pre_ns_by_index else zero
        for index in range(batch_capacity)
    ]  # [M,N] each
    return torch.stack(slots, dim=0)  # [S,M,N]


_compute_pre_ns_updates_and_pack_compiled = torch.compile(
    _compute_pre_ns_updates_and_pack_impl, fullgraph=True, options=_PRE_NS_COMPILE_OPTIONS
)


def compute_pre_ns_updates_and_pack(
    grads: list[torch.Tensor],
    momentum_buffers: list[torch.Tensor],
    active_indices: list[int],
    local_param_shard: torch.Tensor,
    actual_batch_size: int,
    batch_capacity: int,
    momentum: float = 0.95,
    nesterov: bool = True,
    output_dtype: torch.dtype = torch.bfloat16,
    *,
    deterministic: bool = False,
    triton_packed: bool = False,
    layout: DenseLayout | None = None,
    dispatch: dict[str, int] | None = None,
) -> torch.Tensor:  # grads/momentum_buffers/local_param_shard: [M,N] each, returns [S,M,N]
    if triton_packed:
        from cosmos_framework.trainer.optimization.prens_prepack2 import execute

        inputs = (
            grads,
            momentum_buffers,
            active_indices,
            local_param_shard,
            actual_batch_size,
            batch_capacity,
            momentum,
            nesterov,
            output_dtype,
        )
        if not deterministic:
            packed = execute(inputs, layout=layout, dispatch=dispatch)
            if packed is not None:
                return packed
    kernel = (
        _deterministic_reduction(_compute_pre_ns_updates_and_pack_impl, combo=True)
        if deterministic
        else _compute_pre_ns_updates_and_pack_compiled
    )
    return kernel(
        grads,
        momentum_buffers,
        active_indices,
        local_param_shard,
        actual_batch_size,
        batch_capacity,
        momentum,
        nesterov,
        output_dtype,
    )  # [S,M,N]


def _compute_pre_ns_update_moe_expert_impl(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    momentum: float,
    nesterov: bool,
    active: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:  # grad/momentum_buffer: [E,M,N], active: [E], returns ([E,M,N], [E])
    """Tensor implementation shared by the single- and multi-matrix compiled entry points.

    Kept undecorated so it inlines into whichever compiled graph calls it (mirrors
    ``_compute_pre_ns_update_impl`` on the dense path); nesting ``torch.compile``
    inside ``torch.compile`` would otherwise force a graph break per matrix.

    ``active`` overrides the locally derived per-expert mask. Row-sharded experts
    pass the mask reduced over the row-shard group, so every row slice of one expert
    agrees on whether it was routed to.
    """
    if active is None:
        active = (grad != 0).flatten(1).any(dim=1)  # [E] bool
    a = active.view(-1, 1, 1).to(momentum_buffer.dtype)  # [E,1,1] in {0, 1}
    momentum_buffer.mul_(1 - a * (1 - momentum)).add_(grad)  # [E,M,N]
    if nesterov:
        pre_ns = grad.add(momentum_buffer, alpha=momentum)  # [E,M,N]
    else:
        pre_ns = momentum_buffer.clone()  # [E,M,N]
    return pre_ns, active


_compute_pre_ns_update_moe_expert_compiled = torch.compile(
    _compute_pre_ns_update_moe_expert_impl, fullgraph=True, options=_PRE_NS_COMPILE_OPTIONS
)


def compute_pre_ns_update_moe_expert(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    momentum: float = 0.95,
    nesterov: bool = True,
    active: torch.Tensor | None = None,
    *,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:  # grad/momentum_buffer: [E,M,N], active: [E], returns ([E,M,N], [E])
    """
    Per-expert masked momentum for stacked MoE experts.

    Identical to :func:`compute_pre_ns_update` for *active* experts (those whose
    gradient slice has any nonzero element, i.e. tokens were routed to them this
    step), but FREEZES the momentum of *inactive* experts -- no momentum decay
    and no accumulation -- instead of decaying it.

    This distinction matters for Muon/Dion but not for Adam: Newton-Schulz
    renormalizes whatever it is handed to unit spectral norm, so an inactive
    expert's (decayed but nonzero) stale momentum would be blown back up into a
    full-strength update in a stale direction. Freezing keeps the momentum in
    reserve until the expert is routed again, matching the reference
    (microsoft/dion), which sits out params/experts that received no gradient.

    This function only handles the momentum recurrence. The caller MUST also, for
    inactive experts: (1) zero the Newton-Schulz output, and (2) skip the weight
    update and weight decay. The returned ``active`` mask is provided for exactly
    that.

    Args:
        grad: Local expert gradients, shape ``[E, M, N]`` (E = local experts).
        momentum_buffer: Momentum buffer ``[E, M, N]``, modified in place.
        momentum: Momentum coefficient.
        nesterov: Whether to use Nesterov momentum.
        active: Optional precomputed per-expert mask ``[E]``. ``None`` derives it from
            ``grad``; row-sharded experts pass the mask reduced over their row-shard group.
        deterministic: Pin the graph's Inductor scheduling and tuning options.

    Returns:
        pre_ns: Pre-Newton-Schulz update, shape ``[E, M, N]``.
        active: Per-expert bool mask ``[E]``; True where the expert got a gradient.
    """
    # Per-expert active mask: True iff the expert's gradient slice has any nonzero
    # element. An expert with no tokens routed produces an exactly-zero gradient
    # slice, so this is an exact "was this expert updated" test. Masked SGD-style
    # momentum keeps inactive experts frozen; see the impl for the arithmetic.
    kernel = (
        _deterministic_reduction(_compute_pre_ns_update_moe_expert_impl, combo=True)
        if deterministic
        else _compute_pre_ns_update_moe_expert_compiled
    )
    return kernel(grad, momentum_buffer, momentum, nesterov, active)


@torch.compile(fullgraph=True, options=_PRE_NS_COMPILE_OPTIONS)
def compute_pre_ns_updates_moe_expert(
    grads: list[torch.Tensor],
    momentum_buffers: list[torch.Tensor],
    momentum: float = 0.95,
    nesterov: bool = True,
    actives: list[torch.Tensor] | None = None,
) -> tuple[
    list[torch.Tensor], list[torch.Tensor]
]:  # grads/momentum_buffers: [E,M,N] each, actives: [E] each, returns ([E,M,N] each, [E] each)
    """Batched :func:`compute_pre_ns_update_moe_expert` over many expert matrices.

    Mirrors the dense path's :func:`compute_pre_ns_updates_and_pack`: a plain Python loop over
    the per-matrix impl, compiled as a single graph so inductor's ``combo_kernels``
    fuse the independent per-matrix work (including the active-mask reductions) into
    a handful of kernels. Deliberately NOT written with ``torch._foreach_*``: foreach
    cannot fuse the mask/multiplier construction, so that work would stay eager and
    cost more launches than the batching saves.

    ``momentum_buffers`` are mutated in place; torch.compile preserves in-place
    mutation of its inputs, so optimizer state persists across steps (covered by
    ``test_batched_pre_ns_momentum_persists_across_steps``).

    Every tensor in ``grads`` (and likewise in ``momentum_buffers``) MUST share one
    shape and one stride and MUST NOT alias another tensor in the same call. A call
    mixing layouts -- e.g. gate/up ``[E, I, H]`` slices together with ``down``
    ``[E, H, I]`` -- or aliasing roles -- e.g. gate and up halves of one fused
    ``gate_up`` buffer -- makes AOTAutograd reconstruct the inputs from synthetic
    bases. PyTorch 2.9 cannot proxy-track symbolic FSDP stride products during that
    reconstruction. Call this once per role to retain compatibility with that
    runtime; see ``test_megabatch_pre_ns_calls_are_storage_disjoint_by_role``.

    Note: ``fullgraph=True`` specializes on the list length, so a differently sized
    tail batch costs one extra compile (48 layers at K=8 divides evenly, so none).

    Args:
        grads: Local expert gradients, each ``[E, M, N]``.
        momentum_buffers: Matching momentum buffers, modified in place.
        momentum: Momentum coefficient.
        nesterov: Whether to use Nesterov momentum.
        actives: Optional precomputed per-expert masks ``[E]``, one per input. ``None``
            derives each mask from its gradient; row-sharded experts pass the masks
            reduced over their row-shard group.

    Returns:
        pre_ns_list: Pre-Newton-Schulz updates, one per input.
        active_list: Per-expert bool masks ``[E]``, one per input.
    """
    if actives is None:
        results = [
            _compute_pre_ns_update_moe_expert_impl(grad, buf, momentum, nesterov)
            for grad, buf in zip(grads, momentum_buffers)
        ]
    else:
        results = [
            _compute_pre_ns_update_moe_expert_impl(grad, buf, momentum, nesterov, active)
            for grad, buf, active in zip(grads, momentum_buffers, actives, strict=True)
        ]
    return [r[0] for r in results], [r[1] for r in results]


def sum_over_row_shards(partials: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:  # [...] -> [...]
    """Sum per-rank FP32 partials over ``group`` in rank order.

    Replicas of a row-shard group run separate communicators, and an all-reduce may sum in a different order on
    each, so replicated experts could drift apart. Gathering the partials and summing them locally gives every
    replica the same bits. The partials are a few scalars per expert, so the gather costs the same as the
    all-reduce it replaces. Functional, so it also traces into compiled graphs.
    """
    gathered = funcol.all_gather_tensor(partials.reshape(-1), 0, group)  # [S*K], rank-major
    return gathered.view(-1, partials.numel()).sum(dim=0).view(partials.shape)  # [...]


def _expert_matrix_norms(
    matrices: list[torch.Tensor], group: dist.ProcessGroup | None, eps: float
) -> list[torch.Tensor]:  # each [E,M,N] -> [E,1,1] fp32
    """Clamped Frobenius norm of each expert matrix of every stacked tensor; summed over ``group`` when it splits
    the matrices.

    Row-sharded experts (see :func:`expert_row_shard_spec`) hold a slice of each matrix, so the squares
    are summed over the row-shard group, in one functional collective for the whole list that traces into the
    compiled apply graph.
    """
    if group is None:
        return [x.float().norm(dim=(-2, -1), keepdim=True).clamp_min(eps) for x in matrices]  # [E,1,1] each
    sumsq = torch.cat([x.float().square().sum(dim=(-2, -1)) for x in matrices])  # [sum E], this rank's slices
    norms = sum_over_row_shards(sumsq, group).sqrt().clamp_min(eps)  # [sum E]
    return [norm.view(-1, 1, 1) for norm in norms.split([x.shape[0] for x in matrices])]  # [E,1,1] each


def _apply_stacked_expert_updates(
    targets: list[torch.Tensor],
    orthos: list[torch.Tensor],
    actives: list[torch.Tensor],
    wd_factors: torch.Tensor,
    neg_adjusted_lrs: torch.Tensor,
    hyperball_radii: torch.Tensor | None = None,
    hyperball_enabled: torch.Tensor | None = None,
    normalize_hyperball_updates: bool = False,
    hyperball_eps: float = 1e-8,
    norm_group: dist.ProcessGroup | None = None,
) -> None:  # targets/orthos: [E,M,N] each, actives: [E] each, wd_factors/neg_adjusted_lrs: [N_mat]
    """Apply a whole expert-matrix batch in ONE graph (see combo_kernels note above): per-expert masked weight
    decay + scaled update, in place on each target, with the optional Hyperball normalization and retraction.

    Zeroes inactive experts in ``ortho`` here rather than in the caller: the mask is
    exactly 0 or 1, so applying it before or after the dtype cast is bit-identical,
    and doing it inside the graph saves a per-matrix eager multiply and cast.

    Each matrix's update depends only on its own tensors, so the batch runs phase by phase: the Hyperball norms
    of all matrices are taken together, one row-shard reduction per phase rather than one per matrix.
    """
    radii: list[torch.Tensor] = []
    enabled: list[torch.Tensor] = []
    if hyperball_enabled is not None:
        # The batching wrapper constructs the enable mask and radii together;
        # the mask is the control signal, while radii may contain placeholders
        # for vanilla-DION2 entries in a mixed batch.
        radii = [cast(torch.Tensor, hyperball_radii)[i].view(-1, 1, 1) for i in range(len(targets))]  # [E,1,1] each
        enabled = [hyperball_enabled[i] for i in range(len(targets))]
        if normalize_hyperball_updates:
            orthos_fp32 = [ortho.float() for ortho in orthos]
            ortho_norms = _expert_matrix_norms(orthos_fp32, norm_group, hyperball_eps)  # [E,1,1] each
            orthos = [
                torch.where(on, ortho * (radius / norm), ortho)
                for ortho, norm, radius, on in zip(orthos_fp32, ortho_norms, radii, enabled)
            ]
    for i, (target, ortho, active) in enumerate(zip(targets, orthos, actives)):
        a = active.view(-1, 1, 1).to(target.dtype)  # [E,1,1] in {0, 1}
        target.mul_(1 - a * wd_factors[i])  # [E,M,N]
        target.add_(ortho.to(target.dtype) * a * neg_adjusted_lrs[i])  # [E,M,N]
    if hyperball_enabled is not None:
        trial_norms = _expert_matrix_norms(targets, norm_group, hyperball_eps)  # [E,1,1] each
        for target, active, trial_norm, radius, on in zip(targets, actives, trial_norms, radii, enabled):
            retract = radius / trial_norm
            retract_active = active.view(-1, 1, 1) & on
            retract = torch.where(retract_active, retract, torch.ones_like(retract))
            target.mul_(retract.to(target.dtype))


_apply_stacked_expert_updates_compiled = torch.compile(
    _apply_stacked_expert_updates, fullgraph=True, options=_PRE_NS_COMPILE_OPTIONS
)


def apply_stacked_expert_updates_batched(
    local_params: list[torch.Tensor],
    orthos: list[torch.Tensor],
    actives: list[torch.Tensor],
    base_lrs: list[float | torch.Tensor],
    weight_decays: list[float],
    adjusted_lrs: list[float | torch.Tensor],
    masters: list[torch.Tensor | None],
    hyperball_radii: list[torch.Tensor | None] | None = None,
    normalize_hyperball_updates: bool = False,
    hyperball_eps: float = 1e-8,
    *,
    deterministic: bool = False,
    norm_group: dist.ProcessGroup | None = None,
) -> None:
    """Batched form of :func:`_apply_stacked_expert_matrix_update`.

    Same per-matrix semantics (per-expert masked weight decay, then the scaled
    orthogonalized update, inactive experts untouched), run as a single compiled
    graph so combo_kernels fuse across matrices.

    The learning-rate-derived scalars are passed as **tensors**, not Python floats:
    the LR changes every scheduler step, and a float would be baked into the graph
    as a constant and force a recompile on every change.

    ``masters`` is either all-None (no FP32 master weights) or all-set -- an
    optimizer-wide setting -- so the two cases are handled as whole lists.

    As with :func:`compute_pre_ns_updates_moe_expert`, every tensor within
    ``local_params`` (and within ``orthos``) must share one shape and stride, so
    callers batch one role at a time.

    When ``hyperball_radii`` is provided, direct-mode update normalization and
    post-step retraction run inside the same compiled graph as the ordinary
    decay/update math. A ``None`` entry leaves that matrix on vanilla DION2. ``norm_group`` is the
    row-shard group of row-sharded experts (every matrix of the batch shares it), over which the
    Hyperball norms are taken; ``None`` when every local expert matrix is whole.
    """
    if not local_params:
        return

    use_master = masters[0] is not None
    if use_master and any(m is None for m in masters):
        raise ValueError("master weights must be all-set or all-None across a megabatch")
    targets: list[torch.Tensor] = cast(list[torch.Tensor], masters) if use_master else local_params
    device = targets[0].device

    def _as_tensor(values: list) -> torch.Tensor:  # returns [N_mat]
        if any(isinstance(v, torch.Tensor) for v in values):
            return torch.stack([torch.as_tensor(v, device=device, dtype=torch.float32).reshape(()) for v in values])
        return torch.tensor(values, device=device, dtype=torch.float32)

    wd_factors = _as_tensor([blr * wd for blr, wd in zip(base_lrs, weight_decays, strict=True)])  # [N_mat]
    neg_adjusted_lrs = -_as_tensor(list(adjusted_lrs))  # [N_mat]

    stacked_radii = None
    hyperball_enabled = None
    if hyperball_radii is not None and any(radius is not None for radius in hyperball_radii):
        exemplar = next(radius for radius in hyperball_radii if radius is not None)
        stacked_radii = torch.stack(
            [
                radius.to(device=device, dtype=torch.float32)
                if radius is not None
                else torch.zeros_like(exemplar, device=device, dtype=torch.float32)
                for radius in hyperball_radii
            ]
        )
        hyperball_enabled = torch.tensor(
            [radius is not None for radius in hyperball_radii],
            dtype=torch.bool,
            device=device,
        ).view(-1, 1, 1, 1)

    apply = (
        _deterministic_reduction(_apply_stacked_expert_updates, combo=True, static=True)
        if deterministic
        else _apply_stacked_expert_updates_compiled
    )
    apply(
        targets,
        orthos,
        actives,
        wd_factors,
        neg_adjusted_lrs,
        stacked_radii,
        hyperball_enabled,
        normalize_hyperball_updates,
        hyperball_eps,
        norm_group,
    )

    if use_master:
        # Pure copy with nothing to fuse, so foreach is the right tool here (unlike
        # the masked math above, which needs a compiled graph).
        torch._foreach_copy_(local_params, targets)


@dataclass
class _ExpertApplyGroup:
    """Matrices from one tensor role, accumulated for a single batched apply.

    Exists so the megabatch apply issues one
    :func:`apply_stacked_expert_updates_batched` call per role.
    """

    params: list[torch.Tensor] = field(default_factory=list)  # [E,M,N] each
    orthos: list[torch.Tensor] = field(default_factory=list)  # [E,M,N] each
    actives: list[torch.Tensor] = field(default_factory=list)  # [E] each
    base_lrs: list[float | torch.Tensor] = field(default_factory=list)
    weight_decays: list[float] = field(default_factory=list)
    adjusted_lrs: list[float | torch.Tensor] = field(default_factory=list)
    masters: list[torch.Tensor | None] = field(default_factory=list)
    source_params: list[nn.Parameter] = field(default_factory=list)
    matrix_shapes: list[tuple[int, int]] = field(default_factory=list)
    logical_indices: list[int | None] = field(default_factory=list)
    update_transform: Callable[[nn.Parameter, torch.Tensor, tuple[int, int], int | None], torch.Tensor] | None = None
    post_update: Callable[[nn.Parameter, torch.Tensor, torch.Tensor | None, torch.Tensor, int | None], None] | None = (
        None
    )
    hyperball_radius_for: Callable[[nn.Parameter, int | None], torch.Tensor | None] | None = None
    normalize_hyperball_updates: bool = False
    hyperball_eps: float = 1e-8
    # Row-shard group of row-sharded experts, over which the Hyperball norms are taken.
    norm_group: dist.ProcessGroup | None = None

    def add(
        self,
        param: torch.Tensor,  # [E,M,N]
        ortho: torch.Tensor,  # [E,M,N]
        active: torch.Tensor,  # [E]
        base_lr: float | torch.Tensor,
        weight_decay: float,
        adjusted_lr: float | torch.Tensor,
        master: torch.Tensor | None,  # [E,M,N] or None
        source_param: nn.Parameter,
        matrix_shape: tuple[int, int],
        logical_index: int | None = None,
    ) -> None:
        self.params.append(param)
        self.orthos.append(ortho)
        self.actives.append(active)
        self.base_lrs.append(base_lr)
        self.weight_decays.append(weight_decay)
        self.adjusted_lrs.append(adjusted_lr)
        self.masters.append(master)
        self.source_params.append(source_param)
        self.matrix_shapes.append(matrix_shape)
        self.logical_indices.append(logical_index)

    def apply(self) -> None:
        if self.update_transform is not None:
            self.orthos = [
                self.update_transform(p, ortho, matrix_shape, logical_index)
                for p, ortho, matrix_shape, logical_index in zip(
                    self.source_params,
                    self.orthos,
                    self.matrix_shapes,
                    self.logical_indices,
                    strict=True,
                )
            ]
        apply_args = (
            self.params,
            self.orthos,
            self.actives,
            self.base_lrs,
            self.weight_decays,
            self.adjusted_lrs,
            self.masters,
        )
        if self.hyperball_radius_for is None:
            apply_stacked_expert_updates_batched(*apply_args)
        else:
            radii = [
                self.hyperball_radius_for(p, logical_index)
                for p, logical_index in zip(self.source_params, self.logical_indices, strict=True)
            ]
            apply_stacked_expert_updates_batched(
                *apply_args,
                hyperball_radii=radii,
                normalize_hyperball_updates=self.normalize_hyperball_updates,
                hyperball_eps=self.hyperball_eps,
                norm_group=self.norm_group,
            )
        if self.post_update is not None:
            for p, local_param, master, active, logical_index in zip(
                self.source_params,
                self.params,
                self.masters,
                self.actives,
                self.logical_indices,
                strict=True,
            ):
                self.post_update(p, local_param, master, active, logical_index)


# -----------------------------------------------------------------------------
# MoE expert gate_up / down pairing and split-NS helpers
# -----------------------------------------------------------------------------


def pair_moe_gate_up_down_params(
    stacked_params: list[nn.Parameter],
    param_to_name: dict[nn.Parameter, str],
) -> list[tuple[nn.Parameter, nn.Parameter]]:
    """Pair gate_up_proj [E,2I,H] params with their matching down_proj [E,H,I] params.

    Expert weights are stored output-dimension first: gate_up_proj holds the gate rows,
    then the up rows.

    Matches by replacing the ``gate_up_proj`` suffix in the parameter name with
    ``down_proj`` and looking up the result in the same stacked-param list. Validates
    shapes to confirm the pair is consistent (H and I must align across the two).

    Args:
        stacked_params: List of stacked MoE expert parameters (ndim >= 3).
        param_to_name: Mapping from parameter to its dotted name (e.g. from
            ``split_orthogonalizable_params``).

    Returns:
        List of ``(gate_up_param, down_param)`` tuples in the order they appear in
        ``stacked_params``.

    Raises:
        ValueError: If any ``gate_up_proj`` parameter has no matching ``down_proj``
            in the list, or if shapes are inconsistent.
    """
    stacked_ids = {id(p) for p in stacked_params}
    name_to_param: dict[str, nn.Parameter] = {v: k for k, v in param_to_name.items() if id(k) in stacked_ids}

    pairs: list[tuple[nn.Parameter, nn.Parameter]] = []
    unmatched: list[str] = []

    for p in stacked_params:
        name = param_to_name.get(p, "")
        if "gate_up_proj" not in name:
            continue
        down_name = name.replace("gate_up_proj", "down_proj")
        down_param = name_to_param.get(down_name)
        if down_param is None:
            unmatched.append(name)
            continue

        # Validate shapes: gate_up [E, 2I, H], down [E, H, I]
        gu_shape = tuple(p.shape)
        d_shape = tuple(down_param.shape)
        if (
            len(gu_shape) != 3
            or len(d_shape) != 3
            or gu_shape[0] != d_shape[0]  # E == E
            or gu_shape[2] != d_shape[1]  # H == H
            or gu_shape[1] != 2 * d_shape[2]  # 2I == 2I
        ):
            raise ValueError(
                f"Shape mismatch for MoE gate_up/down pair '{name}' / '{down_name}': "
                f"gate_up {gu_shape}, down {d_shape}. "
                f"Expected gate_up [E, 2I, H] and down [E, H, I] with matching E, H, I."
            )
        pairs.append((p, down_param))

    if unmatched:
        raise ValueError(
            f"split_expert_gate_up=True but gate_up_proj params have no matching "
            f"down_proj counterpart in stacked_params: {unmatched}"
        )

    return pairs


def validate_split_expert_ns_config(
    split_expert_gate_up: bool,
    batch_split_expert_ns: bool,
    *,
    fraction: float | None = None,
) -> None:
    """Validate split-expert Newton-Schulz configuration options.

    Args:
        split_expert_gate_up: Whether to split gate_up into gate+up before NS.
        batch_split_expert_ns: Whether to batch gate+up+down into one NS call.
        fraction: DION2 submatrix fraction; must be 1.0 when splitting experts.

    Raises:
        ValueError: If the combination of options is invalid.
    """
    if batch_split_expert_ns and not split_expert_gate_up:
        raise ValueError(
            "batch_split_expert_ns=True requires split_expert_gate_up=True "
            "(cannot batch NS for unsplit gate_up matrices)."
        )
    if fraction is not None and fraction != 1.0 and split_expert_gate_up:
        raise ValueError(
            f"split_expert_gate_up=True requires fraction=1.0 (full-matrix NS), "
            f"got fraction={fraction}. Submatrix selection is unsupported for split experts."
        )


# -----------------------------------------------------------------------------
# Row-sharded stacked experts (expert parallelism + expert FSDP)
#
# With expert parallelism, a stacked expert parameter [E, M, N] is sharded on dim 0
# across the EP axis and on one matrix dim across the expert-FSDP axis. Expert weights
# are stored output-dimension first, and expert FSDP shards their input-feature dim 2,
# so each rank holds a column slice [E_local, M, N_local] of its experts, i.e. a row
# slice of each matrix's transpose (``ExpertRowShardSpec.row_view``). Newton-Schulz
# needs whole matrices. The helpers below give these params the same transpose the
# dense DION2 path uses: momentum runs on the local slices, a forward all-to-all over
# the shard group hands every rank whole matrices, each rank orthogonalizes its own,
# and a reverse all-to-all returns the slices. NS commutes with transposition, so
# working on the transposed view does not change the result. A dim-1 (row) shard is
# handled the same way without the transpose.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpertRowShardSpec:
    """Shard group of a stacked expert parameter whose expert matrices are split.

    "Rows" are the rows of :meth:`row_view`: the matrix rows (dim 1) when
    ``shard_dim == 1``, or the rows of each matrix's transpose (dim 2, the input
    features of output-first expert weights) when ``shard_dim == 2``.

    Attributes:
        process_group: Process group of the mesh dimension that shards ``shard_dim``.
        group_size: Number of ranks in ``process_group`` (always > 1).
        group_rank: This rank's coordinate along that mesh dimension, which is also
            its rank in ``process_group`` and the index of the row chunk it holds.
        expert_shards: Product of the mesh-dimension sizes that shard dim 0 (the
            expert axis), i.e. how many ways the experts are partitioned.
        shard_dim: The split matrix dim of the stacked ``[E, M, N]`` parameter, 1 or 2.
    """

    process_group: dist.ProcessGroup
    group_size: int
    group_rank: int
    expert_shards: int
    shard_dim: int = 1

    def row_view(self, tensor: torch.Tensor) -> torch.Tensor:  # [...,M,N] -> [...,M,N] or [...,N,M]
        """View ``tensor`` so that the split dim is the row dim (dim -2); self-inverse."""
        return tensor.mT if self.shard_dim == 2 else tensor


def expert_row_shard_spec(p: nn.Parameter, name: str = "unknown") -> ExpertRowShardSpec | None:
    """Validate a stacked expert parameter's layout and return its row-shard group.

    Supported layouts shard dim 0 (the expert axis) on any number of mesh dimensions
    and one matrix dim (1 or 2) on at most one. A matrix-dim shard over a size-1 mesh
    dimension leaves the matrices whole, so it is treated like no row sharding.

    Args:
        p: Stacked expert parameter ``[E, M, N]``, plain tensor or DTensor.
        name: Parameter name used in error messages.

    Returns:
        ``None`` when every local expert matrix is whole (no Newton-Schulz
        communication needed), otherwise the row-shard group.

    Raises:
        NotImplementedError: For strided shards, or matrix dims sharded on more than
            one mesh dimension.
    """
    if not isinstance(p, DTensor):
        return None
    mesh = p.device_mesh
    expert_shards = 1
    row_mesh_dim: int | None = None
    row_shard_dim = 1
    for mesh_dim, placement in enumerate(p.placements):
        if not placement.is_shard():
            continue
        # ``type(...) is Shard`` rejects ``_StridedShard``, whose local slices are not
        # contiguous row ranges.
        shard_dim = placement.dim if type(placement) is Shard else None  # type: ignore[attr-defined]
        if shard_dim not in (0, 1, 2):
            raise NotImplementedError(
                "Stacked-expert orthogonalization supports plain shards of the expert dim (0) and "
                f"one expert-matrix dim (1 or 2) only; got placement {placement} for '{name}'."
            )
        if shard_dim == 0:
            expert_shards *= mesh.size(mesh_dim)
        elif row_mesh_dim is not None:
            raise NotImplementedError(
                f"Stacked-expert orthogonalization supports row sharding on one mesh dim; '{name}' has "
                f"placements {p.placements}."
            )
        else:
            row_mesh_dim = mesh_dim
            row_shard_dim = shard_dim
    if row_mesh_dim is None or mesh.size(row_mesh_dim) == 1:
        return None
    return ExpertRowShardSpec(
        process_group=mesh.get_group(row_mesh_dim),
        group_size=mesh.size(row_mesh_dim),
        group_rank=mesh.get_local_rank(row_mesh_dim),
        expert_shards=expert_shards,
        shard_dim=row_shard_dim,
    )


def expert_axis_shards(p: nn.Parameter) -> int | None:
    """How many ways a stacked expert parameter's expert axis (dim 0) is partitioned.

    Returns:
        The product of the mesh-dimension sizes that shard dim 0 of a DTensor (1 when
        none does), or ``None`` for a plain tensor, whose layout does not record it.
    """
    if not isinstance(p, DTensor):
        return None
    return math.prod(p.device_mesh.size(mesh_dim) for mesh_dim, pl in enumerate(p.placements) if pl.is_shard(0))


def _gather_whole_expert_matrices(
    local: torch.Tensor,
    rows: int,
    spec: ExpertRowShardSpec,
) -> torch.Tensor:  # local: [T,local_M,N], returns [W,M,N]
    """Forward all-to-all: turn row slices of ``T`` matrices into whole matrices.

    Every rank of the row-shard group holds the same ``T`` matrices (one row chunk
    each, ``torch.chunk`` semantics, so trailing chunks may be short or empty). After
    the exchange, rank ``r`` holds whole matrices ``[r * W, (r + 1) * W)`` with
    ``W = ceil(T / G)``; slots past ``T`` are zero padding. The pack is BF16, the
    precision Newton-Schulz casts its input to anyway.

    Args:
        local: This rank's row slices, ``[T, local_M, N]``.
        rows: Global row count ``M`` of each matrix.
        spec: Row-shard group.

    Returns:
        Whole matrices owned by this rank, ``[W, M, N]`` BF16.
    """
    group_size = spec.group_size
    num_matrices, local_rows, cols = local.shape
    chunk = math.ceil(rows / group_size)
    expected_rows = max(0, min(rows - spec.group_rank * chunk, chunk))
    if local_rows != expected_rows:
        raise RuntimeError(
            f"Row-sharded expert slice has {local_rows} rows on group rank {spec.group_rank}; expected "
            f"{expected_rows} for {rows} rows over {group_size} ranks."
        )
    width = math.ceil(num_matrices / group_size)
    send = local.new_zeros((group_size * width, chunk, cols), dtype=torch.bfloat16)  # [G*W,C,N]
    send[:num_matrices, :local_rows].copy_(local)
    recv = torch.empty_like(send)  # [G*W,C,N]
    # Block j of ``send`` (matrices [j*W, (j+1)*W)) goes to rank j; block s of
    # ``recv`` is rank s's row chunk of the matrices this rank owns.
    dist.all_to_all_single(recv, send, group=spec.process_group)
    del send
    return (
        recv.view(group_size, width, chunk, cols).transpose(0, 1).reshape(width, group_size * chunk, cols)[:, :rows]
    )  # [W,M,N]


def _scatter_whole_expert_matrices(
    owned: torch.Tensor,
    num_matrices: int,
    local_rows: int,
    spec: ExpertRowShardSpec,
) -> torch.Tensor:  # owned: [W,M,N], returns [T,local_M,N]
    """Reverse all-to-all: return each rank's row slice of the matrices this rank owns.

    Inverse of :func:`_gather_whole_expert_matrices`.

    Args:
        owned: Whole matrices owned by this rank, ``[W, M, N]``.
        num_matrices: ``T``, the number of real (non-padding) matrices.
        local_rows: Number of rows of each matrix this rank holds.
        spec: Row-shard group.

    Returns:
        This rank's row slices of all ``T`` matrices, ``[T, local_M, N]``.
    """
    group_size = spec.group_size
    width, rows, cols = owned.shape
    chunk = math.ceil(rows / group_size)
    padded = owned.new_zeros((width, group_size * chunk, cols))  # [W,G*C,N]
    padded[:, :rows].copy_(owned)
    send = padded.view(width, group_size, chunk, cols).transpose(0, 1).contiguous()  # [G,W,C,N]
    del padded
    recv = torch.empty_like(send)  # [G,W,C,N]
    # Block j of ``send`` is row chunk j of the owned matrices, returned to rank j;
    # block s of ``recv`` is this rank's row chunk of matrices [s*W, (s+1)*W).
    dist.all_to_all_single(recv, send, group=spec.process_group)
    del send
    return recv.view(group_size * width, chunk, cols)[:num_matrices, :local_rows]  # [T,local_M,N]


def _all_reduce_expert_activity(
    grads_by_role: list[list[torch.Tensor]],
    spec: ExpertRowShardSpec,
) -> list[list[torch.Tensor]]:  # grads: [E,local_M,N] each, returns [E] each
    """Return per-expert "was routed to" masks agreed across the row-shard group.

    Each rank sees only a row slice of an expert's gradient, so a slice-local test
    could disagree across ranks. One MAX all-reduce of all masks makes an expert
    active on every rank if any of its row slices has a nonzero gradient.

    Args:
        grads_by_role: Local gradient slices grouped by role (e.g. gate, up, down).
        spec: Row-shard group shared by every gradient.

    Returns:
        Bool masks ``[E]`` with the same nesting as ``grads_by_role``.
    """
    local = [grad.ne(0).any(dim=-1).any(dim=-1) for role in grads_by_role for grad in role]  # [E] each
    if not local:
        return [[] for _ in grads_by_role]
    flat = torch.cat(local).to(torch.uint8)  # [sum E]
    dist.all_reduce(flat, op=dist.ReduceOp.MAX, group=spec.process_group)
    masks = list(flat.bool().split([mask.numel() for mask in local]))
    out: list[list[torch.Tensor]] = []
    offset = 0
    for role in grads_by_role:
        out.append(masks[offset : offset + len(role)])
        offset += len(role)
    return out


def _orthogonalize_row_sharded_expert_stacks(
    stacks: list[tuple[torch.Tensor, int, bool]],
    spec: ExpertRowShardSpec,
    ns_steps: int,
    ns_coefficients: str = "keller_jordan",
    *,
    deterministic: bool = False,
) -> list[torch.Tensor]:
    """Newton-Schulz on row-sharded expert matrices via forward/reverse all-to-all.

    Args:
        stacks: ``(local, rows, transpose)`` per stack. ``local`` is ``[T, local_M, N]``
            row slices of ``T`` matrices with ``rows`` global rows; ``transpose`` runs
            NS on the transposed whole matrices so stacks of transposed layouts (e.g.
            ``down`` ``[I, H]`` next to gate/up ``[H, I]``) share one batched NS call.
            NS commutes with transposition, so this does not change the result.
        spec: Row-shard group shared by every stack.
        ns_steps: Number of Newton-Schulz iterations.
        ns_coefficients: Newton-Schulz coefficient set in :data:`NS_COEFFICIENT_SETS`.
        deterministic: Use deterministic reductions in the quintic graph.

    Returns:
        Orthogonalized row slices, one ``[T, local_M, N]`` BF16 tensor per stack.
    """
    owned: list[torch.Tensor] = []
    for local, rows, transpose in stacks:
        whole = _gather_whole_expert_matrices(local, rows, spec)  # [W,M,N]
        owned.append(whole.mT if transpose else whole)  # [W,M,N] or [W,N,M]
    counts = [matrices.shape[0] for matrices in owned]
    if all(matrices.shape[-2:] == owned[0].shape[-2:] for matrices in owned):
        packed = torch.cat(owned, dim=0)  # [sum W,M,N]
        del owned
        orthos = list(
            newton_schulz_batched(
                packed, steps=ns_steps, coefficients=ns_coefficients, deterministic=deterministic
            ).split(counts, dim=0)
        )
        del packed
    else:
        orthos = [
            newton_schulz_batched(matrices, steps=ns_steps, coefficients=ns_coefficients, deterministic=deterministic)
            for matrices in owned
        ]
        del owned
    results: list[torch.Tensor] = []
    for (local, _rows, transpose), ortho in zip(stacks, orthos, strict=True):
        whole_ortho = ortho.mT if transpose else ortho  # [W,M,N]
        results.append(_scatter_whole_expert_matrices(whole_ortho, local.shape[0], local.shape[1], spec))
    return results


def create_moe_megabatches(
    split_expert_pairs: list[tuple[nn.Parameter, nn.Parameter]],
    world_size: int,
    max_moe_expert_ns_matrices: int,
    row_shard_spec_for: Callable[[nn.Parameter], ExpertRowShardSpec | None] | None = None,
) -> list[list[tuple[nn.Parameter, nn.Parameter]]]:
    """Group split expert pairs into K-layer Newton-Schulz batches.

    Pairs with the same ``(gate_up_shape, down_shape)`` are grouped into batches of
    K consecutive pairs. K is derived from the matrix budget:

        K = max(1, max_moe_expert_ns_matrices // (3 * E_local))

    where ``E_local = ceil(gate_up.shape[0] / S)`` and ``S`` is how many ways the
    experts are partitioned: :func:`expert_axis_shards` for a DTensor, ``world_size``
    for a plain tensor. Expressing the knob as a matrix budget rather than a layer count keeps the NS working set stable when the
    expert shard count changes, so one config does not silently blow up memory on a
    different mesh.

    Row-sharded experts (see :func:`expert_row_shard_spec`) are redistributed over
    their ``G``-rank row-shard group before NS, so each rank orthogonalizes about
    ``3 * K * E_local / G`` whole matrices per round, with ``E_local`` taken from the
    expert-axis sharding. For them, ``K = max(1, max_moe_expert_ns_matrices * G //
    (3 * E_local))``.

    Called once at ``categorize_params`` time; the plan is frozen for the run.

    Args:
        split_expert_pairs: ``(gate_up, down)`` parameter pairs to group.
        world_size: Expert shard count used to derive ``E_local`` for plain-tensor
            experts. DTensor experts take it from their placements instead: a caller's
            world size (e.g. DION2's dense FSDP shard size) need not match their expert
            axis under expert parallelism.
        max_moe_expert_ns_matrices: Matrix budget per NS call; ``<= 0`` means K=1
            (one pair per NS call, equivalent to single-layer split batching but
            routed through the megabatch dispatch).
        row_shard_spec_for: Optional lookup returning a parameter's row-shard group;
            ``None`` (the default) treats every expert matrix as whole on its rank.

    Returns:
        Batches of pairs, each batch being one NS round.
    """
    if not split_expert_pairs:
        return []

    # Group pairs by shape (identical on all ranks; use global shape).
    shape_groups: dict[tuple, list[tuple[nn.Parameter, nn.Parameter]]] = {}
    for gate_up, down in split_expert_pairs:
        key = (tuple(gate_up.shape), tuple(down.shape))
        shape_groups.setdefault(key, []).append((gate_up, down))

    megabatches: list[list[tuple[nn.Parameter, nn.Parameter]]] = []
    for (gu_shape, _down_shape), pairs in shape_groups.items():
        E_total = gu_shape[0]
        row_shard = row_shard_spec_for(pairs[0][0]) if row_shard_spec_for is not None else None
        if row_shard is None:
            row_group_size = 1
            expert_shards = expert_axis_shards(pairs[0][0])
            if expert_shards is None:
                expert_shards = max(1, world_size)
            E_local = max(1, math.ceil(E_total / expert_shards))
        else:
            row_group_size = row_shard.group_size
            E_local = max(1, math.ceil(E_total / row_shard.expert_shards))
        if max_moe_expert_ns_matrices <= 0:
            K = 1
        else:
            K = max(1, max_moe_expert_ns_matrices * row_group_size // (3 * E_local))
        for i in range(0, len(pairs), K):
            megabatches.append(pairs[i : i + K])
        log.info(
            f"MoE megabatch: shape {gu_shape}, {len(pairs)} pairs, "
            f"E_local={E_local}, row_shard_group={row_group_size}, K={K}, "
            f"{math.ceil(len(pairs) / K)} NS rounds"
        )

    log.info(
        f"MoE expert megabatch plan: {len(split_expert_pairs)} pairs -> "
        f"{len(megabatches)} NS rounds "
        f"(max_moe_expert_ns_matrices={max_moe_expert_ns_matrices})"
    )
    return megabatches


@torch.compile(fullgraph=True)
def zeropower_via_newtonschulz5_batched_groups(
    matrices: tuple[torch.Tensor, ...],
    steps: int,
    coefficients: str = "keller_jordan",
) -> tuple[torch.Tensor, ...]:  # matrices: [E,M,N] each, returns [E,M,N] each
    """Cat equal-shaped [E, M, N] stacks along dim 0, run one batched NS, split back.

    All tensors in ``matrices`` must share the same ``[E, M, N]`` shape. They are
    concatenated into ``[len(matrices)*E, M, N]``, orthogonalized in a single
    :func:`zeropower_via_newtonschulz5_batched` call, then split back so the i-th
    output tensor corresponds to the i-th input tensor.

    Args:
        matrices: Tuple of same-shape ``[E, M, N]`` tensors.
        steps: Number of Newton-Schulz iterations.

    Returns:
        Tuple of orthogonalized tensors, one per input, each ``[E, M, N]``.
    """
    E = matrices[0].shape[0]
    packed = torch.cat(matrices, dim=0)  # [len(matrices)*E, M, N]
    packed_ortho = newton_schulz_batched(packed, steps=steps, coefficients=coefficients)  # [len(matrices)*E, M, N]
    return tuple(packed_ortho.split(E, dim=0))  # [E,M,N] each


# -----------------------------------------------------------------------------
# Dataclasses and per-parameter helpers shared across _step_stacked_* helpers
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class _StackedExpertStepContext:
    """Immutable bundle of optimizer context passed through stacked-expert step helpers."""

    optimizer_state: MutableMapping  # self.state (param -> state dict)
    param_to_name: dict[Any, str]  # param -> dotted name
    param_to_master: dict[int, torch.Tensor]  # id(param) -> FP32 master tensor
    master_weights: bool
    momentum: float
    nesterov: bool
    ns_steps: int
    batch_split_expert_ns: bool
    profile_phases: bool  # emit torch.profiler + NVTX ranges for moe.megabatch.{pre_ns,ns,apply}
    base_lr_for: Callable[[nn.Parameter], "float | torch.Tensor"]
    weight_decay_for: Callable[[nn.Parameter], float]
    adjusted_lr_for: Callable[["tuple[int, ...]", "float | torch.Tensor"], "float | torch.Tensor"]
    adjusted_lr_for_param: (
        Callable[[nn.Parameter, "tuple[int, ...]", "float | torch.Tensor"], "float | torch.Tensor"] | None
    ) = None
    update_transform: Callable[[nn.Parameter, torch.Tensor, "tuple[int, int]", "int | None"], torch.Tensor] | None = (
        None
    )
    post_update: (
        Callable[[nn.Parameter, torch.Tensor, "torch.Tensor | None", torch.Tensor, "int | None"], None] | None
    ) = None
    hyperball_radius_for: Callable[[nn.Parameter, "int | None"], torch.Tensor | None] | None = None
    normalize_hyperball_updates: bool = False
    hyperball_eps: float = 1e-8
    ns_coefficients: str = "keller_jordan"
    deterministic_reductions: bool = False
    # Opt-in support for row-sharded experts (expert parallelism + expert FSDP).
    # ``None`` keeps the original contract: only expert-axis (dim 0) sharding.
    row_shard_spec_for: Callable[[nn.Parameter], ExpertRowShardSpec | None] | None = None


@dataclass(frozen=True)
class _PreparedStackedExpertParam:
    """Validated local tensors for one stacked-expert parameter, ready for NS."""

    local_param: torch.Tensor  # local model weight shard (not DTensor)
    local_grad: torch.Tensor  # local gradient shard
    momentum: torch.Tensor  # momentum buffer, FP32 (local)
    master: torch.Tensor | None  # local FP32 master weight, or None


def _prepare_stacked_expert_param(
    p: nn.Parameter,
    context: _StackedExpertStepContext,
) -> _PreparedStackedExpertParam:
    """Validate DTensor placement, initialize optimizer state, and return local tensors.

    Args:
        p: Stacked MoE expert parameter (may be a DTensor).
        context: Optimizer context (state dict, flags, etc.).

    Returns:
        :class:`_PreparedStackedExpertParam` with validated local tensor views.

    Raises:
        NotImplementedError: If the DTensor is sharded on a non-expert dim (dim != 0),
            unless ``context.row_shard_spec_for`` is set, in which case
            :func:`expert_row_shard_spec` decides which layouts are supported.
        NotImplementedError: If the local tensor is not 3-D.
    """
    if context.row_shard_spec_for is not None:
        # Validates the layout; row-sharded experts are redistributed by the callers.
        context.row_shard_spec_for(p)
    elif isinstance(p, DTensor):
        for placement in p.placements:
            if placement.is_shard() and placement.dim != 0:
                raise NotImplementedError(
                    "Stacked-expert orthogonalization requires sharding on the expert "
                    f"dim (0); got placement {placement} for "
                    f"'{context.param_to_name.get(p, 'unknown')}'."
                )

    local_grad = get_local_tensor_if_DTensor(p.grad)
    # Detached: the gate/up halves are separate in-place targets of one fused weight, and a
    # torch.compile recompile of the second half's update would otherwise inspect an autograd
    # view whose base the first half's update already modified (an error). Same storage.
    local_param = get_local_tensor_if_DTensor(p).detach()

    if local_grad.ndim != 3:
        raise NotImplementedError(
            f"Stacked-expert orthogonalization supports 3D params [E, M, N]; "
            f"got shape {tuple(local_grad.shape)} for '{context.param_to_name.get(p, 'unknown')}'."
        )

    # setdefault (not ``[p]``) so any MutableMapping works, not just the
    # defaultdict(dict) that torch.optim.Optimizer.state happens to be.
    state = context.optimizer_state.setdefault(p, {})
    # Hyperball may initialize its radius state before the first optimizer step,
    # so state can be non-empty even though momentum has not been created yet.
    if "momentum_buffer" not in state:
        state["momentum_buffer"] = torch.zeros_like(p).float()

    master = None
    if context.master_weights:
        master = get_local_tensor_if_DTensor(context.param_to_master[id(p)])

    return _PreparedStackedExpertParam(
        local_param=local_param,
        local_grad=local_grad,
        momentum=get_local_tensor_if_DTensor(state["momentum_buffer"]),
        master=master,
    )


def _apply_stacked_expert_matrix_update(
    local_param: torch.Tensor,
    ortho: torch.Tensor,
    active: torch.Tensor,
    matrix_shape: tuple[int, int],
    p: nn.Parameter,
    context: _StackedExpertStepContext,
    master: torch.Tensor | None = None,
    logical_index: int | None = None,
) -> None:
    """Apply per-expert masked weight decay and orthogonalized update.

    Inactive experts (``active[e] == False``) receive neither weight decay nor an
    update -- their weight tensor is left completely untouched.

    Args:
        local_param: Local model weight view to update in-place, shape ``[E, M, N]``.
        ortho: Orthogonalized update, same shape as ``local_param``. Must already be
            zeroed for inactive experts (``ortho * active.view(-1,1,1)``).
        active: Per-expert bool mask ``[E]``.
        matrix_shape: ``(M, N)`` tuple used for LR scaling (the per-expert matrix dims).
        p: The original ``nn.Parameter`` (used only for per-group lr / wd lookup).
        context: Optimizer context.
        master: FP32 master weight for ``local_param``, or ``None``.
        logical_index: Optional logical-matrix index within a fused parameter.
            Split gate/up projections use 0/1; ordinary expert matrices use None.
    """
    if context.update_transform is not None:
        ortho = context.update_transform(p, ortho, matrix_shape, logical_index)

    base_lr = context.base_lr_for(p)
    wd = context.weight_decay_for(p)
    adjusted_lr = (
        context.adjusted_lr_for_param(p, matrix_shape, base_lr)
        if context.adjusted_lr_for_param is not None
        else context.adjusted_lr_for(matrix_shape, base_lr)
    )

    if context.hyperball_radius_for is None:
        # Preserve the historical eager path when Hyperball is disabled.
        if master is not None:
            a_wd = active.view(-1, 1, 1).to(master.dtype)
            master.mul_(1 - a_wd * (base_lr * wd))
            master.add_(ortho.float() * (-adjusted_lr))
            local_param.copy_(master)
        else:
            a_wd = active.view(-1, 1, 1).to(local_param.dtype)
            local_param.mul_(1 - a_wd * (base_lr * wd))
            local_param.add_(ortho.to(local_param.dtype) * (-adjusted_lr))
    else:
        radius = context.hyperball_radius_for(p, logical_index)
        row_shard = context.row_shard_spec_for(p) if context.row_shard_spec_for is not None else None
        apply_stacked_expert_updates_batched(
            [local_param],
            [ortho],
            [active],
            [base_lr],
            [wd],
            [adjusted_lr],
            [master],
            [radius],
            context.normalize_hyperball_updates,
            context.hyperball_eps,
            deterministic=context.deterministic_reductions,
            norm_group=None if row_shard is None else row_shard.process_group,
        )

    if context.post_update is not None:
        context.post_update(p, local_param, master, active, logical_index)


def _step_one_stacked_expert_param(
    p: nn.Parameter,
    context: _StackedExpertStepContext,
) -> None:
    """Historical whole-param path: pre_NS -> batched NS over all local experts -> apply.

    Used for stacked expert params that are NOT part of a gate_up / down pair (i.e.
    ``split_expert_gate_up`` is False, or the param has no matching counterpart).
    Row-sharded params agree on expert activity across their row-shard group and
    run NS on whole matrices reassembled by all-to-all.
    """
    prep = _prepare_stacked_expert_param(p, context)
    row_shard = context.row_shard_spec_for(p) if context.row_shard_spec_for is not None else None
    if row_shard is None:
        pre_ns, active = compute_pre_ns_update_moe_expert(
            prep.local_grad,
            prep.momentum,
            momentum=context.momentum,
            nesterov=context.nesterov,
            deterministic=context.deterministic_reductions,
        )
    else:
        ((group_active,),) = _all_reduce_expert_activity([[prep.local_grad]], row_shard)
        pre_ns, active = compute_pre_ns_update_moe_expert(
            prep.local_grad,
            prep.momentum,
            momentum=context.momentum,
            nesterov=context.nesterov,
            deterministic=context.deterministic_reductions,
            active=group_active,
        )
    if row_shard is None:
        ortho = newton_schulz_batched(
            pre_ns,
            steps=context.ns_steps,
            coefficients=context.ns_coefficients,
            deterministic=context.deterministic_reductions,
        )
    else:
        (ortho,) = _orthogonalize_row_sharded_expert_stacks(
            [(row_shard.row_view(pre_ns), p.shape[row_shard.shard_dim], False)],
            row_shard,
            context.ns_steps,
            context.ns_coefficients,
            deterministic=context.deterministic_reductions,
        )  # row view of the local slice
        ortho = row_shard.row_view(ortho)  # [E,local_M,N] or [E,M,local_N], matching the local slice
    ortho = ortho * active.view(-1, 1, 1).to(ortho.dtype)
    _apply_stacked_expert_matrix_update(
        prep.local_param,
        ortho,
        active,
        tuple(p.shape[-2:]),
        p,
        context,
        prep.master,
    )


def _step_split_stacked_expert_pair(
    gate_up_param: nn.Parameter,
    down_param: nn.Parameter,
    context: _StackedExpertStepContext,
) -> None:
    """Split gate_up into gate+up, run pre_NS on each plus down, optionally batch NS.

    When ``context.batch_split_expert_ns`` is True, the three [E, I, H] pre-NS
    matrices (gate, up, transposed-down) are orthogonalized in a single
    :func:`zeropower_via_newtonschulz5_batched_groups` call. When False, three
    separate NS calls are made.

    Args:
        gate_up_param: Combined gate+up projection, shape ``[E, 2I, H]`` (gate rows, then up rows).
        down_param: Down projection, shape ``[E, H, I]``.
        context: Optimizer context.
    """
    if gate_up_param.grad is None and down_param.grad is None:
        return

    gate_up_prep: _PreparedStackedExpertParam | None = None
    gate_pre: torch.Tensor | None = None
    up_pre: torch.Tensor | None = None
    gate_active: torch.Tensor | None = None
    up_active: torch.Tensor | None = None

    if gate_up_param.grad is not None:
        gate_up_prep = _prepare_stacked_expert_param(gate_up_param, context)
        gate_grad, up_grad = gate_up_prep.local_grad.chunk(2, dim=-2)
        gate_mom, up_mom = gate_up_prep.momentum.chunk(2, dim=-2)
        gate_pre, gate_active = compute_pre_ns_update_moe_expert(
            gate_grad, gate_mom, momentum=context.momentum, nesterov=context.nesterov
        )
        up_pre, up_active = compute_pre_ns_update_moe_expert(
            up_grad, up_mom, momentum=context.momentum, nesterov=context.nesterov
        )

    down_prep: _PreparedStackedExpertParam | None = None
    down_pre: torch.Tensor | None = None
    down_active: torch.Tensor | None = None

    if down_param.grad is not None:
        down_prep = _prepare_stacked_expert_param(down_param, context)
        down_pre, down_active = compute_pre_ns_update_moe_expert(
            down_prep.local_grad,
            down_prep.momentum,
            momentum=context.momentum,
            nesterov=context.nesterov,
        )

    if context.batch_split_expert_ns:
        # Pack gate, up, transposed-down into one batched NS call.
        matrices: list[torch.Tensor] = []
        if gate_up_prep is not None:
            matrices.extend([gate_pre, up_pre])  # type: ignore[list-item]
        if down_prep is not None:
            matrices.append(down_pre.mT)  # type: ignore[union-attr]  # [E,I,H]

        if matrices:
            orthos = zeropower_via_newtonschulz5_batched_groups(
                tuple(matrices), steps=context.ns_steps, coefficients=context.ns_coefficients
            )
            o_idx = 0
            if gate_up_prep is not None:
                gate_ortho = orthos[o_idx] * gate_active.view(-1, 1, 1).to(orthos[o_idx].dtype)  # type: ignore[union-attr]
                up_ortho = orthos[o_idx + 1] * up_active.view(-1, 1, 1).to(orthos[o_idx + 1].dtype)  # type: ignore[union-attr]
                o_idx += 2
                gate_rows = gate_up_prep.local_param.shape[-2] // 2
                matrix_shape = (gate_rows, gate_up_prep.local_param.shape[-1])
                gate_master = gate_up_prep.master[..., :gate_rows, :] if gate_up_prep.master is not None else None
                up_master = gate_up_prep.master[..., gate_rows:, :] if gate_up_prep.master is not None else None
                _apply_stacked_expert_matrix_update(
                    gate_up_prep.local_param[..., :gate_rows, :],
                    gate_ortho,
                    gate_active,
                    matrix_shape,
                    gate_up_param,
                    context,
                    gate_master,  # type: ignore[arg-type]
                    logical_index=0,
                )
                _apply_stacked_expert_matrix_update(
                    gate_up_prep.local_param[..., gate_rows:, :],
                    up_ortho,
                    up_active,
                    matrix_shape,
                    gate_up_param,
                    context,
                    up_master,  # type: ignore[arg-type]
                    logical_index=1,
                )
            if down_prep is not None:
                d_ortho_t = orthos[o_idx]  # still transposed: [E, I, H]
                d_ortho = d_ortho_t.mT  # back to [E, H, I]
                d_ortho = d_ortho * down_active.view(-1, 1, 1).to(d_ortho.dtype)  # type: ignore[union-attr]
                _apply_stacked_expert_matrix_update(
                    down_prep.local_param,
                    d_ortho,
                    down_active,
                    tuple(down_param.shape[-2:]),
                    down_param,
                    context,
                    down_prep.master,  # type: ignore[arg-type]
                )
    else:
        # Sequential: separate NS calls for gate, up, and down.
        if gate_up_prep is not None:
            gate_rows = gate_up_prep.local_param.shape[-2] // 2
            matrix_shape = (gate_rows, gate_up_prep.local_param.shape[-1])
            gate_master = gate_up_prep.master[..., :gate_rows, :] if gate_up_prep.master is not None else None
            up_master = gate_up_prep.master[..., gate_rows:, :] if gate_up_prep.master is not None else None

            gate_ortho = newton_schulz_batched(gate_pre, steps=context.ns_steps, coefficients=context.ns_coefficients)  # type: ignore[arg-type]
            gate_ortho = gate_ortho * gate_active.view(-1, 1, 1).to(gate_ortho.dtype)  # type: ignore[union-attr]
            up_ortho = newton_schulz_batched(up_pre, steps=context.ns_steps, coefficients=context.ns_coefficients)  # type: ignore[arg-type]
            up_ortho = up_ortho * up_active.view(-1, 1, 1).to(up_ortho.dtype)  # type: ignore[union-attr]

            _apply_stacked_expert_matrix_update(
                gate_up_prep.local_param[..., :gate_rows, :],
                gate_ortho,
                gate_active,
                matrix_shape,
                gate_up_param,
                context,
                gate_master,  # type: ignore[arg-type]
                logical_index=0,
            )
            _apply_stacked_expert_matrix_update(
                gate_up_prep.local_param[..., gate_rows:, :],
                up_ortho,
                up_active,
                matrix_shape,
                gate_up_param,
                context,
                up_master,  # type: ignore[arg-type]
                logical_index=1,
            )

        if down_prep is not None:
            d_ortho = newton_schulz_batched(down_pre, steps=context.ns_steps, coefficients=context.ns_coefficients)  # type: ignore[arg-type]
            d_ortho = d_ortho * down_active.view(-1, 1, 1).to(d_ortho.dtype)  # type: ignore[union-attr]
            _apply_stacked_expert_matrix_update(
                down_prep.local_param,
                d_ortho,
                down_active,
                tuple(down_param.shape[-2:]),
                down_param,
                context,
                down_prep.master,  # type: ignore[arg-type]
            )


@contextlib.contextmanager
def _nvtx_phase(name: str, enabled: bool) -> Generator[None, None, None]:
    """Context manager that wraps a block with profiler + NVTX range when enabled."""
    if enabled:
        with torch.profiler.record_function(name), torch.cuda.nvtx.range(name):
            yield
    else:
        yield


def _pairs_row_shard_spec(
    pairs: list[tuple[nn.Parameter, nn.Parameter]],
    context: _StackedExpertStepContext,
) -> ExpertRowShardSpec | None:
    """Return the row-shard group shared by every parameter in ``pairs``, if any.

    Raises:
        NotImplementedError: If only some of the parameters are row-sharded, they are
            row-sharded over different groups, or they shard dim 1: that would split the
            output-first ``gate_up`` rows between the gate and up halves.
    """
    if context.row_shard_spec_for is None:
        return None
    specs = [context.row_shard_spec_for(param) for pair in pairs for param in pair]
    if all(spec is None for spec in specs):
        return None
    first = specs[0]
    if first is None or any(
        spec is None
        or spec.process_group is not first.process_group
        or spec.group_size != first.group_size
        or spec.group_rank != first.group_rank
        for spec in specs
    ):
        names = [context.param_to_name.get(param, "unknown") for pair in pairs for param in pair]
        raise NotImplementedError(
            f"Stacked-expert megabatch mixes expert parameters with different row sharding: {names}."
        )
    if any(spec.shard_dim != 2 for spec in specs if spec is not None):
        names = [context.param_to_name.get(param, "unknown") for pair in pairs for param in pair]
        raise NotImplementedError(
            f"Split gate/up orthogonalization supports expert FSDP on the input-feature dim (2) only: {names}."
        )
    return first


def _orthogonalize_local_megabatch(
    gate_pre_list: list[torch.Tensor],
    up_pre_list: list[torch.Tensor],
    down_pre_list: list[torch.Tensor],
    context: _StackedExpertStepContext,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Phase 2 for whole local expert matrices: one batched NS over all of them.

    Args:
        gate_pre_list: Gate pre-NS updates, ``[E, I, H]`` each.
        up_pre_list: Up pre-NS updates, ``[E, I, H]`` each.
        down_pre_list: Transposed down pre-NS updates, ``[E, I, H]`` each.
        context: Optimizer context.

    Returns:
        Orthogonalized ``(gate, up, transposed_down)`` updates, ``[E, I, H]`` each.
    """
    all_pre = gate_pre_list + up_pre_list + down_pre_list
    assert all(t.shape[-2:] == all_pre[0].shape[-2:] for t in all_pre), (
        f"Shape mismatch in megabatch: expected all matrices to share shape "
        f"{all_pre[0].shape[-2:]}, got shapes {[tuple(t.shape) for t in all_pre]}."
    )

    # Phase 2 — NS: cat all [E, I, H] pre-NS tensors and run one batched NS call.
    with _nvtx_phase("moe.megabatch.ns", context.profile_phases):
        E = all_pre[0].shape[0]
        # Capture the block counts before dropping the lists (Phase 3 only needs
        # their lengths, not the tensors).
        n_g = len(gate_pre_list)
        n_d = len(down_pre_list)
        packed = torch.cat(all_pre, dim=0)  # [N_total * E, I, H]
        # ``torch.cat`` already copied every pre-NS tensor into ``packed``, but the
        # lists keep the originals alive for the whole NS call -- an extra buffer the
        # size of the NS input (~0.14 GB per K at [E=16, H=2048, I=768] bf16). Drop
        # them here so peak memory during NS is the iteration working set only.
        # Clear in place: the caller's lists are the same objects.
        del all_pre
        gate_pre_list.clear()
        up_pre_list.clear()
        down_pre_list.clear()
        packed_ortho = newton_schulz_batched(packed, steps=context.ns_steps, coefficients=context.ns_coefficients)

    # Split output per role and per pair.
    gate_block, up_block, down_block = packed_ortho.split([n_g * E, n_g * E, n_d * E], dim=0)
    gate_per = gate_block.split(E, dim=0) if n_g else ()
    up_per = up_block.split(E, dim=0) if n_g else ()
    down_per = down_block.split(E, dim=0) if n_d else ()
    return gate_per, up_per, down_per


def _orthogonalize_row_sharded_megabatch(
    pairs: list[tuple[nn.Parameter, nn.Parameter]],
    gate_pre_list: list[torch.Tensor],
    up_pre_list: list[torch.Tensor],
    down_pre: list[torch.Tensor],
    row_shard: ExpertRowShardSpec,
    context: _StackedExpertStepContext,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Phase 2 for column-sharded expert matrices: redistribute, one batched NS, return.

    Expert FSDP shards the input-feature dim (2) of the output-first weights, so the
    local gate/up slices are ``[E, I, H_local]`` and the down slices ``[E, H, I_local]``.
    Their transposes, ``[E, H_local, I]`` and ``[E, I_local, H]``, are row slices of
    differently shaped matrices, so each role family is redistributed in that
    transposed layout; whole down matrices are transposed once more so all three
    roles share one NS call, as in the local path.

    Args:
        pairs: The megabatch's ``(gate_up, down)`` parameters (for global shapes).
        gate_pre_list: Gate pre-NS column slices, ``[E, I, H_local]`` each.
        up_pre_list: Up pre-NS column slices, ``[E, I, H_local]`` each.
        down_pre: Down pre-NS column slices in native layout, ``[E, H, I_local]`` each.
        row_shard: Shard group shared by the megabatch (``shard_dim == 2``).
        context: Optimizer context.

    Returns:
        Orthogonalized ``(gate, up, transposed_down)`` slices, shaped
        ``[E, I, H_local]``, ``[E, I, H_local]`` and ``[E, I_local, H]``, matching
        the local path's layout so Phase 3 is shared.
    """
    with _nvtx_phase("moe.megabatch.ns", context.profile_phases):
        n_g = len(gate_pre_list)
        n_d = len(down_pre)
        E = (gate_pre_list or down_pre)[0].shape[0]
        hidden_rows = pairs[0][0].shape[2]  # H of gate_up [E, 2I, H]
        intermediate_rows = pairs[0][1].shape[2]  # I of down [E, H, I]
        stacks: list[tuple[torch.Tensor, int, bool]] = []
        if n_g:
            gate_up_rows = [t.mT for t in gate_pre_list + up_pre_list]  # [E,H_l,I] each
            stacks.append((torch.cat(gate_up_rows, dim=0), hidden_rows, False))  # [2nE,H_l,I]
            del gate_up_rows
        if n_d:
            down_rows = [t.mT for t in down_pre]  # [E,I_l,H] each
            stacks.append((torch.cat(down_rows, dim=0), intermediate_rows, True))  # [nE,I_l,H]
            del down_rows
        # ``torch.cat`` copied the pre-NS slices; clear the caller's lists in place so
        # the originals are not alive during the all-to-alls and NS.
        gate_pre_list.clear()
        up_pre_list.clear()
        down_pre.clear()
        orthos = _orthogonalize_row_sharded_expert_stacks(stacks, row_shard, context.ns_steps, context.ns_coefficients)
        del stacks

    gate_per: tuple[torch.Tensor, ...] = ()
    up_per: tuple[torch.Tensor, ...] = ()
    down_per: tuple[torch.Tensor, ...] = ()
    if n_g:
        gate_up_blocks = tuple(block.mT for block in orthos[0].split(E, dim=0))  # [E,I,H_l] each
        gate_per, up_per = gate_up_blocks[:n_g], gate_up_blocks[n_g:]
    if n_d:
        # Already the transposed-down layout Phase 3 expects (it applies ``.mT``).
        down_per = orthos[-1].split(E, dim=0)  # [E,I_l,H] each
    return gate_per, up_per, down_per


def _step_stacked_moe_megabatch(
    pairs: list[tuple[nn.Parameter, nn.Parameter]],
    context: _StackedExpertStepContext,
) -> None:
    """Orthogonalize K consecutive (gate_up, down) pairs in one batched NS call.

    All K*3 matrices (gate, up, transposed-down) share the same [E, I, H] shape
    and are concatenated into [3K*E, I, H] for one
    :func:`zeropower_via_newtonschulz5_batched` call, reducing sequential NS
    invocations from K to 1.

    None-grad pairs are excluded entirely (no zero-padding), since NS is local
    and no collective requires uniform batch size.

    Row-sharded experts (expert parallelism + expert FSDP, see
    :func:`expert_row_shard_spec`) hold slices of each expert matrix, so NS cannot run locally. For
    them, the per-expert activity masks are first agreed across the row-shard group,
    and NS runs on whole matrices reassembled by a forward all-to-all, with a reverse
    all-to-all returning the row slices before the unchanged local apply. Every rank
    of a row-shard group holds the same experts, and FSDP2 gives all of them a
    gradient for a parameter or none, so excluding None-grad pairs keeps the
    collectives matched across the group.

    Args:
        pairs: List of ``(gate_up_param, down_param)`` tuples; all must share the
            same gate_up / down shapes.
        context: Optimizer context.
    """
    row_shard = _pairs_row_shard_spec(pairs, context)
    gate_pre_list: list[torch.Tensor] = []
    up_pre_list: list[torch.Tensor] = []
    down_pre_list: list[torch.Tensor] = []
    gate_active_list: list[torch.Tensor] = []
    up_active_list: list[torch.Tensor] = []
    down_active_list: list[torch.Tensor] = []
    gate_up_preps: list[_PreparedStackedExpertParam | None] = []
    down_preps: list[_PreparedStackedExpertParam | None] = []

    # Phase 1 — pre-NS: momentum update + Nesterov for all K pairs, batched across
    # layers with one call per tensor role. Gate and up have the same layout but are
    # aliasing halves of one fused buffer, so combining them makes AOTAutograd rebuild
    # symbolic FSDP views from synthetic bases, which PyTorch 2.9 cannot proxy-track.
    with _nvtx_phase("moe.megabatch.pre_ns", context.profile_phases):
        gate_grads: list[torch.Tensor] = []
        gate_moms: list[torch.Tensor] = []
        up_grads: list[torch.Tensor] = []
        up_moms: list[torch.Tensor] = []
        down_grads: list[torch.Tensor] = []
        down_moms: list[torch.Tensor] = []

        for gate_up_param, down_param in pairs:
            if gate_up_param.grad is not None:
                gu = _prepare_stacked_expert_param(gate_up_param, context)
                gate_grad, up_grad = gu.local_grad.chunk(2, dim=-2)
                gate_mom, up_mom = gu.momentum.chunk(2, dim=-2)
                gate_grads.append(gate_grad)
                gate_moms.append(gate_mom)
                up_grads.append(up_grad)
                up_moms.append(up_mom)
                gate_up_preps.append(gu)
            else:
                gate_up_preps.append(None)

            if down_param.grad is not None:
                d = _prepare_stacked_expert_param(down_param, context)
                down_grads.append(d.local_grad)
                down_moms.append(d.momentum)
                down_preps.append(d)
            else:
                down_preps.append(None)

        # Row slices of one expert must agree on whether it was routed to before the
        # momentum update, so reduce the masks over the row-shard group first.
        gate_actives_in: list[torch.Tensor] | None = None
        up_actives_in: list[torch.Tensor] | None = None
        down_actives_in: list[torch.Tensor] | None = None
        if row_shard is not None:
            gate_actives_in, up_actives_in, down_actives_in = _all_reduce_expert_activity(
                [gate_grads, up_grads, down_grads], row_shard
            )

        # Three batched momentum recurrences, one per role. Inputs within each call
        # are storage-disjoint because each layer is its own FSDP unit.
        def _pre_ns(
            grads: list[torch.Tensor],
            moms: list[torch.Tensor],
            actives: list[torch.Tensor] | None,
        ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
            if not grads:
                return [], []
            if actives is None:
                # Unchanged call for whole local experts.
                return compute_pre_ns_updates_moe_expert(
                    grads, moms, momentum=context.momentum, nesterov=context.nesterov
                )
            return compute_pre_ns_updates_moe_expert(
                grads, moms, momentum=context.momentum, nesterov=context.nesterov, actives=actives
            )

        gate_pre_list, gate_active_list = _pre_ns(gate_grads, gate_moms, gate_actives_in)
        up_pre_list, up_active_list = _pre_ns(up_grads, up_moms, up_actives_in)
        down_pre, down_active_list = _pre_ns(down_grads, down_moms, down_actives_in)
        if row_shard is None:
            down_pre_list = [t.mT for t in down_pre]  # [E, I, H] aligned with gate/up

    if not gate_pre_list and not down_pre:
        return

    if row_shard is not None:
        gate_per, up_per, down_per = _orthogonalize_row_sharded_megabatch(
            pairs, gate_pre_list, up_pre_list, down_pre, row_shard, context
        )
    else:
        gate_per, up_per, down_per = _orthogonalize_local_megabatch(gate_pre_list, up_pre_list, down_pre_list, context)

    # Phase 3 — apply: write back per-pair weight updates.
    with _nvtx_phase("moe.megabatch.apply", context.profile_phases):
        # Apply each role separately so aliased gate/up slices do not share a compiled graph.
        gate_group = _ExpertApplyGroup(
            update_transform=context.update_transform,
            post_update=context.post_update,
            hyperball_radius_for=context.hyperball_radius_for,
            normalize_hyperball_updates=context.normalize_hyperball_updates,
            hyperball_eps=context.hyperball_eps,
            norm_group=None if row_shard is None else row_shard.process_group,
        )
        up_group = _ExpertApplyGroup(
            update_transform=context.update_transform,
            post_update=context.post_update,
            hyperball_radius_for=context.hyperball_radius_for,
            normalize_hyperball_updates=context.normalize_hyperball_updates,
            hyperball_eps=context.hyperball_eps,
            norm_group=None if row_shard is None else row_shard.process_group,
        )
        down_group = _ExpertApplyGroup(
            update_transform=context.update_transform,
            post_update=context.post_update,
            hyperball_radius_for=context.hyperball_radius_for,
            normalize_hyperball_updates=context.normalize_hyperball_updates,
            hyperball_eps=context.hyperball_eps,
            norm_group=None if row_shard is None else row_shard.process_group,
        )

        g_idx = d_idx = 0
        for k, (gate_up_param, down_param) in enumerate(pairs):
            gu = gate_up_preps[k]
            if gu is not None:
                gate_rows = gu.local_param.shape[-2] // 2
                # LR scaling and update transforms take the logical per-expert matrix dims: a
                # column-sharded gate_up holds only H / shard_group columns locally, as down
                # already handles via its global shape below.
                matrix_shape = (gate_up_param.shape[-2] // 2, gate_up_param.shape[-1])
                base_lr = context.base_lr_for(gate_up_param)
                wd = context.weight_decay_for(gate_up_param)
                adj_lr = (
                    context.adjusted_lr_for_param(gate_up_param, matrix_shape, base_lr)
                    if context.adjusted_lr_for_param is not None
                    else context.adjusted_lr_for(matrix_shape, base_lr)
                )

                # Inactive-expert zeroing happens inside the compiled apply.
                gate_group.add(
                    gu.local_param[..., :gate_rows, :],
                    gate_per[g_idx],
                    gate_active_list[g_idx],
                    base_lr,
                    wd,
                    adj_lr,
                    gu.master[..., :gate_rows, :] if gu.master is not None else None,
                    gate_up_param,
                    matrix_shape,
                    logical_index=0,
                )
                up_group.add(
                    gu.local_param[..., gate_rows:, :],
                    up_per[g_idx],
                    up_active_list[g_idx],
                    base_lr,
                    wd,
                    adj_lr,
                    gu.master[..., gate_rows:, :] if gu.master is not None else None,
                    gate_up_param,
                    matrix_shape,
                    logical_index=1,
                )
                g_idx += 1

            d = down_preps[k]
            if d is not None:
                base_lr = context.base_lr_for(down_param)
                down_group.add(
                    d.local_param,
                    down_per[d_idx].mT,
                    down_active_list[d_idx],
                    base_lr,
                    context.weight_decay_for(down_param),
                    (
                        context.adjusted_lr_for_param(down_param, tuple(down_param.shape[-2:]), base_lr)
                        if context.adjusted_lr_for_param is not None
                        else context.adjusted_lr_for(tuple(down_param.shape[-2:]), base_lr)
                    ),
                    d.master,
                    down_param,
                    tuple(down_param.shape[-2:]),
                )
                d_idx += 1

        for group in (gate_group, up_group, down_group):
            group.apply()


def step_stacked_expert_params(
    stacked_params: list[nn.Parameter],
    split_expert_pairs: list[tuple[nn.Parameter, nn.Parameter]],
    split_expert_param_ids: set[int],
    *,
    optimizer_state: MutableMapping,
    param_to_name: dict,
    param_to_master: dict,
    master_weights: bool,
    momentum: float,
    nesterov: bool,
    ns_steps: int,
    ns_coefficients: str = "keller_jordan",
    deterministic_reductions: bool = False,
    batch_split_expert_ns: bool,
    base_lr_for: Callable,
    weight_decay_for: Callable,
    adjusted_lr_for: Callable,
    adjusted_lr_for_param: Callable | None = None,
    moe_megabatches: "list[list[tuple[nn.Parameter, nn.Parameter]]] | None" = None,
    profile_phases: bool = False,
    update_transform: Callable | None = None,
    post_update: Callable | None = None,
    hyperball_radius_for: Callable | None = None,
    normalize_hyperball_updates: bool = False,
    hyperball_eps: float = 1e-8,
    row_shard_spec_for: Callable[[nn.Parameter], ExpertRowShardSpec | None] | None = None,
) -> None:
    """Orthogonalize all stacked MoE expert parameters.

    Dispatches to the appropriate path based on whether MoE megabatching is active:

    * ``moe_megabatches`` provided (non-None): Process groups of K pairs per NS round
      via :func:`_step_stacked_moe_megabatch` (K=1 falls back to single-pair path).
    * ``split_expert_pairs`` provided (no megabatches): Process each (gate_up, down)
      pair independently via :func:`_step_split_stacked_expert_pair`.
    * Remaining stacked params not in ``split_expert_param_ids``: processed via
      :func:`_step_one_stacked_expert_param` (the pre-split historical path).

    Row-sharded pairs (see :func:`expert_row_shard_spec`) always go through
    :func:`_step_stacked_moe_megabatch`, including single-pair batches, because that
    path owns the all-to-all redistribution.

    Args:
        stacked_params: All stacked ``[E, M, N]`` expert parameters managed by the
            optimizer (superset of paired params).
        split_expert_pairs: Paired ``(gate_up, down)`` tuples; empty if
            ``split_expert_gate_up`` is False.
        split_expert_param_ids: ``id()`` of every param that belongs to a pair
            (used to skip them in the unpaired loop).
        optimizer_state: ``self.state`` mapping (param -> state dict).
        param_to_name: Param -> dotted name mapping.
        param_to_master: ``id(param)`` -> FP32 master tensor (may be empty when
            ``master_weights=False``).
        master_weights: Whether FP32 masters are in use.
        momentum: Momentum coefficient.
        nesterov: Whether to use Nesterov momentum.
        ns_steps: Number of Newton-Schulz iterations.
        ns_coefficients: Newton-Schulz coefficient set in :data:`NS_COEFFICIENT_SETS`.
        deterministic_reductions: Use deterministic quintic and Hyperball graphs for unsplit MuonH experts.
        batch_split_expert_ns: Whether to batch gate+up+down into one NS call
            (used by :func:`_step_split_stacked_expert_pair` when megabatching is off).
        base_lr_for: Callable ``(p) -> lr``.
        weight_decay_for: Callable ``(p) -> wd``.
        adjusted_lr_for: Callable ``(matrix_shape, base_lr) -> adjusted_lr``.
        adjusted_lr_for_param: Optional callable ``(p, matrix_shape, base_lr)``
            for optimizers whose scaling mode varies per parameter.
        moe_megabatches: Pre-built list of K-pair batches for megabatch NS (built by
            ``_create_moe_megabatches``). Pass ``None`` to use the split-pair path.
        profile_phases: When True, emit ``torch.profiler.record_function`` and NVTX
            ranges for ``moe.megabatch.{pre_ns,ns,apply}`` inside megabatch steps.
        update_transform: Optional transformation applied to each orthogonalized
            update before the parameter step.
        post_update: Optional projection applied after each parameter step.
        hyperball_radius_for: Optional callable returning per-expert radii for a
            logical matrix, or ``None`` for an unconstrained matrix.
        normalize_hyperball_updates: Whether to normalize each orthogonalized
            update to its Hyperball radius before applying it.
        hyperball_eps: Positive denominator floor for Hyperball norms.
        row_shard_spec_for: Optional lookup returning a parameter's row-shard group
            (expert parallelism + expert FSDP). ``None`` (the default) supports only
            expert-axis sharding and rejects any other layout.
    """
    context = _StackedExpertStepContext(
        optimizer_state=optimizer_state,
        param_to_name=param_to_name,
        param_to_master=param_to_master,
        master_weights=master_weights,
        momentum=momentum,
        nesterov=nesterov,
        ns_steps=ns_steps,
        ns_coefficients=ns_coefficients,
        deterministic_reductions=deterministic_reductions,
        batch_split_expert_ns=batch_split_expert_ns,
        profile_phases=profile_phases,
        base_lr_for=base_lr_for,
        weight_decay_for=weight_decay_for,
        adjusted_lr_for=adjusted_lr_for,
        adjusted_lr_for_param=adjusted_lr_for_param,
        update_transform=update_transform,
        post_update=post_update,
        hyperball_radius_for=hyperball_radius_for,
        normalize_hyperball_updates=normalize_hyperball_updates,
        hyperball_eps=hyperball_eps,
        row_shard_spec_for=row_shard_spec_for,
    )

    if moe_megabatches is not None:
        # Megabatch path: process groups of K pairs, one NS call per group.
        for batch in moe_megabatches:
            if len(batch) == 1 and _pairs_row_shard_spec(batch, context) is None:
                _step_split_stacked_expert_pair(batch[0][0], batch[0][1], context)
            else:
                _step_stacked_moe_megabatch(batch, context)
    elif split_expert_pairs:
        for gate_up_param, down_param in split_expert_pairs:
            if _pairs_row_shard_spec([(gate_up_param, down_param)], context) is None:
                _step_split_stacked_expert_pair(gate_up_param, down_param, context)
            else:
                _step_stacked_moe_megabatch([(gate_up_param, down_param)], context)

    for p in stacked_params:
        if id(p) in split_expert_param_ids or p.grad is None:
            continue
        _step_one_stacked_expert_param(p, context)

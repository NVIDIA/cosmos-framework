# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""
Dion2WithAuxAdamW optimizer implementation.

DION2 (Distributed Orthogonalization) for nn.Linear weight matrices,
with auxiliary AdamW for embeddings, biases, norms, and output layers (lm_head).

This implementation combines elements from:

1. Microsoft DION2 (https://github.com/microsoft/dion):
   - All-to-all communication pattern for efficient distributed orthogonalization
   - Submatrix selection (top-k rows/columns by L1 norm)
   - Error feedback for unselected parts
   - Async operations for overlapping communication with computation
     (TBD: not realized yet -- see the all-to-all sites in
     ``_process_dion2_batch_distributed``, which currently ``wait()`` immediately)

2. KellerJordan/Muon (https://github.com/KellerJordan/Muon):
   - Newton-Schulz orthogonalization algorithm
   - Quintic iteration coefficients (a=3.4445, b=-4.7750, c=2.0315)

3. FusedAdam (projects/cosmos3/cosmos3/utils/fused_adam.py):
   - DTensor handling for FSDP/TP compatibility
   - Transformer Engine fused AdamW kernel

Key differences from MuonWithAuxAdamW:
- Uses all-to-all instead of all-gather (no redundant NS computation)
- Megabatches params in groups of world_size * K for efficient distribution
- Supports submatrix selection (fraction parameter) for sparse orthogonalization
- Each rank computes NS for exactly one param per batch (truly parallel)

Sharding -> orthogonalization (the core idea)
---------------------------------------------
Under FSDP each weight matrix is a DTensor split across GPUs, but Newton-Schulz
(NS) is a *whole-matrix* op and needs the full matrix in one place. The two
optimizers assemble it differently:

Weight A sharded over 4 GPUs (one row-slice each):

    GPU0:[A0]  GPU1:[A1]  GPU2:[A2]  GPU3:[A3]

Muon -- all-gather: every GPU rebuilds the *same* full A and runs NS on it, so
the NS work is duplicated world_size times:

    all_gather(A) -> each GPU holds full A -> every GPU runs NS(A)   (N x redundant)

DION2 -- all-to-all: process world_size matrices (A,B,C,D) together and give each
GPU one complete matrix, so the N matrices are orthogonalized in parallel with no
redundant compute:

    before (each GPU has one slice of every matrix):

             A    B    C    D
      GPU0 [A0] [B0] [C0] [D0]
      GPU1 [A1] [B1] [C1] [D1]
      GPU2 [A2] [B2] [C2] [D2]
      GPU3 [A3] [B3] [C3] [D3]

      --- all_to_all #1 (transpose) --->  each GPU now owns one FULL matrix:

      GPU0: [A0 A1 A2 A3] = A  -> NS(A)
      GPU1: [B0 B1 B2 B3] = B  -> NS(B)
      GPU2: [C0 C1 C2 C3] = C  -> NS(C)
      GPU3: [D0 D1 D2 D3] = D  -> NS(D)

      --- all_to_all #2 (transpose back) --->  each GPU gets its own
          orthogonalized slice of every matrix, then applies the update.

Matrices are grouped by global shape and dtype into batches of ``world_size * K``
so the all-to-all tensors are uniform (see ``_create_dion2_batches``). With
``fraction < 1.0`` only the top-k rows/cols (by L1 norm) are sent through this
dance, and the unselected part is carried forward via error feedback.

TODO(hsdp-replicate-redundancy): eliminate redundant orthogonalization work in
the replicate dimension under HSDP. ``world_size`` above is the *shard* mesh dim
only -- the all-to-all is confined to the FSDP shard group and the replicate
(data-parallel) dim keeps its ``Replicate`` placement. That is correct, but each
replica group independently reruns the full Newton-Schulz on identical (post
all-reduce) gradients, so the NS *compute* is duplicated ``R`` times (R =
replicate degree; e.g. 2x for the 30B-A3B run at shard_degree=64 on 128 GPUs).
This is the standard data-parallel optimizer redundancy (Adam has it too) but is
pricier here because NS is several matmuls per matrix rather than an element-wise
step. It could be removed by distributing the matrices across the *full* 2-D mesh
(shard x replicate) so every rank orthogonalizes a distinct matrix, then
broadcasting the results back across the replicate dim -- trading the duplicate
compute for an extra cross-replica collective. Worth doing only if R is large or
the optimizer step becomes a step-time bottleneck.
"""

import math
import re
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from typing import Any, ParamSpec, TypeVar

import torch
import torch.distributed as dist
import torch.nn as nn
import transformer_engine as te
import transformer_engine_torch as tex
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Placement, Replicate, Shard

from cosmos_framework.parallelism.context import get_local_tensor_if_DTensor
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.optimization.aux_optimizer_utils import (
    NS_COEFFICIENT_SETS,
    QUINTIC_NS_COEFFICIENTS,
    ExpertRowShardSpec,
    _deterministic_reduction,
    compute_pre_ns_update,
    compute_pre_ns_updates_and_pack,
    create_moe_megabatches,
    deterministic_compile_options,
    expert_row_shard_spec,
    has_replicas,
    pair_moe_gate_up_down_params,
    split_orthogonalizable_params,
    step_stacked_expert_params,
    sum_over_row_shards,
    validate_split_expert_ns_config,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
    zeropower_via_newtonschulz_quintic,
)
from cosmos_framework.trainer.optimization.optimizer_factory import require_fp32_param_group
from cosmos_framework.trainer.optimization.packed_shapes import DenseLayout

_Dion2PhaseArgs = ParamSpec("_Dion2PhaseArgs")
_Dion2PhaseResult = TypeVar("_Dion2PhaseResult")


@dataclass(frozen=True)
class LogicalRowSplit:
    """Rows of a fused 2-D weight ``[num_groups * sum(group_rows), H]`` stepped as separate logical matrices.

    Each of ``num_groups`` groups stores ``group_rows[j]`` rows of logical matrix ``j`` in turn;
    logical matrix ``j`` gathers its rows from every group, in group order. A shared-expert
    gate/up projection ``[gate; up]`` is ``(1, (I, I))``; Megatron's fused ``linear_qkv`` is
    ``(num_kv_heads, (q_heads_per_group * D, D, D))``, split as its split-QKV Muon and MuonH
    (``--hyperp-split-qkv``) do. For the dense MLP output projection, ``split_columns`` applies
    a single group's contiguous neuron blocks to the input columns.
    """

    num_groups: int
    group_rows: tuple[int, ...]
    split_columns: bool = False

    @property
    def group_size(self) -> int:
        return sum(self.group_rows)

    @property
    def count(self) -> int:
        return len(self.group_rows)

    def logical_shape(self, index: int, unsplit_size: int) -> tuple[int, int]:
        size = self.num_groups * self.group_rows[index]
        return (unsplit_size, size) if self.split_columns else (size, unsplit_size)

    def logical_intervals(self, index: int) -> list[tuple[int, int]]:
        """Global ``[start, end)`` row intervals of logical matrix ``index``, one per group."""
        offset = sum(self.group_rows[:index])
        rows = self.group_rows[index]
        return [
            (group * self.group_size + offset, group * self.group_size + offset + rows)
            for group in range(self.num_groups)
        ]

    def split(self, matrices: torch.Tensor) -> list[torch.Tensor]:  # [...,R,C] -> [...,G*rows_j,C] each
        if self.split_columns:
            return list(matrices.split(self.group_rows, dim=-1))  # [...,H,n] per down-projection block
        lead, columns = matrices.shape[:-2], matrices.shape[-1]
        grouped = matrices.reshape(*lead, self.num_groups, self.group_size, columns)  # [...,G,S,C]
        return [
            part.reshape(*lead, self.num_groups * rows, columns)
            for part, rows in zip(grouped.split(self.group_rows, dim=-2), self.group_rows, strict=True)
        ]

    def fuse(self, parts: list[torch.Tensor]) -> torch.Tensor:  # [...,G*rows_j,C] each -> [...,R,C]
        if self.split_columns:
            return torch.cat(parts, dim=-1)  # [...,H,I]
        lead, columns = parts[0].shape[:-2], parts[0].shape[-1]
        grouped = [
            part.reshape(*lead, self.num_groups, rows, columns)
            for part, rows in zip(parts, self.group_rows, strict=True)
        ]
        return torch.cat(grouped, dim=-2).reshape(*lead, self.num_groups * self.group_size, columns)

    @property
    def equal_contiguous(self) -> bool:
        """One group of equal-size logical matrices, which a plain reshape separates."""
        return not self.split_columns and self.num_groups == 1 and len(set(self.group_rows)) == 1


def _apply_dion2_distributed_updates_impl(
    local_params: list[torch.Tensor],
    back_local: torch.Tensor,
    active_indices: list[int],
    base_lrs: list[float | torch.Tensor],
    weight_decays: list[float],
    adjusted_lr_ratios: list[float],
) -> None:  # local_params: [M,N] each, back_local: [S,...], returns None
    """Apply one active distributed DION2 batch to the FP32 parameters in place."""
    for local_param, active_index, base_lr, weight_decay, adjusted_lr_ratio in zip(
        local_params, active_indices, base_lrs, weight_decays, adjusted_lr_ratios
    ):
        update_local = back_local[active_index]  # matching local update shard
        local_param.mul_(1 - base_lr * weight_decay)  # local parameter shard
        local_param.add_(
            update_local.to(local_param.dtype) * base_lr, alpha=-adjusted_lr_ratio
        )  # local parameter shard


_apply_dion2_distributed_updates_compiled = torch.compile(_apply_dion2_distributed_updates_impl, fullgraph=True)


class Dion2WithAuxAdamW(torch.optim.Optimizer):
    """
    Dion2WithAuxAdamW optimizer.

    Uses DION2 (Distributed Orthogonalization) for nn.Linear hidden weight matrices,
    and AdamW for embeddings, biases, layer norms, and output heads (lm_head).

    Key features:
    - All-to-all communication for efficient distributed NS (no redundant compute)
    - Submatrix selection: only orthogonalize top-k rows/columns
    - Error feedback: maintains momentum for unselected parts
    - Megabatched processing: handles world_size * K same-shape params per redistribution
    - Optional DION2 Hyperball (DION2H) updates with fixed Frobenius radii

    Parameter precision: every parameter must be FP32, which
    :meth:`add_param_group` enforces. Both the DION2 and the auxiliary AdamW update
    are applied to the parameter in place in FP32, so there are no FP32 master
    weights. To keep the forward/backward in BF16, wrap the model in FSDP2 with
    ``MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)``:
    FSDP down-casts for compute and all-gather while the sharded parameter this
    optimizer steps stays FP32. Do not cast the parameters themselves.

    Args:
        params: Iterable of parameters to optimize.
        lr: Base learning rate.
        muon_momentum: Momentum coefficient for Muon/DION2.
        muon_lr_scale: Scale factor for Muon LR adjustment.
        ns_steps: Number of Newton-Schulz iterations.
        ns_coefficients: Newton-Schulz coefficient set: ``"keller_jordan"`` (one triple) or
            ``"quintic"`` (Dion's per-iteration triples, as Megatron-LM MuonH).
        nesterov: Whether to use Nesterov momentum.
        fraction: Fraction of rows/columns to orthogonalize (0 < fraction <= 1).
        ef_decay: Error feedback decay factor for selected submatrix.
        weight_decay: Weight decay for all parameters.
        adam_betas: Beta coefficients for the auxiliary AdamW side.
        eps: Epsilon for AdamW numerical stability.
        use_distributed: Whether to use distributed operations.
        capturable: Must be ``True`` (the default); passing ``False`` raises. Only the
            CUDA-graph-capturable kernel is implemented: ``lr`` and each active-step
            cohort's ``step`` are device tensors dispatched to Transformer Engine's
            ``multi_tensor_adam_capturable``. The keyword is retained because the factory
            in ``utils/optimizer.py`` passes it explicitly.
        max_dion2_megabatch_width: Maximum number of same-shape matrices processed per rank.
        dion2_profile_phases: Whether to emit Torch Profiler and NVTX phase ranges.
        dion2_allgather_redistribute: When True, replace the full-shard-group
            ``Shard <-> Shard`` all-to-all with a 2-D hierarchical redistribution
            (intra-domain ``all_to_all_single`` of size ``dion2_allgather_intra_group_size``
            followed by inter-domain ``all_gather_into_tensor`` + slice-before-copy).
        dion2_allgather_intra_group_size: Intra-domain (e.g. NVLink) subgroup size for
            hierarchical ``all_to_all_single`` when ``dion2_allgather_redistribute=True``.
            Must evenly divide the FSDP shard group size (or be a multiple of it, in
            which case it clamps to the shard group size). ``1`` (default) uses a single
            flat ``all_gather_into_tensor`` + slice-before-copy across the shard group.
        deterministic_reductions: Pin compiled update graphs and gather replicated dense norms in shard order.
        split_expert_gate_up: When True, both routed gate_up_proj [E,2I,H]
            parameters and fused 2-D shared-expert gate_up_proj [2I,H] parameters
            are split into separate gate and up matrices before Newton-Schulz.
            Enables finer-grained orthogonalization and routed-expert megabatching.
        batch_split_expert_ns: When True (and split_expert_gate_up=True), gate+up+down
            matrices for one layer are batched into a single NS call. Superseded by
            the megabatch path when max_moe_expert_ns_matrices > 0.
        max_moe_expert_ns_matrices: Maximum total number of [E, I, H] expert matrices
            per NS call across K layers. K = max(1, value // (3 * E_local)). 0 (default)
            means K=1 (one layer per NS call). Requires split_expert_gate_up=True.
        dion2_hyperball: Whether to wrap every DION2 matrix update in Hyperball normalization/retraction.
        dion2_hyperball_exact_lr_conversion: Whether to preserve the actual
            orthogonalized-update norm and apply vanilla DION2 LR scaling before retraction.
        dion2_hyperball_skip_patterns: Regexes that keep matching DION2 matrices on
            vanilla DION2 while Hyperball is enabled for the remaining matrices.
        hyperball_eps: Epsilon used for Hyperball update and weight normalization.
        hyperball_current_radius: Recompute each logical matrix's radius before every update.
            Otherwise keep the initial or checkpointed radius.
        hyperball_fp32_return: Return normalized dense updates to parameter shards in FP32
            instead of BF16 in direct Hyperball mode. Independent of the radius policy.
        split_fused_qkv: When True, every fused QKV weight is stepped as its separate
            Q, K and V matrices: Newton-Schulz, LR shape scaling and Hyperball radius per
            logical matrix (Megatron's split-QKV Muon / MuonH ``--hyperp-split-qkv``). A
            fused weight is recognized as the ``qkv_proj`` child of a module that declares
            ``qkv_split_rows`` (rows of each logical matrix per KV group); see
            :class:`LogicalRowSplit`. Requires ``fraction=1.0``; categorization fails when
            no such weight is found.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter | dict[str, object]],
        lr: float = 1e-4,
        muon_momentum: float = 0.95,
        muon_lr_scale: float = 0.2,
        ns_steps: int = 5,
        ns_coefficients: str = "keller_jordan",
        nesterov: bool = True,
        fraction: float = 1.0,  # 1.0 = full matrix, <1.0 = submatrix selection
        ef_decay: float = 0.95,
        weight_decay: float = 0.1,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        use_distributed: bool = True,
        capturable: bool = True,
        expert_param_keywords: tuple[str, ...] | None = None,
        orthogonalize_skip_patterns: tuple[str, ...] | None = None,
        max_dion2_megabatch_width: int = 25,
        dion2_profile_phases: bool = False,
        dion2_allgather_redistribute: bool = False,
        dion2_allgather_intra_group_size: int = 1,
        split_expert_gate_up: bool = False,
        batch_split_expert_ns: bool = False,
        max_moe_expert_ns_matrices: int = 0,
        dion2_hyperball: bool = False,
        dion2_hyperball_exact_lr_conversion: bool = False,
        dion2_hyperball_skip_patterns: tuple[str, ...] | None = None,
        hyperball_eps: float = 1e-8,
        split_fused_qkv: bool = False,
        dense_mlp_block_neurons: int = 0,
        hyperball_current_radius: bool = False,
        hyperball_fp32_return: bool = False,
        deterministic_reductions: bool = False,
        dion2_triton_packed: bool = False,
        dion2_fixed_ns: bool = False,
        **kwargs: object,
    ) -> None:
        if "dion2_megabatch_width" in kwargs:
            raise TypeError("dion2_megabatch_width has been removed; use max_dion2_megabatch_width instead")
        if "master_weights" in kwargs:
            # Not silently ignored: a caller asking for master weights is asking for
            # precision this optimizer no longer provides that way, and would otherwise
            # get a warning buried in the log.
            raise ValueError(
                "Dion2WithAuxAdamW no longer maintains FP32 master weights -- its parameters "
                "must already be FP32, which makes a master a bit-identical duplicate (see the "
                "class docstring). Drop the master_weights argument."
            )

        if kwargs:
            ignored_keys = list(kwargs.keys())
            expected_ignored = {"fused", "keys_to_select", "adamw_betas", "adamw_eps"}
            unexpected = set(ignored_keys) - expected_ignored
            if unexpected:
                import warnings

                warnings.warn(f"Dion2WithAuxAdamW ignoring unexpected kwargs: {unexpected}")

        if not (0.0 < fraction <= 1.0):
            raise ValueError(f"fraction must be in (0, 1], got {fraction}")
        if isinstance(max_dion2_megabatch_width, bool) or not isinstance(max_dion2_megabatch_width, int):
            raise TypeError(
                f"max_dion2_megabatch_width must be a positive non-boolean integer, got {max_dion2_megabatch_width!r}"
            )
        if max_dion2_megabatch_width < 1:
            raise ValueError(f"max_dion2_megabatch_width must be at least 1, got {max_dion2_megabatch_width}")
        if not isinstance(dion2_profile_phases, bool):
            raise TypeError(f"dion2_profile_phases must be a bool, got {dion2_profile_phases!r}")
        if not isinstance(dion2_allgather_redistribute, bool):
            raise TypeError(f"dion2_allgather_redistribute must be a bool, got {dion2_allgather_redistribute!r}")
        if isinstance(dion2_allgather_intra_group_size, bool) or not isinstance(dion2_allgather_intra_group_size, int):
            raise TypeError(
                "dion2_allgather_intra_group_size must be a positive non-boolean integer, "
                f"got {dion2_allgather_intra_group_size!r}"
            )
        if dion2_allgather_intra_group_size < 1:
            raise ValueError(
                f"dion2_allgather_intra_group_size must be at least 1, got {dion2_allgather_intra_group_size}"
            )
        validate_split_expert_ns_config(split_expert_gate_up, batch_split_expert_ns, fraction=fraction)
        if not isinstance(split_fused_qkv, bool):
            raise TypeError(f"split_fused_qkv must be a bool, got {split_fused_qkv!r}")
        if split_fused_qkv and fraction != 1.0:
            raise ValueError(f"split_fused_qkv=True requires fraction=1.0 (full-matrix NS), got fraction={fraction}")
        if dense_mlp_block_neurons < 0 or (dense_mlp_block_neurons and not split_expert_gate_up):
            raise ValueError("dense MLP blocks require a positive block width and split_expert_gate_up=True")
        if hyperball_current_radius and not dion2_hyperball:
            raise ValueError("hyperball_current_radius requires dion2_hyperball=True")
        if not isinstance(hyperball_fp32_return, bool):
            raise TypeError(f"hyperball_fp32_return must be a bool, got {hyperball_fp32_return!r}")
        if hyperball_fp32_return and (not dion2_hyperball or dion2_hyperball_exact_lr_conversion):
            raise ValueError("hyperball_fp32_return requires direct-mode Hyperball")
        if max_moe_expert_ns_matrices < 0:
            raise ValueError(f"max_moe_expert_ns_matrices must be >= 0, got {max_moe_expert_ns_matrices}")
        if not isinstance(dion2_hyperball, bool):
            raise TypeError(f"dion2_hyperball must be a bool, got {dion2_hyperball!r}")
        if not isinstance(dion2_hyperball_exact_lr_conversion, bool):
            raise TypeError(
                f"dion2_hyperball_exact_lr_conversion must be a bool, got {dion2_hyperball_exact_lr_conversion!r}"
            )
        if dion2_hyperball_exact_lr_conversion and not dion2_hyperball:
            raise ValueError("DION2H LR conversion requires dion2_hyperball=True")
        if dion2_hyperball_skip_patterns and not dion2_hyperball:
            raise ValueError("dion2_hyperball_skip_patterns requires dion2_hyperball=True")
        if isinstance(hyperball_eps, bool) or not isinstance(hyperball_eps, (int, float)):
            raise TypeError(f"hyperball_eps must be a positive number, got {hyperball_eps!r}")
        if not math.isfinite(hyperball_eps) or hyperball_eps <= 0:
            raise ValueError(f"hyperball_eps must be finite and positive, got {hyperball_eps!r}")
        if dion2_hyperball and fraction != 1.0:
            raise ValueError("DION2 Hyperball currently requires fraction=1.0")

        # Only the capturable update is implemented: lr and the per-group step are held as
        # device tensors and dispatched to TE's multi_tensor_adam_capturable. The factory in
        # utils/optimizer.py always passes True, so the non-capturable branches were dead
        # and have been removed.
        if not capturable:
            raise ValueError("Dion2WithAuxAdamW only supports capturable=True.")

        # Store hyperparameters
        # Note: lr is accessed via property that reads from param_groups
        # to support LR schedulers (which update param_groups[X]["lr"])
        self.wd = weight_decay
        self.muon_momentum = muon_momentum
        self.muon_lr_scale = muon_lr_scale
        # Shape -> LR scaling ratio; see _get_adjusted_lr_ratio.
        self._adjusted_lr_ratios: dict[tuple[tuple[int, ...], bool], float] = {}
        if ns_coefficients not in NS_COEFFICIENT_SETS:
            raise ValueError(f"ns_coefficients must be one of {NS_COEFFICIENT_SETS}, got {ns_coefficients!r}")
        if ns_coefficients == "quintic" and ns_steps > len(QUINTIC_NS_COEFFICIENTS):
            raise ValueError(
                f"'quintic' defines {len(QUINTIC_NS_COEFFICIENTS)} Newton-Schulz iterations, got ns_steps={ns_steps}"
            )
        if deterministic_reductions and (ns_coefficients != "quintic" or split_expert_gate_up):
            raise ValueError("deterministic_reductions requires quintic Newton-Schulz and unsplit experts")
        if deterministic_reductions:
            deterministic_compile_options()
        self.deterministic_reductions: bool = deterministic_reductions
        if type(dion2_triton_packed) is not bool:
            raise TypeError("dion2_triton_packed must be a bool")
        self.dion2_triton_packed: bool = dion2_triton_packed
        if type(dion2_fixed_ns) is not bool:
            raise TypeError("dion2_fixed_ns must be a bool")
        self.dion2_fixed_ns: bool = dion2_fixed_ns
        self.ns_steps = ns_steps
        self.ns_coefficients = ns_coefficients
        self.nesterov = nesterov
        self.fraction = fraction
        self.ef_decay = ef_decay
        self.adam_betas = tuple(adam_betas) if isinstance(adam_betas, list) else adam_betas
        self.eps = eps
        self.max_dion2_megabatch_width: int = max_dion2_megabatch_width
        self.dion2_profile_phases = dion2_profile_phases
        self.dion2_allgather_redistribute = dion2_allgather_redistribute
        self.dion2_allgather_intra_group_size: int = dion2_allgather_intra_group_size
        self.split_expert_gate_up = split_expert_gate_up
        self.batch_split_expert_ns = batch_split_expert_ns
        self.max_moe_expert_ns_matrices = max_moe_expert_ns_matrices
        self.dion2_hyperball = dion2_hyperball
        self.dion2_hyperball_exact_lr_conversion = dion2_hyperball_exact_lr_conversion
        self.dion2_hyperball_skip_patterns = tuple(dion2_hyperball_skip_patterns or ())
        self._dion2_hyperball_skip_res = [re.compile(pattern) for pattern in self.dion2_hyperball_skip_patterns]
        self.hyperball_eps = float(hyperball_eps)
        self.dense_mlp_block_neurons = dense_mlp_block_neurons
        self.hyperball_current_radius = hyperball_current_radius
        self.hyperball_fp32_return = hyperball_fp32_return
        self.split_fused_qkv = split_fused_qkv

        # Name substrings that route stacked MoE expert params ([E, M, N]) to the
        # DION2 side (each expert slice orthogonalized). Empty = experts stay on
        # AdamW (no behavior change).
        self.expert_param_keywords = tuple(expert_param_keywords) if expert_param_keywords else ()
        # Regex patterns (matched against param names) that force matching 2D Linear
        # weights onto the auxiliary AdamW side (skip DION2 orthogonalization), in
        # addition to the default head detection. E.g. r"\.gate\.weight$" for MoE
        # routers. Empty = nothing extra skipped (no behavior change).
        self.orthogonalize_skip_patterns = tuple(orthogonalize_skip_patterns) if orthogonalize_skip_patterns else ()

        # Distributed settings
        self.use_distributed = use_distributed and dist.is_initialized()
        self._world_size = 1
        self._device_rank = 0
        self._process_group: dist.ProcessGroup | None = None
        self._intra_process_group: dist.ProcessGroup | None = None
        self._inter_process_group: dist.ProcessGroup | None = None
        self._effective_intra_group_size: int = 1
        self._device_mesh: DeviceMesh | None = None

        # ``capturable`` is always True (enforced above) and is kept as an attribute
        # because external code duck-types on it to detect the group-level step
        # convention (see ``DistillationTrainer._uses_group_step``).
        self.capturable = capturable

        # Parameter lists
        self.dion2_params: list[nn.Parameter] = []
        self.adamw_params: list[nn.Parameter] = []
        # Stacked MoE expert params ([E, M, N]); orthogonalized per expert slice.
        self.stacked_dion2_params: list[nn.Parameter] = []
        # id(stacked expert param) -> row-shard group under expert parallelism, or None
        # when its local expert matrices are whole. Filled lazily by _expert_row_shard_spec.
        self._expert_row_shard_specs: dict[int, ExpertRowShardSpec | None] = {}
        self.param_to_name: dict[nn.Parameter, str] = {}
        self._dion2_batches: list[list[nn.Parameter]] = []
        # Frozen during parameter categorization so optimizer steps never need to
        # inspect parameter names. Batch membership is frozen when batches are built.
        self._shared_expert_gate_up_param_ids: set[int] = set()
        # Dense weights stepped as several logical matrices (shared-expert gate/up, fused QKV),
        # keyed by parameter id and by dense batch id.
        self._dense_row_splits: dict[int, LogicalRowSplit] = {}
        self._dense_batch_row_splits: dict[int, LogicalRowSplit] = {}
        self._dense_layouts: dict[int, DenseLayout] = {}
        self._planned_ns: set[tuple[int, int, int]] = set()
        self._dispatch_counts: dict[str, int] = {}
        self._reported_layouts = False
        self._hyperball_param_ids: set[int] = set()
        self._hyperball_classification_frozen = False
        self._hyperball_dense_batch_ids: set[int] = set()
        self._dense_owner_radii: dict[int, torch.Tensor] = {}
        # Split-expert pair tracking (gate_up + down pairs for multi-layer NS batching).
        self._split_expert_pairs: list[tuple[nn.Parameter, nn.Parameter]] = []
        self._split_expert_param_ids: set[int] = set()
        self._moe_megabatches: list[list[tuple[nn.Parameter, nn.Parameter]]] = []

        # Transformer Engine fused Adam. The zero buffer is the noop flag required
        # as the second argument of TE's multi_tensor_applier; it is a fixed
        # constant here (no AMP overflow handling).
        self._dummy_overflow_buf = torch.tensor([0], dtype=torch.int, device="cuda")
        self._multi_tensor_adam_capturable = tex.multi_tensor_adam_capturable

        # Initialize base optimizer. betas / eps go in the defaults so each param
        # group carries them (FusedAdam convention); the AdamW step reads them
        # per-group, enabling per-group overrides and exact FusedAdam parity.
        defaults = dict(lr=lr, weight_decay=weight_decay, betas=self.adam_betas, eps=eps)
        super().__init__(params, defaults)

        # Convert LR to a device tensor: the capturable kernels read it from device memory
        # (and an LR scheduler then updates it in place rather than rebinding a float).
        for idx, group in enumerate(self.param_groups):
            if len(group["params"]) == 0:
                continue
            device = group["params"][0].device
            if isinstance(group["lr"], float):
                group["lr"] = torch.tensor(group["lr"], dtype=torch.float32)
            self.param_groups[idx]["lr"] = group["lr"].to(device=device)

        # id(param) -> owning param_group, so the DION2 and AdamW updates can read
        # the *per-group* lr / weight_decay (honors lr_multipliers and
        # disable_weight_decay_for_1d_params). With a single group it degenerates
        # to a single global lr/wd, matching the original (reference) behavior.
        self._param_group_map: dict[int, dict] = {}
        self._adamw_param_ids: set[int] = set()

        if dion2_hyperball and not dion2_hyperball_exact_lr_conversion:
            dion2_lr_rule = "effective_ratio=1.0 (direct Hyperball; muon_lr_scale ignored)"
            if self.dion2_hyperball_skip_patterns:
                dion2_lr_rule += "; Hyperball-skipped matrices use vanilla DION2 scaling"
        else:
            dion2_lr_rule = f"effective_ratio={muon_lr_scale} * sqrt(max(M,N))"
        log.info(
            f"Dion2WithAuxAdamW capturable: {capturable} "
            f"dion2_allgather_redistribute: {dion2_allgather_redistribute} "
            f"dion2_allgather_intra_group_size: {dion2_allgather_intra_group_size} "
            f"dion2_hyperball: {dion2_hyperball} "
            f"dion2_hyperball_exact_lr_conversion: {dion2_hyperball_exact_lr_conversion} "
            f"dion2_hyperball_skip_patterns: {self.dion2_hyperball_skip_patterns} "
            f"dion2_lr_rule: {dion2_lr_rule}"
        )

    def add_param_group(self, param_group: dict) -> None:
        """Register a param group, rejecting any parameter that is not FP32.

        ``torch.optim.Optimizer.__init__`` funnels every group through here, so this
        doubles as the construction-time check. See the class docstring for why FP32
        parameters are required in place of FP32 master weights.

        Validates before calling ``super()`` -- ``Optimizer.add_param_group`` appends the
        group to ``self.param_groups`` unconditionally, so validating after the call would
        leave a rejected group registered (with mixed-dtype params `categorize_params` is
        unaware of) if a caller caught the ``ValueError`` and kept stepping. See
        :func:`require_fp32_param_group`.
        """
        require_fp32_param_group(
            param_group,
            "Dion2WithAuxAdamW",
            "it applies both the DION2 and the AdamW update to the parameter in place in "
            "FP32 and keeps no master weights",
        )
        super().add_param_group(param_group)

    def categorize_params(self, model: nn.Module) -> None:
        """
        Categorize parameters into DION2 and AdamW groups; also set up distributed
        configuration from the DTensor DeviceMesh.

        DION2 is used for hidden ``nn.Linear`` weights only. Embeddings, the output
        head (``lm_head`` / tied / vocab-shaped projection), biases, norms, and any
        non-Linear parameter go to AdamW. See
        :func:`split_orthogonalizable_params` for the architecture-agnostic
        embedding / output-head detection.
        """
        optimizer_param_ids = {id(p) for group in self.param_groups for p in group["params"]}

        orthogonalizable, self.adamw_params, self.param_to_name = split_orthogonalizable_params(
            model,
            optimizer_param_ids,
            expert_param_keywords=self.expert_param_keywords,
            orthogonalize_skip_patterns=self.orthogonalize_skip_patterns,
        )

        # Every optimizer param lands in exactly ONE of three disjoint buckets,
        # each updated by a different function in step():
        #   1. self.dion2_params    -> _step_dion2   (dense 2D Linear weights)
        #   2. self.stacked_dion2_params -> _step_stacked_dion2 (3D MoE experts [E, M, N])
        #   3. self.adamw_params   -> _step_adamw   (embeddings/head/norms/biases/1D)
        # split_orthogonalizable_params separates the orthogonalizable Linear
        # weights (buckets 1+2) from everything else (bucket 3); here we further
        # split the orthogonalizable set into 2D (DION2 all-to-all path) vs stacked
        # 3D MoE experts (orthogonalized per expert slice in _step_stacked_dion2).
        self.dion2_params = [p for p in orthogonalizable if p.ndim == 2]
        self.stacked_dion2_params = [p for p in orthogonalizable if p.ndim >= 3]

        self._hyperball_classification_frozen = False
        self._dense_row_splits = {}
        self._freeze_shared_expert_gate_up_params()
        self._freeze_fused_qkv_params(model)
        self._freeze_dense_mlp_blocks()
        self._freeze_hyperball_params()

        # Sort by size for load balancing
        self.dion2_params = sorted(self.dion2_params, key=lambda x: x.numel(), reverse=True)

        # Build gate_up/down pairs for split-expert NS (if requested).
        self._split_expert_pairs = []
        self._split_expert_param_ids = set()
        if self.split_expert_gate_up and self.stacked_dion2_params:
            self._split_expert_pairs = pair_moe_gate_up_down_params(self.stacked_dion2_params, self.param_to_name)
            for gate_up_p, down_p in self._split_expert_pairs:
                self._split_expert_param_ids.add(id(gate_up_p))
                self._split_expert_param_ids.add(id(down_p))

        # Validate stacked-expert layouts up front (expert-axis and, with expert
        # parallelism, expert-matrix row sharding) and cache their row-shard groups.
        self._expert_row_shard_specs.clear()
        self._validate_stacked_expert_layouts()

        # Setup distributed from first DTensor param
        self._setup_distributed_from_params()

        # Create same-shape batches using a per-group width capped by max_dion2_megabatch_width.
        self._create_dion2_batches()

        # Build MoE megabatch plan (K pairs per NS call).
        self._create_moe_megabatches()

        dion2_numel = sum(p.numel() for p in self.dion2_params)
        adamw_numel = sum(p.numel() for p in self.adamw_params)
        stacked_dion2_numel = sum(p.numel() for p in self.stacked_dion2_params)

        log.info(
            f"Dion2WithAuxAdamW: {len(self.dion2_params)} Muon params ({dion2_numel:,} elements), "
            f"{len(self.stacked_dion2_params)} stacked-expert params ({stacked_dion2_numel:,} elements), "
            f"{len(self.adamw_params)} AdamW params ({adamw_numel:,} elements), "
            f"world_size={self._world_size}, max_megabatch_width={self.max_dion2_megabatch_width}, "
            f"{len(self._dion2_batches)} redistribution rounds"
        )

        # Log Muon param details
        log.info("DION2 parameters (layer name -> shape):")
        for p in self.dion2_params:
            name = self.param_to_name.get(p, "unknown")
            log.info(f"  {name}: {tuple(p.shape)}")

        # Build the param -> owning group map for per-group lr / weight_decay
        # lookups during the DION2 and AdamW steps.
        self._param_group_map = {}
        for group in self.param_groups:
            for p in group["params"]:
                self._param_group_map[id(p)] = group
        self._adamw_param_ids = {id(p) for p in self.adamw_params}
        self._initialize_optimizer_state()

    @staticmethod
    def _step_as_int(step: int | torch.Tensor) -> int:
        """Normalize a checkpointed scalar step to a Python integer."""
        return int(step.item()) if isinstance(step, torch.Tensor) else int(step)

    def _initialize_optimizer_state(self) -> None:
        """Eagerly allocate update state that is independent of restored weights."""
        for param in (*self.dion2_params, *self.stacked_dion2_params):
            state = self.state[param]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(param).float()  # [*param.shape]

        for group in self.param_groups:
            group_params = [p for p in group["params"] if id(p) in self._adamw_param_ids]
            if not group_params:
                continue

            device = group_params[0].device
            if "step" not in group:
                group["step"] = torch.zeros(1, dtype=torch.int32, device=device)  # [1]
            elif isinstance(group["step"], torch.Tensor):
                group["step"] = group["step"].to(device=device, dtype=torch.int32)  # [1]
            else:
                group["step"] = torch.tensor([group["step"]], dtype=torch.int32, device=device)  # [1]
            legacy_group_step = self._step_as_int(group["step"])

            for param in group_params:
                state = self.state[param]
                had_moments = "exp_avg" in state or "exp_avg_sq" in state
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(param).float()  # [*param.shape]
                if "exp_avg_sq" not in state:
                    state["exp_avg_sq"] = torch.zeros_like(param).float()  # [*param.shape]
                checkpoint_step = state.get("step")
                if "step" not in state or (isinstance(checkpoint_step, dict) and not checkpoint_step):
                    # Old checkpoints only stored a group step. Parameters that
                    # already had moments were active under that counter; brand-new
                    # sparse parameters start at zero. DCP's optimizer-state
                    # unflattening represents an omitted legacy leaf as an empty dict.
                    state["step"] = legacy_group_step if had_moments else 0
                else:
                    state["step"] = self._step_as_int(checkpoint_step)

    def prepare_state_dict_for_checkpoint_load(
        self,
        state_dict: dict[str, Any],
        checkpoint_keys: Collection[str],
    ) -> None:
        """Remove new AdamW step leaves from a legacy DCP load template.

        DCP validates the destination template before :meth:`load_state_dict` can
        migrate an old group-level step into per-parameter state. A checkpoint
        containing none of the destination's ``state.<parameter>.step`` leaves
        predates per-parameter counters, so omit those leaves from the strict load
        template. A partially missing modern set remains untouched and fails strict
        loading rather than being mistaken for a legacy checkpoint.
        """
        parameter_step_keys = {key for key in state_dict if key.startswith("state.") and key.endswith(".step")}
        if not parameter_step_keys or not parameter_step_keys.isdisjoint(checkpoint_keys):
            return

        for key in parameter_step_keys:
            state_dict.pop(key)
        # PyTorch 2.7 reconstructs flattened optimizer state by indexing every
        # key currently present in ``self.state[param]``. Remove the live key with
        # its template leaf so both the indexing implementation in 2.7 and the
        # ``.get(..., {})`` implementation in newer releases see legacy state.
        for param in self.adamw_params:
            self.state[param].pop("step", None)
        log.warning(
            "Loading a legacy DION2 optimizer checkpoint without per-parameter AdamW step counters; "
            "restoring each counter from its saved group step."
        )

    def _assert_homogeneous_sharding(self) -> None:
        """Verify every DION2 param shares the first param's mesh and sharding.

        The all-to-all path caches a single distributed config (device_mesh, shard
        mesh dim, shard tensor dim, world_size, process group) derived from
        ``dion2_params[0]`` and applies it to *every* DION2 param. That is only
        correct if all params are sharded identically. Heterogeneous sharding -- a
        param on a different mesh, sharded on a different dim, or replicated while
        others are sharded -- would be processed with the wrong layout and silently
        corrupt the update, so it is rejected up front (once, at setup). VFM's FSDP2
        shards every 2-D weight on dim 0 with one mesh, so this is a no-op today; the
        guard fails loudly if TP/EP or mixed replication is ever introduced.
        """
        p0 = self.dion2_params[0]
        for p in self.dion2_params[1:]:
            mismatch = isinstance(p, DTensor) != isinstance(p0, DTensor) or (
                isinstance(p0, DTensor) and (p.device_mesh != p0.device_mesh or p.placements != p0.placements)
            )
            if mismatch:
                name = self.param_to_name.get(p, "unknown")
                raise NotImplementedError(
                    f"DION2 requires all params to share the first param's sharding, but '{name}' "
                    f"differs (placements={getattr(p, 'placements', None)}). "
                    f"Heterogeneous sharding is unsupported."
                )

    def _setup_distributed_from_params(self) -> None:
        """Extract distributed config from DTensor DeviceMesh."""
        self._intra_process_group = None
        self._inter_process_group = None
        self._effective_intra_group_size = 1
        if not self.dion2_params:
            return

        # The config below is derived from dion2_params[0] and reused for every
        # param, so first confirm they are all sharded identically.
        self._assert_homogeneous_sharding()

        first_param = self.dion2_params[0]
        if isinstance(first_param, DTensor):
            device_mesh = first_param.device_mesh
            placements = first_param.placements

            # Find the shard dimension in the mesh
            for mesh_dim_idx, placement in enumerate(placements):
                if placement.is_shard():
                    self._device_mesh = device_mesh
                    self._world_size = device_mesh.size(mesh_dim=mesh_dim_idx)
                    self._device_rank = device_mesh.get_local_rank(mesh_dim=mesh_dim_idx)
                    self._process_group = device_mesh.get_group(mesh_dim=mesh_dim_idx)
                    self._shard_mesh_dim = mesh_dim_idx
                    self._shard_tensor_dim = placement.dim
                    self._setup_allgather_redistribute_groups()
                    log.info(
                        f"DION2 distributed setup: world_size={self._world_size}, "
                        f"rank={self._device_rank}, shard_dim={self._shard_tensor_dim}, "
                        f"allgather_redistribute={getattr(self, 'dion2_allgather_redistribute', False)}, "
                        f"effective_intra_group_size={self._effective_intra_group_size}"
                    )
                    return

        # Fallback: not distributed or not sharded
        self._world_size = 1
        self._device_rank = 0

    def _setup_allgather_redistribute_groups(self) -> None:
        """Initialize 2-D (inter, intra) subgroups for hierarchical redistribution."""
        if not getattr(self, "dion2_allgather_redistribute", False) or self._world_size <= 1:
            self._effective_intra_group_size = 1
            self._intra_process_group = None
            self._inter_process_group = self._process_group
            return

        requested_intra = getattr(self, "dion2_allgather_intra_group_size", 1)
        if requested_intra > self._world_size and requested_intra % self._world_size == 0:
            log.warning(
                f"DION2 dion2_allgather_intra_group_size ({requested_intra}) > world_size ({self._world_size}); "
                f"clamping to world_size ({self._world_size})."
            )
            effective_intra = self._world_size
        elif self._world_size % requested_intra != 0:
            raise ValueError(
                f"dion2_allgather_intra_group_size ({requested_intra}) must evenly divide "
                f"DION2 shard world_size ({self._world_size})"
            )
        else:
            effective_intra = requested_intra

        self._effective_intra_group_size = effective_intra
        if effective_intra == 1:
            self._intra_process_group = None
            self._inter_process_group = self._process_group
        elif effective_intra == self._world_size:
            self._intra_process_group = self._process_group
            self._inter_process_group = None
        else:
            if self._device_mesh is None:
                raise RuntimeError("DION2 hierarchical redistribution requires an initialized device mesh")
            inter_size = self._world_size // effective_intra
            if self._device_mesh.mesh_dim_names is None:
                self._device_mesh.mesh_dim_names = tuple(f"dim_{idx}" for idx in range(self._device_mesh.ndim))
            unflattened_mesh = self._device_mesh._unflatten(
                self._shard_mesh_dim,
                (inter_size, effective_intra),
                ("dion2_inter", "dion2_intra"),
            )
            self._inter_process_group = unflattened_mesh.get_group("dion2_inter")
            self._intra_process_group = unflattened_mesh.get_group("dion2_intra")

    def _create_dion2_batches(self) -> None:
        """
        Group Muon params by GLOBAL shape and dtype, then batch within each group.

        The distributed step (``_process_dion2_batch_distributed``) stacks a batch of
        params into a single DTensor and redistributes it, so the batches must be
        identical ACROSS ranks. Group by the *global* shape (same on every rank), NOT
        the local shard shape -- under uneven sharding the local shard shape differs
        per rank and would make ranks build inconsistent batches. Each group uses
        ``min(ceil(group_size / world_size),
        max_dion2_megabatch_width)`` matrices per rank. A partial tail uses the
        smallest effective width that fits it, so its capacity is the nearest
        multiple of ``world_size`` and each rank still receives complete matrices.
        """
        self._dion2_batches = []
        self._dense_batch_row_splits = {}
        self._hyperball_dense_batch_ids = set()
        self._dense_owner_radii = {}

        # Step 1: Group by global shape, dtype, NS layout, and update geometry.
        # Split shared-expert and Hyperball-excluded parameters must each occupy
        # homogeneous owner batches.
        shape_groups: dict[tuple[tuple[int, ...], torch.dtype, LogicalRowSplit | None, bool], list[nn.Parameter]] = {}
        for p in self.dion2_params:
            group_key = (
                tuple(p.shape),
                p.dtype,
                self._dense_row_split(p),
                self._uses_hyperball(p),
            )
            if group_key not in shape_groups:
                shape_groups[group_key] = []
            shape_groups[group_key].append(p)

        # Step 2: Create batches using the independently capped width of each shape group.
        for params in shape_groups.values():
            effective_width = self._dion2_group_megabatch_width(len(params))
            group_capacity = self._world_size * effective_width
            for i in range(0, len(params), group_capacity):
                batch = params[i : i + group_capacity]
                self._dion2_batches.append(batch)

        # Classification is invariant after categorization. Verify the batching
        # invariant once here, outside the per-step collective path, and cache the
        # split status on the batch object itself.
        for batch in self._dion2_batches:
            row_split = self._dense_row_split(batch[0])
            if any(self._dense_row_split(p) != row_split for p in batch[1:]):
                raise RuntimeError("DION2 dense batch mixed split and unsplit (or differently split) parameters")
            if row_split is not None:
                self._dense_batch_row_splits[id(batch)] = row_split
            uses_hyperball = self._uses_hyperball(batch[0])
            if any(self._uses_hyperball(p) != uses_hyperball for p in batch[1:]):
                raise RuntimeError("DION2 dense batch mixed Hyperball and vanilla-DION2 parameters")
            if uses_hyperball:
                self._hyperball_dense_batch_ids.add(id(batch))

        # Only cache metadata. Offload and resume can change every device pointer.
        self._dense_layouts = {}
        self._planned_ns = set()
        self._dispatch_counts = {}
        self._reported_layouts = False
        if (
            (getattr(self, "dion2_triton_packed", False) or getattr(self, "dion2_fixed_ns", False))
            and self._world_size > 1
            and self._shard_tensor_dim == 0
        ):
            for batch in self._dion2_batches:
                p = batch[0]
                if p.ndim != 2 or p.numel() == 0:
                    continue
                layout = DenseLayout.build(
                    (p.shape[0], p.shape[1]), len(batch), self._world_size, self._device_rank, self._dense_row_split(p)
                )
                self._dense_layouts[id(batch)] = layout
                self._planned_ns.update(layout.logical)
            log.info(
                f"DION2 dense plan: {len(self._dense_layouts)} batches, {len(self._planned_ns)} NS shapes, {self._world_size} shards"
            )

        # Log batch info
        num_shape_groups = len(shape_groups)
        num_batches = len(self._dion2_batches)
        if self._dion2_batches:
            # Count batches that need padding
            padded_batches = sum(1 for batch in self._dion2_batches if len(batch) % self._world_size != 0)
            log.info(
                f"DION2: {len(self.dion2_params)} params grouped into {num_shape_groups} shape groups, "
                f"{num_batches} redistribution rounds (world_size={self._world_size}, "
                f"max_megabatch_width={self.max_dion2_megabatch_width}, "
                f"{padded_batches} need padding)"
            )
            # Log shape group details
            for (shape, dtype, row_split, uses_hyperball), params in shape_groups.items():
                natural_width = math.ceil(len(params) / self._world_size)
                effective_width = self._dion2_group_megabatch_width(len(params))
                group_capacity = self._world_size * effective_width
                rounds = math.ceil(len(params) / group_capacity)
                padded_slots = (-len(params)) % self._world_size
                log.info(
                    f"  Shape {shape}, dtype={dtype}, row_split={row_split}: "
                    f"hyperball={uses_hyperball}: {len(params)} params, "
                    f"natural_width={natural_width}, effective_width={effective_width}, "
                    f"capacity={group_capacity}, {rounds} rounds, {padded_slots} padded slots"
                )

    def _dion2_group_megabatch_width(self, group_size: int) -> int:
        """Return the independently capped per-rank width for one shape group."""
        if group_size < 1:
            raise ValueError(f"DION2 shape group size must be positive, got {group_size}")
        return min(math.ceil(group_size / self._world_size), self.max_dion2_megabatch_width)

    def _effective_dion2_batch_width(self, actual_batch_size: int) -> int:
        """Return the smallest per-rank matrix count that can fit a dense batch."""
        max_batch_size = self._world_size * self.max_dion2_megabatch_width
        if actual_batch_size < 1 or actual_batch_size > max_batch_size:
            raise ValueError(f"DION2 batch size must be in [1, {max_batch_size}], got {actual_batch_size}")
        return math.ceil(actual_batch_size / self._world_size)

    @staticmethod
    def _validate_redistributed_matrix_shape(
        local_matrices: torch.Tensor,
        effective_width: int,
        expected_matrix_shape: tuple[int, ...],
    ) -> None:
        """Verify that redistribution produced complete logical matrices."""
        if local_matrices.shape[0] != effective_width:
            raise RuntimeError(
                f"DION2 expected {effective_width} full matrices per rank after redistribution, "
                f"got local shape {tuple(local_matrices.shape)}"
            )
        if tuple(local_matrices.shape[1:]) != expected_matrix_shape:
            raise RuntimeError(
                f"DION2 expected full matrix shape {expected_matrix_shape} after redistribution, "
                f"got local shape {tuple(local_matrices.shape)}"
            )

    def _base_lr_for(self, p: nn.Parameter) -> float | torch.Tensor:
        """Per-group base learning rate for ``p`` (honors lr_multipliers)."""
        return self._param_group_map[id(p)]["lr"]

    def _wd_for(self, p: nn.Parameter) -> float:
        """Per-group weight decay for ``p`` (honors disable_weight_decay_for_1d_params)."""
        return self._param_group_map[id(p)]["weight_decay"]

    def _uses_hyperball(self, p: nn.Parameter) -> bool:
        """Return whether a DION2-routed parameter receives Hyperball wrapping."""
        # Optimizer objects created by older code do not carry the Hyperball
        # attributes. Treat their missing flag as the original vanilla-DION2 mode.
        if not getattr(self, "dion2_hyperball", False):
            return False
        if not self._hyperball_classification_frozen:
            self._freeze_hyperball_params()
        return id(p) in self._hyperball_param_ids

    def _freeze_hyperball_params(self) -> None:
        """Resolve regex-based Hyperball eligibility once, outside optimizer steps."""
        if self._hyperball_classification_frozen:
            return
        candidates = (*self.dion2_params, *self.stacked_dion2_params)
        if self.dion2_hyperball:
            self._hyperball_param_ids = {
                id(p)
                for p in candidates
                if not any(pattern.search(self.param_to_name.get(p, "")) for pattern in self._dion2_hyperball_skip_res)
            }
        else:
            self._hyperball_param_ids = set()
        self._hyperball_classification_frozen = True

    def _dion2_wd_for(self, p: nn.Parameter) -> float:
        """Return DION2-side weight decay, disabled for Hyperball parameters."""
        return 0.0 if self._uses_hyperball(p) else self._wd_for(p)

    def _get_adjusted_lr(self, param_shape: tuple[int, ...], base_lr: float | torch.Tensor) -> float | torch.Tensor:
        """Return vanilla DION2 scaling for the generic expert-helper fallback.

        Live DION2 expert updates use ``_get_adjusted_lr_for_param`` below. This
        shape-only callback must not infer per-parameter Hyperball eligibility
        from the optimizer-wide flag.
        """
        return base_lr * self._get_adjusted_lr_ratio(param_shape, use_hyperball=False)  # [] when base_lr is a tensor

    def _get_adjusted_lr_for_param(
        self,
        p: nn.Parameter,
        param_shape: tuple[int, ...],
        base_lr: float | torch.Tensor,
    ) -> float | torch.Tensor:
        """Return the adjusted LR for one potentially Hyperball-excluded matrix."""
        return base_lr * self._get_adjusted_lr_ratio(param_shape, use_hyperball=self._uses_hyperball(p))

    def _get_adjusted_lr_ratio(self, param_shape: tuple[int, ...], *, use_hyperball: bool) -> float:
        """Compute the shape-dependent scalar applied to the base learning rate.

        Memoized: this depends only on the shape and ``muon_lr_scale``, both fixed for
        the run, but the MoE megabatch path asks for it once per matrix per step.
        """
        cache_key = (param_shape, use_hyperball)
        ratio = self._adjusted_lr_ratios.get(cache_key)
        if ratio is None:
            if use_hyperball and not self.dion2_hyperball_exact_lr_conversion:
                # Hyperball normalizes the DION2 direction to the fixed parameter
                # radius, so its group LR is already the complete step-size coefficient.
                ratio = 1.0
            else:
                A, B = param_shape[:2]
                ratio = self.muon_lr_scale * math.sqrt(max(A, B))
            self._adjusted_lr_ratios[cache_key] = ratio
        return ratio

    def _local_dion2_weight(self, p: nn.Parameter) -> torch.Tensor:
        """Return the local FP32 weight used by DION2H."""
        return get_local_tensor_if_DTensor(p)

    def _dense_local_row_slices(
        self, p: nn.Parameter, local_rows: int, row_split: LogicalRowSplit
    ) -> list[list[slice]]:
        """Local row slices of each logical matrix of ``p`` within this rank's shard."""
        axis = int(row_split.split_columns)
        if not isinstance(p, DTensor) or self._world_size == 1 or self._shard_tensor_dim != axis:
            local_start = 0
        else:
            # Shard(axis) follows torch.chunk semantics: every non-tail shard has the
            # ceiling chunk size, while the final non-empty shard may be shorter.
            # Intersect this rank's global row interval with each logical matrix's rows
            # without materializing the full fused matrix.
            local_start = min(p.shape[axis], self._device_rank * math.ceil(p.shape[axis] / self._world_size))
        local_end = local_start + local_rows
        slices = []
        for index in range(row_split.count):
            owned = []
            for start, end in row_split.logical_intervals(index):
                owned_start, owned_end = max(local_start, start), min(local_end, end)
                if owned_start < owned_end:
                    owned.append(slice(owned_start - local_start, owned_end - local_start))
            slices.append(owned)
        return slices

    def _dense_local_logical_sumsq_terms(
        self, p: nn.Parameter, zero: torch.Tensor | None = None
    ) -> list[torch.Tensor]:  # [] each, one per logical matrix
        """Local squared-norm contribution of each logical matrix of ``p``, as separate scalars.

        ``zero`` is an FP32 scalar zero to reuse for logical matrices with no rows on this rank.
        """
        local_weight = self._local_dion2_weight(p).float()
        row_split = self._dense_row_split(p)
        if row_split is None:
            return [local_weight.square().sum()]
        if row_split.split_columns:
            local_weight = local_weight.mT  # [I,local_H] so slicing selects neuron blocks
        contributions = []
        for owned in self._dense_local_row_slices(p, local_weight.shape[0], row_split):
            if not owned:
                contributions.append(local_weight.new_zeros(()) if zero is None else zero)
            elif len(owned) == 1:
                contributions.append(local_weight[owned[0]].square().sum())
            else:
                contributions.append(torch.stack([local_weight[rows].square().sum() for rows in owned]).sum())
        return contributions

    def _dense_local_logical_sumsq(self, p: nn.Parameter) -> torch.Tensor:
        """Return local squared-norm contributions for each logical matrix of ``p``."""
        return torch.stack(self._dense_local_logical_sumsq_terms(p))

    def _dense_global_norms(self, params: list[nn.Parameter]) -> torch.Tensor:  # returns [L] FP32
        """Compute one norm per logical matrix in a nonempty, homogeneously sharded group."""
        # One stack for all the scalar contributions, sharing a zero for empty logical slices.
        first = params[0]
        zero = self._local_dion2_weight(first).new_zeros((), dtype=torch.float32)  # []
        sumsq = torch.stack([term for p in params for term in self._dense_local_logical_sumsq_terms(p, zero)])  # [L]
        if not isinstance(first, DTensor) or self._world_size == 1:
            return sumsq.sqrt()  # [L]
        if self._process_group is None:
            raise RuntimeError("DION2H global dense norms require the FSDP shard process group")
        if getattr(self, "deterministic_reductions", False) and has_replicas(first):
            # Independent shard groups can choose different reduction trees. Give each
            # replica the same ordered FP32 partials for a single local reduction.
            partials = sumsq.new_empty((self._world_size, sumsq.numel()))  # [S,L]
            dist.all_gather_into_tensor(partials.view(-1), sumsq, group=self._process_group)
            sumsq = partials.sum(dim=0)  # [L]
        else:
            dist.all_reduce(sumsq, op=dist.ReduceOp.SUM, group=self._process_group)
        return sumsq.sqrt()  # [L]

    def _dense_logical_count(self, p: nn.Parameter) -> int:
        """Number of logical matrices a dense parameter is stepped as."""
        row_split = self._dense_row_split(p)
        return 1 if row_split is None else row_split.count

    def _dense_hyperball_radius(self, p: nn.Parameter) -> torch.Tensor:
        """Return and validate the radius state for a dense logical matrix."""
        radius = self._hyperball_radius(p)
        logical_count = self._dense_logical_count(p)
        expected_shape = (logical_count,) if logical_count > 1 else ()
        if tuple(radius.shape) != expected_shape:
            name = self.param_to_name.get(p, "unknown")
            raise ValueError(
                f"DION2H checkpoint radius shape {tuple(radius.shape)} is incompatible with dense "
                f"parameter '{name}'; expected {expected_shape}. Split (shared-expert gate/up or fused QKV) "
                "radii cannot be recovered from a legacy combined radius."
            )
        return radius

    def _maybe_init_hyperball_radii(self, *, refresh: bool = False) -> None:
        """Compute FP32 Frobenius radii from pre-update weights.

        Dense DTensor radii are global logical-matrix norms, computed in one
        vector collective over the FSDP shard group. Stacked expert radii are
        communication-free when every local expert matrix is whole; row-sharded
        experts (expert parallelism with expert FSDP) sum their squares over the
        row-shard group in rank order, so replicas get identical radii.
        Fixed-radius recipes preserve checkpointed radii. The production v2 recipe
        refreshes radii from the current weights at each update.
        """
        if not getattr(self, "dion2_hyperball", False):
            return

        missing_dense = [
            p
            for p in self.dion2_params
            if self._uses_hyperball(p) and (refresh or "hyperball_radius" not in self.state[p])
        ]
        if missing_dense:
            logical_counts = [self._dense_logical_count(p) for p in missing_dense]
            radii = self._dense_global_norms(missing_dense)  # [L]
            if torch.any(radii == 0).item():
                raise ValueError("DION2H requires non-zero initial dense logical-matrix norms; found zero radius")
            offset = 0
            for p, logical_count in zip(missing_dense, logical_counts, strict=True):
                param_radii = radii[offset : offset + logical_count]
                offset += logical_count
                if logical_count == 1:
                    param_radii = param_radii[0]
                self.state[p]["hyperball_radius"] = param_radii.detach().float().clone()

            # Direct-mode owner radii depend on initialized/checkpointed state.
            self._dense_owner_radii.clear()

        for p in self.stacked_dion2_params:
            if not self._uses_hyperball(p):
                continue
            state = self.state[p]
            if "hyperball_radius" in state and not refresh:
                continue
            local_weight = self._local_dion2_weight(p)
            is_split_gate_up = (
                self.split_expert_gate_up
                and id(p) in self._split_expert_param_ids
                and "gate_up_proj" in self.param_to_name.get(p, "")
            )
            row_shard = self._expert_row_shard_spec(p)
            # Gate and up split dim -2, which expert FSDP never shards (it shards dim 2), so each half's
            # slice still covers whole rows of that half.
            matrices = local_weight.float().chunk(2, dim=-2) if is_split_gate_up else (local_weight.float(),)
            if row_shard is None:
                radii = torch.stack([matrix.norm(dim=(-2, -1)) for matrix in matrices], dim=-1)  # [E,parts]
            else:
                sumsq = torch.stack([matrix.square().sum(dim=(-2, -1)) for matrix in matrices], dim=-1)  # [E,parts]
                radii = sum_over_row_shards(sumsq, row_shard.process_group).sqrt()  # [E,parts]
            radii = radii if is_split_gate_up else radii.squeeze(-1)  # [E,2] or [E]
            if "hyperball_radius" not in state and torch.any(radii == 0).item():
                zero_experts = torch.nonzero(radii == 0, as_tuple=False).tolist()
                name = self.param_to_name.get(p, "unknown")
                raise ValueError(
                    f"DION2H requires non-zero initial expert-matrix norms; "
                    f"zero radius for '{name}' local logical matrix indices {zero_experts}"
                )
            radii = radii.detach().float().clone()
            if isinstance(p, DTensor):
                # The logical radius state has one value per global expert. Keep
                # the expert-axis sharding metadata so distributed checkpointing
                # saves/reshards distinct rank-local radii instead of mistaking
                # them for replicated [local_E] optimizer state.
                # Only the expert-axis shard carries over: the [E] / [E,2] radii have no matrix dim,
                # and a matrix-dim shard of the weight (expert FSDP) leaves every rank of its group
                # the same, group-summed radius. Replicate those mesh dims instead.
                radius_placements = tuple(
                    placement if isinstance(placement, Shard) and placement.dim == 0 else Replicate()
                    for placement in p.placements
                )
                radius_shape = torch.Size([p.shape[0], 2]) if is_split_gate_up else torch.Size([p.shape[0]])
                radius_stride = (2, 1) if is_split_gate_up else (1,)
                state["hyperball_radius"] = DTensor.from_local(
                    radii,
                    device_mesh=p.device_mesh,
                    placements=radius_placements,
                    run_check=False,
                    shape=radius_shape,
                    stride=radius_stride,
                )
            else:
                state["hyperball_radius"] = radii

    def _hyperball_radius(self, p: nn.Parameter) -> torch.Tensor:
        """Return the local FP32 radius tensor for a DION2H parameter."""
        radius = self.state[p].get("hyperball_radius")
        if radius is None:
            raise RuntimeError("DION2H radius was not initialized before the optimizer update")
        return get_local_tensor_if_DTensor(radius).float()

    def _stacked_hyperball_radius(self, p: nn.Parameter, logical_index: int | None) -> torch.Tensor:
        """Return per-expert radii for one stacked logical matrix."""
        radii = self._hyperball_radius(p)
        if logical_index is None:
            if radii.ndim != 1:
                name = self.param_to_name.get(p, "unknown")
                raise ValueError(
                    f"DION2H checkpoint radius shape {tuple(radii.shape)} is incompatible with "
                    f"unsplit expert parameter '{name}'; expected [local_experts]"
                )
            return radii
        if radii.ndim != 2 or radii.shape[-1] != 2:
            name = self.param_to_name.get(p, "unknown")
            raise ValueError(
                f"DION2H checkpoint radius shape {tuple(radii.shape)} is incompatible with split "
                f"gate/up parameter '{name}'; expected [local_experts, 2]. Resume with "
                f"split_expert_gate_up=False or intentionally reinitialize optimizer radii."
            )
        return radii[:, logical_index]

    def _normalize_hyperball_update(
        self,
        update: torch.Tensor,
        radius: torch.Tensor,
        norm_dims: tuple[int, ...],
    ) -> torch.Tensor:
        """Return the FP32 Hyperball update in direct or exact DION2 LR units.

        Direct-angular mode targets Frobenius norm ``R``. Exact conversion preserves
        the actual Newton-Schulz output magnitude; the caller applies vanilla DION2's
        ``muon_lr_scale * sqrt(max(M,N))`` LR.
        The auxiliary AdamW LR is unchanged in every mode.
        """
        update_fp32 = update.float()
        if self.dion2_hyperball_exact_lr_conversion:
            return update_fp32
        update_norm = update_fp32.norm(dim=norm_dims, keepdim=True).clamp_min(self.hyperball_eps)
        radius_shape = tuple(radius.shape) + (1,) * len(norm_dims)
        target_norm = radius
        return update_fp32 * (target_norm.reshape(radius_shape) / update_norm)

    def _normalize_dense_hyperball_update(
        self,
        update: torch.Tensor,
        radius: torch.Tensor,
        *,
        row_split: LogicalRowSplit | None = None,
    ) -> torch.Tensor:
        """Normalize dense direct-mode updates per logical matrix (``radius`` [..., row_split.count])."""
        if row_split is None:
            return self._normalize_hyperball_update(update, radius, (-2, -1))
        if row_split.equal_contiguous:
            logical_shape = (*update.shape[:-2], row_split.count, row_split.group_rows[0], update.shape[-1])
            logical_update = update.reshape(logical_shape)
            return self._normalize_hyperball_update(logical_update, radius, (-2, -1)).reshape_as(update)
        parts = row_split.split(update)  # [...,G*rows_j,C] each
        return row_split.fuse(
            [self._normalize_hyperball_update(part, radius[..., index], (-2, -1)) for index, part in enumerate(parts)]
        )

    def _scale_dense_hyperball_weight(
        self,
        p: nn.Parameter,
        local_weight: torch.Tensor,  # [local_R,C]
        factors: torch.Tensor,  # [logical matrices of p]: radius / global norm of each
    ) -> None:
        """Scale this rank's rows of each logical matrix of ``p`` by that matrix's factor, in place."""
        row_split = self._dense_row_split(p)
        if row_split is None:
            local_weight.mul_(factors[0])
            return
        if row_split.split_columns:
            local_weight = local_weight.mT  # [I,local_H] view for in-place scaling
        for index, owned in enumerate(self._dense_local_row_slices(p, local_weight.shape[0], row_split)):
            for rows in owned:
                local_weight[rows].mul_(factors[index])

    def _dense_owner_radii_for_batch(
        self,
        batch: list[nn.Parameter],
        batch_capacity: int,
        effective_width: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Return cached radii for the complete matrices owned by this NS rank."""
        batch_id = id(batch)
        cached = self._dense_owner_radii.get(batch_id)
        if cached is not None:
            return cached
        radii = [self._dense_hyperball_radius(p).to(device=device) for p in batch]
        zero_radius = torch.zeros_like(radii[0], device=device)
        radii.extend(zero_radius for _ in range(batch_capacity - len(batch)))
        all_radii = torch.stack(radii)
        owner_start = self._device_rank * effective_width
        owner_radii = all_radii[owner_start : owner_start + effective_width]
        self._dense_owner_radii[batch_id] = owner_radii
        return owner_radii

    def _stacked_hyperball_radius_or_none(
        self,
        p: nn.Parameter,
        logical_index: int | None,
    ) -> torch.Tensor | None:
        """Return local logical radii, or ``None`` for vanilla-DION2 exclusions."""
        if not self._uses_hyperball(p):
            return None
        return self._stacked_hyperball_radius(p, logical_index)

    def _matches_shared_expert_gate_up_name(self, p: nn.Parameter) -> bool:
        """Whether ``p`` has the configured shared-expert gate/up name."""
        if not self.split_expert_gate_up:
            return False
        name_parts = self.param_to_name.get(p, "").split(".")
        return name_parts[-3:] == ["shared_expert", "gate_up_proj", "weight"]

    def _freeze_shared_expert_gate_up_params(self) -> None:
        """Resolve name-based shared-expert classification once at setup time."""
        shared_expert_gate_up_params = [p for p in self.dion2_params if self._matches_shared_expert_gate_up_name(p)]
        self._shared_expert_gate_up_param_ids = {id(p) for p in shared_expert_gate_up_params}
        for p in shared_expert_gate_up_params:
            self._validate_shared_expert_gate_up_shape(p)
            self._dense_row_splits[id(p)] = LogicalRowSplit(num_groups=1, group_rows=(p.shape[0] // 2,) * 2)
            log.info(f"DION2 split shared-expert gate/up parameter: {self.param_to_name[p]} shape={tuple(p.shape)}")

    def _freeze_fused_qkv_params(self, model: nn.Module) -> None:
        """Resolve the fused QKV weights (``split_fused_qkv``) once at setup time."""
        if not getattr(self, "split_fused_qkv", False):
            return
        dion2_ids = {id(p) for p in self.dion2_params}
        found = 0
        for module_name, module in model.named_modules():
            group_rows = getattr(module, "qkv_split_rows", None)
            projection = getattr(module, "qkv_proj", None)
            if group_rows is None or not isinstance(projection, nn.Module) or id(projection.weight) not in dion2_ids:
                continue
            weight, group_rows = projection.weight, tuple(int(rows) for rows in group_rows)
            if weight.ndim != 2 or not group_rows or min(group_rows) <= 0 or weight.shape[0] % sum(group_rows):
                raise ValueError(
                    f"split_fused_qkv: '{module_name}.qkv_proj.weight' has shape {tuple(weight.shape)}, which is not "
                    f"a whole number of KV groups of {group_rows} rows"
                )
            row_split = LogicalRowSplit(num_groups=weight.shape[0] // sum(group_rows), group_rows=group_rows)
            self._dense_row_splits[id(weight)] = row_split
            found += 1
            log.info(f"DION2 split fused QKV parameter: {self.param_to_name.get(weight, module_name)} {row_split}")
        if not found:
            raise ValueError(
                "split_fused_qkv=True but no DION2-routed fused QKV weight was found (a 'qkv_proj' child of a module "
                "declaring 'qkv_split_rows'); the fused weights would be stepped as one matrix"
            )

    def _freeze_dense_mlp_blocks(self) -> None:
        """Split the first dense MLP's input and output projections along the same neuron blocks."""
        width = getattr(self, "dense_mlp_block_neurons", 0)
        if not width:
            return
        # Megatron's --hyperp-dense-blocks takes the block width from --moe-ffn-hidden-size.
        expert_widths = {p.shape[-1] for p in self.stacked_dion2_params if self.param_to_name[p].endswith("down_proj")}
        if expert_widths and expert_widths != {width}:
            raise ValueError(
                f"dense_mlp_block_neurons={width} must equal the routed expert width {sorted(expert_widths)}"
            )
        found = set()
        for p in self.dion2_params:
            name = self.param_to_name[p]
            down = name.endswith("mlp.down_proj.weight")
            if not (down or name.endswith("mlp.gate_up_proj.weight")):
                continue
            neurons = p.shape[1] if down else p.shape[0] // 2
            if neurons % width or (not down and p.shape[0] % 2):
                raise ValueError(f"{name} with shape {tuple(p.shape)} cannot be split into {width}-neuron blocks")
            count = neurons // width if down else 2 * (neurons // width)
            if count > 1:
                self._dense_row_splits[id(p)] = LogicalRowSplit(1, (width,) * count, split_columns=down)
            found.add(down)
        if found != {False, True}:
            raise ValueError("dense_mlp_block_neurons requires both dense MLP gate/up and down projections")

    def _dense_row_split(self, p: nn.Parameter) -> LogicalRowSplit | None:
        """The logical-matrix split of a dense parameter, or ``None`` when it is stepped whole."""
        return getattr(self, "_dense_row_splits", {}).get(id(p))

    def _dense_part_lr_scales(self, p: nn.Parameter, row_split: LogicalRowSplit) -> tuple[float, ...]:
        """Each logical matrix's LR ratio relative to the first one's (which steps the parameter)."""
        use_hyperball = self._uses_hyperball(p)
        ratios = [
            self._get_adjusted_lr_ratio(
                row_split.logical_shape(index, p.shape[0 if row_split.split_columns else 1]),
                use_hyperball=use_hyperball,
            )
            for index in range(row_split.count)
        ]
        return tuple(ratio / ratios[0] for ratio in ratios)

    def _is_shared_expert_gate_up(self, p: nn.Parameter) -> bool:
        """Whether ``p`` was classified as a fused shared-expert gate/up projection."""
        return id(p) in self._shared_expert_gate_up_param_ids

    def _validate_shared_expert_gate_up_shape(self, p: nn.Parameter) -> None:
        """Validate the physical [2I,H] layout required for virtual splitting."""
        if p.ndim != 2 or p.shape[0] % 2 != 0:
            name = self.param_to_name.get(p, "unknown")
            raise ValueError(
                f"split_expert_gate_up expected shared expert '{name}' to have shape [2I,H], got {tuple(p.shape)}"
            )

    def _get_adjusted_lr_ratio_for_param(self, p: nn.Parameter) -> float:
        """Return LR scaling using a split parameter's first logical shape.

        Logical matrices of a different shape (fused QKV's key and value) are rescaled to their
        own ratios in :meth:`_dion2_orthogonalize_dense_batch`.
        """
        shape = tuple(p.shape)
        row_split = self._dense_row_split(p)
        if row_split is not None:
            shape = row_split.logical_shape(0, shape[0 if row_split.split_columns else 1])
        return self._get_adjusted_lr_ratio(shape, use_hyperball=self._uses_hyperball(p))

    @torch.no_grad()
    def step(self, closure=None):
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Initialize DION2H radii from restored FP32 weights before any update.
        self._maybe_init_hyperball_radii(refresh=getattr(self, "hyperball_current_radius", False))
        # Params are split into three disjoint buckets at init (see
        # categorize_params) and each is updated by a different function below:
        #   1. self.dion2_params    (dense 2D linears)     -> _step_dion2
        #   2. self.stacked_dion2_params (3D MoE experts [E,M,N]) -> _step_stacked_dion2
        #   3. self.adamw_params   (embeddings/head/norms/1D) -> _step_adamw
        # Every parameter belongs to exactly one bucket, so exactly one of these
        # updates it. Order does not matter (buckets are disjoint).

        # 1. Dense 2D linears: orthogonalized via all-to-all distributed Newton-Schulz.
        self._step_dion2()

        # 2. MoE expert weights: each [E, M, N] param orthogonalized one expert
        #    slice at a time (local NS; per-expert masking for inactive experts).
        self._step_stacked_dion2()

        # 3. Everything else (embeddings, lm_head, norms, biases, 1D): fused AdamW.
        self._step_adamw()

        if getattr(self, "_dispatch_counts", None) and not self._reported_layouts:
            log.info(f"DION2 first update dispatch: {self._dispatch_counts}")
            self._reported_layouts = True
        return loss

    def _step_stacked_dion2(self) -> None:
        """Orthogonalize stacked MoE expert params via step_stacked_expert_params.

        Dispatches to split-expert or megabatch path when ``split_expert_gate_up``
        is True; falls back to the historical whole-param per-expert NS otherwise.

        See :func:`step_stacked_expert_params` for the full dispatch logic.
        """
        if not self.stacked_dion2_params:
            return

        moe_megabatches = self._moe_megabatches if self.split_expert_gate_up else None
        uses_hyperball = getattr(self, "dion2_hyperball", False)

        step_stacked_expert_params(
            self.stacked_dion2_params,
            self._split_expert_pairs,
            self._split_expert_param_ids,
            optimizer_state=self.state,
            param_to_name=self.param_to_name,
            # No FP32 masters: this optimizer's params are already FP32 and are updated in
            # place (see the class docstring), so the helper's master path is unused and it
            # writes the update straight into the parameter.
            param_to_master={},
            master_weights=False,
            momentum=self.muon_momentum,
            nesterov=self.nesterov,
            ns_steps=self.ns_steps,
            ns_coefficients=self.ns_coefficients,
            deterministic_reductions=self.deterministic_reductions,
            batch_split_expert_ns=self.batch_split_expert_ns,
            base_lr_for=self._base_lr_for,
            weight_decay_for=self._dion2_wd_for,
            adjusted_lr_for=self._get_adjusted_lr,
            adjusted_lr_for_param=self._get_adjusted_lr_for_param,
            moe_megabatches=moe_megabatches,
            profile_phases=self.dion2_profile_phases,
            hyperball_radius_for=self._stacked_hyperball_radius_or_none if uses_hyperball else None,
            normalize_hyperball_updates=(uses_hyperball and not self.dion2_hyperball_exact_lr_conversion),
            hyperball_eps=getattr(self, "hyperball_eps", 1e-8),
            row_shard_spec_for=self._expert_row_shard_spec,
        )

    def _expert_row_shard_spec(self, p: nn.Parameter) -> ExpertRowShardSpec | None:
        """Return (and cache) the row-shard group of a stacked expert parameter.

        ``None`` means every local expert matrix is whole. Under expert parallelism
        with expert FSDP, each output-first expert matrix's input-feature dim (the
        rows of its transpose) is split across the expert-FSDP group, and the stacked-expert step reassembles whole matrices
        with an all-to-all over that group (see :func:`expert_row_shard_spec`).
        Unsupported layouts raise ``NotImplementedError``.
        """
        # Optimizers restored from code predating expert-parallel support carry no cache.
        specs: dict[int, ExpertRowShardSpec | None] = self.__dict__.setdefault("_expert_row_shard_specs", {})
        key = id(p)
        if key not in specs:
            specs[key] = expert_row_shard_spec(p, self.param_to_name.get(p, "unknown"))
        return specs[key]

    def _validate_stacked_expert_layouts(self) -> None:
        """Check every stacked expert layout at setup, before the first optimizer step.

        Raises:
            NotImplementedError: For unsupported layouts (see :func:`expert_row_shard_spec`).
        """
        for p in self.stacked_dion2_params:
            self._expert_row_shard_spec(p)

    def _create_moe_megabatches(self) -> None:
        """Group split expert pairs into K-layer NS batches (see
        :func:`create_moe_megabatches`)."""
        self._moe_megabatches = create_moe_megabatches(
            self._split_expert_pairs,
            self._world_size,
            self.max_moe_expert_ns_matrices,
            row_shard_spec_for=self._expert_row_shard_spec,
        )

    def _step_dion2(self) -> None:
        """
        DION2 step with all-to-all distributed Newton-Schulz.

        For each batch of world_size * K params:
        1. Compute momentum + select submatrix on local shards
        2. All-to-all to redistribute shards (each rank gets full submatrix for its param)
        3. Newton-Schulz on K full submatrices per rank (2-D specialization for K=1)
        4. All-to-all to scatter results back
        5. Apply weight decay and update (in place, in FP32, on the param)
        """
        if not self.dion2_params:
            return

        for batch in self._dion2_batches:
            self._process_dion2_batch(batch)

        # Single-device batches retract immediately after their trial update. The
        # distributed path first applies every returned shard, then retracts all
        # active logical matrices with one batched global-norm collective.
        if (
            getattr(self, "dion2_hyperball", False)
            and isinstance(self.dion2_params[0], DTensor)
            and self._world_size > 1
        ):
            self._retract_dense_hyperball_params()

    def _retract_dense_hyperball_params(self) -> None:
        """Retract active sharded dense matrices to their fixed global radii."""
        active_params = [p for p in self.dion2_params if p.grad is not None and self._uses_hyperball(p)]
        if not active_params:
            return

        local_weights = [self._local_dion2_weight(p) for p in active_params]
        logical_counts = [self._dense_logical_count(p) for p in active_params]
        # One division for every scale factor, using the same elementwise FP32 operations.
        global_norms = self._dense_global_norms(active_params).clamp_min(self.hyperball_eps)  # [L]
        radii = torch.cat(
            [self._dense_hyperball_radius(p).reshape(-1).to(global_norms.device) for p in active_params]
        )  # [L]
        factors = radii / global_norms  # [L]

        offset = 0
        for p, local_weight, logical_count in zip(active_params, local_weights, logical_counts, strict=True):
            self._scale_dense_hyperball_weight(p, local_weight, factors[offset : offset + logical_count])
            offset += logical_count

    def _run_dion2_phase(
        self,
        name: str,
        callback: Callable[_Dion2PhaseArgs, _Dion2PhaseResult],
        *args: _Dion2PhaseArgs.args,
        **kwargs: _Dion2PhaseArgs.kwargs,
    ) -> _Dion2PhaseResult:
        """Run one optimizer phase, adding profiler and NVTX ranges only when requested."""
        if not self.dion2_profile_phases:
            return callback(*args, **kwargs)
        with torch.profiler.record_function(name), torch.cuda.nvtx.range(name):
            return callback(*args, **kwargs)

    def _record_dispatch(self, name: str) -> None:
        counts = self._dispatch_counts
        counts[name] = counts.get(name, 0) + 1

    def _dion2_orthogonalize(self, matrices: torch.Tensor) -> torch.Tensor:  # matrices/returns: [K,M,N]
        single = matrices.shape[0] == 1
        if self.ns_coefficients == "quintic":
            if getattr(self, "dion2_fixed_ns", False):
                from cosmos_framework.trainer.optimization.fixed_ns import QUALIFIED, orthogonalize

                shape = tuple(matrices.shape)
                if (
                    not self.deterministic_reductions
                    and self.ns_steps == 5
                    and shape in self._planned_ns
                    and matrices.dtype == torch.bfloat16
                    and matrices.is_cuda
                    and shape in QUALIFIED
                    and torch.__version__ == "2.13.0+cu130"
                    and torch.cuda.get_device_capability(matrices.device) == (10, 3)
                ):
                    self._record_dispatch("ns")
                    return orthogonalize(matrices, self.ns_steps)
                self._record_dispatch(f"ns.native.{shape}")
            ortho = zeropower_via_newtonschulz_quintic(
                matrices[0] if single else matrices, steps=self.ns_steps, deterministic=self.deterministic_reductions
            )  # [M,N] or [K,M,N]
            return ortho.unsqueeze(0) if single else ortho  # [K,M,N]
        if single:
            return zeropower_via_newtonschulz5(matrices[0], steps=self.ns_steps).unsqueeze(0)  # [1,M,N]
        return zeropower_via_newtonschulz5_batched(matrices, steps=self.ns_steps)  # [K,M,N]

    def _dion2_orthogonalize_dense_batch(
        self,
        matrices: torch.Tensor,
        *,
        row_split: LogicalRowSplit | None = None,
        part_lr_scales: tuple[float, ...] | None = None,
    ) -> torch.Tensor:  # matrices/returns: [K,M,N]
        """Orthogonalize reconstructed dense matrices, each logical matrix of a split one on its own.

        Logical matrices of one shape share a Newton-Schulz call, interleaved per matrix
        (``[K, parts, rows, C] -> [K * parts, rows, C]``). Each part is then scaled by its
        LR ratio relative to the first part's (``part_lr_scales``).
        """
        if row_split is None:
            return self._dion2_orthogonalize(matrices)
        if (
            matrices.ndim != 3
            or matrices.shape[2 if row_split.split_columns else 1] != row_split.num_groups * row_split.group_size
        ):
            raise ValueError(
                f"expected reconstructed matrices [K,{row_split.num_groups * row_split.group_size},H] for {row_split}, "
                f"got {tuple(matrices.shape)}"
            )
        batch_size = matrices.shape[0]
        parts = row_split.split(matrices)  # [K,G*rows_j,H] each
        ortho: list[torch.Tensor] = list(parts)
        by_shape: dict[tuple[int, ...], list[int]] = {}
        for index, part in enumerate(parts):
            by_shape.setdefault(tuple(part.shape), []).append(index)
        for (_, rows, columns), indices in by_shape.items():
            stacked = torch.stack([parts[index] for index in indices], dim=1)  # [K,len,rows,H]
            result = self._dion2_orthogonalize(stacked.reshape(batch_size * len(indices), rows, columns))
            result = result.reshape(batch_size, len(indices), rows, columns)
            for position, index in enumerate(indices):
                ortho[index] = result[:, position]
        if part_lr_scales is not None:
            ortho = [part if scale == 1.0 else part * scale for part, scale in zip(ortho, part_lr_scales, strict=True)]
        return row_split.fuse(ortho)  # [K,M,N]

    def _dion2_pre_ns_updates_and_pack(
        self,
        grads: list[torch.Tensor],
        momentum_buffers: list[torch.Tensor],
        active_indices: list[int],
        local_param_shard: torch.Tensor,
        actual_batch_size: int,
        batch_capacity: int,
        layout: DenseLayout | None = None,
    ) -> torch.Tensor:  # grads/momentum_buffers/local_param_shard: [M,N] each, returns [S,M,N]
        """Run and pack local batched pre-NS updates inside one compiled graph."""
        if any(isinstance(tensor, DTensor) for tensor in (*grads, *momentum_buffers, local_param_shard)):
            raise TypeError("DION2 compiled pre-NS packing requires plain local tensors, not DTensors")
        return compute_pre_ns_updates_and_pack(
            grads,
            momentum_buffers,
            active_indices,
            local_param_shard,
            actual_batch_size,
            batch_capacity,
            momentum=self.muon_momentum,
            nesterov=self.nesterov,
            output_dtype=torch.bfloat16,
            deterministic=getattr(self, "deterministic_reductions", False),
            triton_packed=(
                getattr(self, "dion2_triton_packed", False)
                and layout is not None
                and self._shard_tensor_dim == 0
                and self.dion2_hyperball
                and not self.dion2_hyperball_exact_lr_conversion
            ),
            layout=layout,
            dispatch=getattr(self, "_dispatch_counts", None),
        )  # [S,M,N]

    def _dion2_forward_redistribute(
        self,
        stacked: DTensor,
        fwd_placements: list[Placement],
    ) -> DTensor:  # stacked: [S,M,N], returns [S,M,N]
        if self._device_mesh is None:
            raise RuntimeError("DION2 distributed processing requires an initialized device mesh")
        if getattr(self, "dion2_allgather_redistribute", False):
            return self._dion2_forward_allgather_redistribute(stacked, fwd_placements)  # [S,M,N]
        return stacked.redistribute(self._device_mesh, fwd_placements)  # [S,M,N]

    def _dion2_forward_allgather_redistribute(
        self,
        stacked: DTensor,
        fwd_placements: list[Placement],
    ) -> DTensor:  # stacked: [S,M,N], returns [S,M,N]
        """Forward redistribute via intra-domain all-to-all + inter-domain all-gather with slice-before-copy."""
        if self._device_mesh is None:
            raise RuntimeError("DION2 distributed processing requires an initialized device mesh")
        world_size = self._world_size
        intra_size = getattr(self, "_effective_intra_group_size", 1)
        inter_size = world_size // intra_size
        g_inter = self._device_rank // intra_size
        shard_dim = self._shard_tensor_dim
        batch_capacity, rows, cols = stacked.shape
        effective_width = batch_capacity // world_size

        packed_local = stacked.to_local()  # [S,local_M,N] or [S,M,local_N]
        global_len = stacked.shape[shard_dim + 1]
        chunk_size = math.ceil(global_len / world_size)
        pad_len = chunk_size - packed_local.shape[shard_dim + 1]
        if pad_len > 0:
            pad_shape = list(packed_local.shape)
            pad_shape[shard_dim + 1] = pad_len
            pad_zeros = packed_local.new_zeros(pad_shape)  # [S,pad_M,N] or [S,M,pad_N]
            packed_local = torch.cat((packed_local, pad_zeros), dim=shard_dim + 1)  # [S,C,N] or [S,M,C]

        reshaped = packed_local.reshape(
            inter_size, intra_size, effective_width, *packed_local.shape[1:]
        )  # [G_inter,G_intra,K,C,N] or [G_inter,G_intra,K,M,C]
        if intra_size > 1:
            if self._intra_process_group is None:
                raise RuntimeError("DION2 hierarchical redistribution requires an initialized intra process group")
            send_buf = reshaped.movedim(1, 0).contiguous()  # [G_intra,G_inter,K,C,N] or [G_intra,G_inter,K,M,C]
            recv_buf = torch.empty_like(send_buf)  # [G_intra,G_inter,K,C,N] or [G_intra,G_inter,K,M,C]
            dist.all_to_all_single(recv_buf, send_buf, group=self._intra_process_group)
            del send_buf
        else:
            recv_buf = reshaped.movedim(1, 0).contiguous()  # [1,G_inter,K,C,N] or [1,G_inter,K,M,C]
        del reshaped, packed_local

        if inter_size > 1:
            inter_pg = getattr(self, "_inter_process_group", None) or self._process_group
            if inter_pg is None:
                raise RuntimeError("DION2 hierarchical redistribution requires an initialized inter process group")
            gathered = recv_buf.new_empty(
                (inter_size, *recv_buf.shape)
            )  # [G_inter,G_intra,G_inter,K,C,N] or [G_inter,G_intra,G_inter,K,M,C]
            dist.all_gather_into_tensor(gathered, recv_buf, group=inter_pg)
            del recv_buf
            owned = gathered[:, :, g_inter]  # [G_inter,G_intra,K,C,N] or [G_inter,G_intra,K,M,C]
        else:
            owned = recv_buf[:, 0].unsqueeze(0)  # [1,G_intra,K,C,N] or [1,G_intra,K,M,C]

        if shard_dim == 0:
            local_matrices = (
                owned.permute(2, 0, 1, 3, 4)
                .reshape(effective_width, world_size * chunk_size, cols)[:, :rows, :]
                .contiguous()
            )  # [K,M,N]
        else:
            local_matrices = (
                owned.permute(2, 3, 0, 1, 4)
                .reshape(effective_width, rows, world_size * chunk_size)[:, :, :cols]
                .contiguous()
            )  # [K,M,N]
        del owned

        return DTensor.from_local(  # [S,M,N]
            local_matrices,
            self._device_mesh,
            fwd_placements,
            run_check=False,
        )

    def _dion2_reverse_redistribute(
        self,
        ortho_local: torch.Tensor,
        fwd_placements: list[Placement],
        back_placements: list[Placement],
    ) -> DTensor:  # ortho_local: [K,M,N], returns [S,...]
        if self._device_mesh is None:
            raise RuntimeError("DION2 distributed processing requires an initialized device mesh")
        if getattr(self, "dion2_allgather_redistribute", False):
            return self._dion2_reverse_allgather_redistribute(ortho_local, back_placements)  # [S,...]
        ortho_dt = DTensor.from_local(  # [S,M,N]
            ortho_local,
            self._device_mesh,
            fwd_placements,
            run_check=False,
        )
        return ortho_dt.redistribute(self._device_mesh, back_placements)  # [S,...]

    def _dion2_reverse_allgather_redistribute(
        self,
        ortho_local: torch.Tensor,
        back_placements: list[Placement],
    ) -> DTensor:  # ortho_local: [K,M,N], returns [S,...]
        """Reverse redistribute via inter-domain all-gather with slice-before-copy + intra-domain all-to-all."""
        if self._device_mesh is None:
            raise RuntimeError("DION2 distributed processing requires an initialized device mesh")
        world_size = self._world_size
        intra_size = getattr(self, "_effective_intra_group_size", 1)
        inter_size = world_size // intra_size
        g_inter = self._device_rank // intra_size
        shard_dim = self._shard_tensor_dim
        effective_width, rows, cols = ortho_local.shape
        batch_capacity = world_size * effective_width
        global_len = ortho_local.shape[shard_dim + 1]
        chunk_size = math.ceil(global_len / world_size)
        padded_len = world_size * chunk_size

        pad_len = padded_len - global_len
        if pad_len > 0:
            pad_shape = list(ortho_local.shape)
            pad_shape[shard_dim + 1] = pad_len
            pad_zeros = ortho_local.new_zeros(pad_shape)  # [K,pad_M,N] or [K,M,pad_N]
            ortho_padded = torch.cat((ortho_local, pad_zeros), dim=shard_dim + 1)  # [K,W*C,N] or [K,M,W*C]
        else:
            ortho_padded = ortho_local  # [K,W*C,N] or [K,M,W*C]

        if shard_dim == 0:
            ortho_reshaped = ortho_padded.reshape(
                effective_width, inter_size, intra_size, chunk_size, cols
            ).contiguous()  # [K,G_inter,G_intra,C,N]
        else:
            ortho_reshaped = ortho_padded.reshape(
                effective_width, rows, inter_size, intra_size, chunk_size
            ).contiguous()  # [K,M,G_inter,G_intra,C]
        del ortho_padded

        if inter_size > 1:
            inter_pg = getattr(self, "_inter_process_group", None) or self._process_group
            if inter_pg is None:
                raise RuntimeError("DION2 hierarchical redistribution requires an initialized inter process group")
            gathered = ortho_reshaped.new_empty(
                (inter_size, *ortho_reshaped.shape)
            )  # [G_inter,K,G_inter,G_intra,C,N] or [G_inter,K,M,G_inter,G_intra,C]
            dist.all_gather_into_tensor(gathered, ortho_reshaped, group=inter_pg)
            del ortho_reshaped
            if shard_dim == 0:
                sliced = gathered[:, :, g_inter]  # [G_inter,K,G_intra,C,N]
                send_buf = sliced.movedim(2, 0).contiguous()  # [G_intra,G_inter,K,C,N]
            else:
                sliced = gathered[:, :, :, g_inter]  # [G_inter,K,M,G_intra,C]
                send_buf = sliced.movedim(3, 0).contiguous()  # [G_intra,G_inter,K,M,C]
            del gathered, sliced
        else:
            if shard_dim == 0:
                send_buf = ortho_reshaped.permute(2, 1, 0, 3, 4).contiguous()  # [G_intra,1,K,C,N]
            else:
                send_buf = ortho_reshaped.permute(3, 2, 0, 1, 4).contiguous()  # [G_intra,1,K,M,C]
            del ortho_reshaped

        if intra_size > 1:
            if self._intra_process_group is None:
                raise RuntimeError("DION2 hierarchical redistribution requires an initialized intra process group")
            recv_buf = torch.empty_like(send_buf)  # [G_intra,G_inter,K,C,N] or [G_intra,G_inter,K,M,C]
            dist.all_to_all_single(recv_buf, send_buf, group=self._intra_process_group)
            del send_buf
        else:
            recv_buf = send_buf  # [1,G_inter,K,C,N] or [1,G_inter,K,M,C]

        local_start = min(global_len, self._device_rank * chunk_size)
        local_len = min(global_len, (self._device_rank + 1) * chunk_size) - local_start
        if shard_dim == 0:
            back_local = (
                recv_buf.movedim(0, 1).reshape(batch_capacity, chunk_size, cols)[:, :local_len, :].contiguous()
            )  # [S,local_M,N]
        else:
            back_local = (
                recv_buf.movedim(0, 1).reshape(batch_capacity, rows, chunk_size)[:, :, :local_len].contiguous()
            )  # [S,M,local_N]
        del recv_buf

        stacked_global_shape = torch.Size((batch_capacity, rows, cols))
        stacked_meta = torch.empty(stacked_global_shape, device="meta")  # [S,M,N]
        stacked_global_stride = stacked_meta.stride()
        del stacked_meta
        return DTensor.from_local(  # [S,M,N]
            back_local,
            self._device_mesh,
            back_placements,
            run_check=False,
            shape=stacked_global_shape,
            stride=stacked_global_stride,
        )

    def _apply_dion2_distributed_updates(
        self,
        batch: list[nn.Parameter],
        actual_batch_size: int,
        active: list[bool],
        back_local: torch.Tensor,
    ) -> None:  # back_local: [S,...]
        local_params: list[torch.Tensor] = []
        active_indices: list[int] = []
        base_lrs: list[float | torch.Tensor] = []
        weight_decays: list[float] = []
        adjusted_lr_ratios: list[float] = []
        for i in range(actual_batch_size):
            if not active[i]:
                # No gradient this step: momentum was frozen above; skip weight
                # decay and the update entirely (matches the reference, which
                # leaves a None-grad param completely untouched).
                continue
            p = batch[i]
            local_param = p._local_tensor  # local parameter shard
            base_lr = self._base_lr_for(p)
            wd = self._dion2_wd_for(p)
            adjusted_lr_ratio = self._get_adjusted_lr_ratio_for_param(p)
            local_params.append(local_param)
            active_indices.append(i)
            base_lrs.append(base_lr)
            weight_decays.append(wd)
            adjusted_lr_ratios.append(adjusted_lr_ratio)

        if not local_params:
            return
        if getattr(self, "dion2_triton_packed", False):
            from cosmos_framework.trainer.optimization.fast_apply import try_apply

            layout = self._dense_layouts.get(id(batch))
            if getattr(self, "deterministic_reductions", False):
                reason = "deterministic"
            elif not getattr(self, "dion2_hyperball", False) or self.dion2_hyperball_exact_lr_conversion:
                reason = "non_direct_hyperball"
            elif (
                layout is None
                or back_local.ndim != 3
                or not layout.matches(tuple(back_local.shape[1:]), back_local.shape[0], actual_batch_size)
            ):
                reason = "layout"
            else:
                # try_apply never writes on a fallback. Do not catch errors after
                # launching the kernel: retrying would risk applying the update twice.
                reason = try_apply(
                    local_params, back_local, active_indices, base_lrs, weight_decays, adjusted_lr_ratios
                )
            self._record_dispatch("apply" if reason is None else f"apply.{reason}.{tuple(back_local.shape)}")
            if reason is None:
                return
        apply_updates = (
            _deterministic_reduction(_apply_dion2_distributed_updates_impl)
            if getattr(self, "deterministic_reductions", False)
            else _apply_dion2_distributed_updates_compiled
        )
        apply_updates(
            local_params,
            back_local,
            active_indices,
            base_lrs,
            weight_decays,
            adjusted_lr_ratios,
        )

    def _process_dion2_batch(self, batch: list[nn.Parameter]) -> None:
        """Process a single batch of params using DION2 all-to-all pattern."""
        world_size = self._world_size

        actual_batch_size = len(batch)
        row_split = getattr(self, "_dense_batch_row_splits", {}).get(id(batch))

        # Check if using DTensor (FSDP)
        is_dtensor = isinstance(batch[0], DTensor)

        if is_dtensor and world_size > 1:
            self._process_dion2_batch_distributed(
                batch,
                actual_batch_size,
                row_split=row_split,
            )
        else:
            self._process_dion2_batch_single(batch)

    def _process_dion2_batch_distributed(
        self,
        batch: list[nn.Parameter],
        actual_batch_size: int,
        *,
        row_split: LogicalRowSplit | None = None,
    ) -> None:
        """Process a batch via DTensor collectives (the "each rank orthogonalizes one
        whole param" transpose), correct for uneven / non-divisible shard dims.

        Rather than a hand-rolled ``all_to_all`` + ``cat``/``narrow`` (which assumed
        FSDP2 padded every local shard uniformly -- it does not; ``_local_tensor`` is
        unpadded and uneven), the gather/scatter is expressed through DTensor:

          1. Momentum + Nesterov per param on plain local tensors, then pack the
             world_size*K local shards into one ``[W*K, ...]`` buffer.
          2. Wrap the packed buffer as a DTensor with explicit global shape/stride;
             the original shard tensor dim shifts to ``shard_dim + 1``.
          3. ``redistribute`` so the PARAM axis is sharded on the FSDP shard mesh dim
             -> each rank owns K whole params (forward all-to-all).
          4. Newton-Schulz on those K whole params (2-D specialization for K=1).
          5. ``redistribute`` back to shard the data axis (backward all-to-all),
             unstack, and apply the update to each local shard.

        DTensor owns the (possibly uneven) per-rank size bookkeeping, so this is
        correct regardless of divisibility. The four-rank transpose, uneven-shard,
        padded-batch, BF16, shard-dimension, and empty-local-shard cases are covered
        by ``dion2_with_aux_adamw_distributed_test.py``. The test owns its
        worker-process launch so ordinary pytest runs the distributed path.

        Submatrix selection (``fraction < 1``) is not supported on this path -- it is
        unused (every config runs fraction=1.0) -- and is rejected up front.
        """

        # distributed path. Will need to wire it in is a
        # well-scoped change: per-param DTensor select (norms via
        # ``pre.abs().sum(sharded_dim).full_tensor()`` -> top-k -> ``index_select``
        # with a Replicate index), error-feedback decay on the momentum buffer, and a
        # branched apply that reuses ``_apply_submatrix_update`` (index_add
        # into the selected indices). Deferred for now: every config runs fraction=1.0,
        # so this path is unused and not worth the added complexity yet. Single-device
        # fraction<1 still works via ``_process_dion2_batch_single``.
        if self.fraction != 1.0:
            raise NotImplementedError(
                "DION2 distributed path supports only fraction=1.0 (full-matrix "
                f"orthogonalization); got fraction={self.fraction}. Submatrix selection "
                "under FSDP is not implemented yet (see TODO(dion2-fsdp-fraction))."
            )

        world_size = self._world_size
        effective_width = self._effective_dion2_batch_width(actual_batch_size)
        batch_capacity = world_size * effective_width
        if self._device_mesh is None:
            raise RuntimeError("DION2 distributed processing requires an initialized device mesh")
        shard_mesh_dim = self._shard_mesh_dim
        shard_dim = self._shard_tensor_dim
        first_param = batch[0]
        if not isinstance(first_param, DTensor):
            raise RuntimeError("DION2 distributed processing requires DTensor parameters")
        expected_param_placement = Shard(shard_dim)
        if first_param.placements[shard_mesh_dim] != expected_param_placement:
            raise RuntimeError(
                f"DION2 expected parameter placement {expected_param_placement} on mesh dim {shard_mesh_dim}, "
                f"got {first_param.placements}."
            )

        # Step 1: momentum + Nesterov on plain local tensors. This keeps DTensor
        # subclass dispatch outside torch.compile while mutating the local views of
        # each active sharded momentum buffer in place.
        #
        # None-grad handling: a param with no gradient this step is sat out --
        # momentum frozen (excluded from the compiled pre-NS update, so no mu-decay) and no
        # update applied (skipped in the apply loop via ``active``). We cannot just
        # drop the slot: the pack + redistribute all-to-alls are a fixed-size
        # collective every rank must enter identically, so inactive and padding slots
        # share one zero placeholder before the local stack.
        # Newton-Schulz on zeros stays finite (norm+1e-7)
        # and the result is discarded on apply. This relies on ``p.grad is None``
        # being identical across ranks -- true for dense params, where a missing grad
        # is structural (an unused param is None on every rank), not data-dependent.
        active_grads: list[torch.Tensor] = []
        active_momentum_buffers: list[torch.Tensor] = []
        active_indices: list[int] = []
        active: list[bool] = []
        for i in range(actual_batch_size):
            p = batch[i]
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p).float()  # [M,N]
            if p.grad is None:
                active.append(False)
                continue
            active.append(True)
            active_grads.append(get_local_tensor_if_DTensor(p.grad))  # [local_M,N]
            active_momentum_buffers.append(get_local_tensor_if_DTensor(state["momentum_buffer"]))  # [local_M,N]
            active_indices.append(i)

        local_param_shard = get_local_tensor_if_DTensor(batch[0])  # [local_M,N]
        packed_local = self._run_dion2_phase(  # [S,local_M,N]
            "dion2.megabatch.pre_ns",
            self._dion2_pre_ns_updates_and_pack,
            active_grads,
            active_momentum_buffers,
            active_indices,
            local_param_shard,
            actual_batch_size,
            batch_capacity,
            layout=getattr(self, "_dense_layouts", {}).get(id(batch)),
        )
        del active_grads, active_momentum_buffers, active_indices, local_param_shard

        # Step 2: attach DTensor metadata once, after packing. Explicit shape and
        # stride are required because uneven local shards cannot be inferred when
        # run_check=False.
        back_placements: list[Placement] = [
            Shard(placement.dim + 1) if isinstance(placement, Shard) else placement
            for placement in first_param.placements
        ]
        stacked_global_shape = torch.Size((batch_capacity, *first_param.shape))
        stacked_meta = torch.empty(stacked_global_shape, device="meta")  # [S,M,N]
        stacked_global_stride = stacked_meta.stride()
        del stacked_meta
        stacked = DTensor.from_local(  # [S,M,N]
            packed_local,
            self._device_mesh,
            back_placements,
            run_check=False,
            shape=stacked_global_shape,
            stride=stacked_global_stride,
        )
        del packed_local

        # Step 3: forward redistribute -- shard the PARAM axis on the FSDP shard mesh dim
        # (keep any other mesh-dim placements, e.g. Replicate under HSDP). Uses all-to-all
        # by default, or all-gather + local slice when dion2_allgather_redistribute=True.
        fwd_placements = list(stacked.placements)
        fwd_placements[shard_mesh_dim] = Shard(0)
        per_matrix = self._run_dion2_phase(  # [S,M,N]
            "dion2.megabatch.forward",
            self._dion2_forward_redistribute,
            stacked,
            fwd_placements,
        )
        local_matrices = per_matrix.to_local()  # [K,M,N]
        del stacked, per_matrix
        self._validate_redistributed_matrix_shape(local_matrices, effective_width, tuple(first_param.shape))

        # Step 4: Newton-Schulz keeps a unified [K,M,N] interface. The helper
        # selects the specialized 2-D kernel internally when K=1.
        ortho_p = self._run_dion2_phase(  # [K,M,N]
            "dion2.megabatch.ns",
            self._dion2_orthogonalize_dense_batch,
            local_matrices,
            row_split=row_split,
            part_lr_scales=None if row_split is None else self._dense_part_lr_scales(batch[0], row_split),
        )
        # Optimizers restored from code predating Hyperball do not have the
        # classification cache. Preserve their vanilla-DION2 behavior without
        # touching the missing attribute; current Hyperball optimizers still
        # require and use the cache built by ``_create_dion2_batches``.
        batch_uses_hyperball = getattr(self, "dion2_hyperball", False) and id(batch) in self._hyperball_dense_batch_ids
        if batch_uses_hyperball and not self.dion2_hyperball_exact_lr_conversion:
            # Exact mode preserves the NS output unchanged. Checking it here is
            # also an optimization: owner-local radii are needed only to
            # normalize direct-mode updates, so exact mode need not assemble them.
            # Shard(0) splits the padded W*K parameter axis into contiguous
            # effective_width chunks, so the shard-local rank selects the radii
            # corresponding to the complete matrices it owns for NS.
            owner_radii = self._dense_owner_radii_for_batch(
                batch,
                batch_capacity,
                effective_width,
                ortho_p.device,
            )
            ortho_p = self._normalize_dense_hyperball_update(
                ortho_p,
                owner_radii,
                row_split=row_split,
            )
            # FP32 matches the single-device path and avoids rounding before projection.
            # It doubles the return payload for either radius policy.
            if not getattr(self, "hyperball_fp32_return", False):
                ortho_p = ortho_p.to(torch.bfloat16)  # [K,M,N]
        del local_matrices

        # Step 5: backward redistribute -- re-shard the data axis, then unstack.
        # Uses all-to-all by default, or all-gather + local slice when
        # dion2_allgather_redistribute=True.
        back = self._run_dion2_phase(  # [S,M,N]
            "dion2.megabatch.reverse",
            self._dion2_reverse_redistribute,
            ortho_p,
            fwd_placements,
            back_placements,
        )
        del ortho_p
        back_local = back.to_local()  # [S,<local shard on shard_dim>,...]
        del back

        self._run_dion2_phase(
            "dion2.megabatch.apply",
            self._apply_dion2_distributed_updates,
            batch,
            actual_batch_size,
            active,
            back_local,
        )
        del back_local

    def _process_dion2_batch_single(self, batch: list[nn.Parameter]) -> None:
        """Process batch on single device (no distribution)."""
        for p in batch:
            # No gradient this step -> sit the param out entirely: momentum buffer
            # stays frozen (not created/decayed) and no update is applied. Newton-
            # Schulz renormalizes any nonzero input back to unit norm, so feeding a
            # stale/zero momentum would emit a full-strength spurious update; hence
            # we skip rather than treat a missing grad as grad=0. Matches the
            # reference (microsoft/dion), which filters None-grad params up front.
            if p.grad is None:
                continue

            grad = get_local_tensor_if_DTensor(p.grad)
            param = get_local_tensor_if_DTensor(p)
            uses_hyperball = self._uses_hyperball(p)

            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p).float()

            mom = get_local_tensor_if_DTensor(state["momentum_buffer"])

            # Momentum + submatrix selection. Single-device fallback is not
            # sharded; pass shard_dim=1 so the selection dim is rows (-2),
            # matching the apply call below. (Fixes the original ``select_dim=``
            # keyword-name bug, which raised TypeError on any single-GPU /
            # non-DTensor run.)
            if self.fraction == 1.0:
                # Muon baseline: pre-decayed momentum (M <- mu*M + G) + Nesterov,
                # full-matrix NS. compute_pre_ns_update does not mutate the
                # gradient, so grad can be passed directly.
                pre_ns = compute_pre_ns_update(
                    grad,
                    mom,
                    momentum=self.muon_momentum,
                    nesterov=self.nesterov,
                    deterministic=getattr(self, "deterministic_reductions", False),
                )
                submatrix, indices = self._select_submatrix(pre_ns, state, shard_dim=1)
            else:
                # Dion2 Algorithm 1 (fractional): pure error-feedback accumulation
                # with selective decay. No whole-buffer decay and no Nesterov -- NS
                # runs on the accumulated M[K], and only the selected slice is
                # decayed (by ef_decay) inside _select_submatrix. This keeps the
                # unselected rows as a running residual, matching the reference.

                mom.add_(grad)
                submatrix, indices = self._select_submatrix(mom, state, shard_dim=1)

            # Newton-Schulz. A split parameter (shared-expert gate/up, fused QKV) is split
            # only after its full logical matrix is available on this device.
            row_split = self._dense_row_split(p)
            ortho = self._dion2_orthogonalize_dense_batch(
                submatrix.unsqueeze(0),
                row_split=row_split,
                part_lr_scales=None if row_split is None else self._dense_part_lr_scales(p, row_split),
            )[0]
            if uses_hyperball:
                ortho = self._normalize_dense_hyperball_update(
                    ortho,
                    self._dense_hyperball_radius(p),
                    row_split=row_split,
                )

            # Get adjusted LR / wd from the owning param-group.
            base_lr = self._base_lr_for(p)
            wd = self._dion2_wd_for(p)
            adjusted_lr = base_lr * self._get_adjusted_lr_ratio_for_param(p)

            # Apply weight decay and update directly to the FP32 parameter.
            param.mul_(1 - base_lr * wd)
            self._apply_submatrix_update(param, ortho, indices, adjusted_lr, select_dim=-2)
            if uses_hyperball:
                trial_norms = self._dense_local_logical_sumsq(p).sqrt().clamp_min(self.hyperball_eps)  # [L]
                radii = self._dense_hyperball_radius(p).reshape(-1).to(trial_norms.device)  # [L]
                self._scale_dense_hyperball_weight(p, param, radii / trial_norms)

    def _select_submatrix(
        self,
        tensor: torch.Tensor,
        state: dict,
        shard_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Select submatrix based on L1 norm (DION2 style).

        Args:
            tensor: Input tensor (local shard or full matrix)
            state: Optimizer state dict
            shard_dim: Dimension along which tensor is sharded (for FSDP)

        Returns:
            submatrix: Selected rows/columns
            indices: Indices of selected rows/columns
        """
        if self.fraction == 1.0:
            # Full matrix, no selection
            if tensor.ndim == 2:
                indices = torch.arange(tensor.size(0), device=tensor.device)
            else:
                indices = None
            # Convert to BF16 for all_to_all compatibility (tensor may be FP32 from momentum)
            return tensor.to(torch.bfloat16), indices

        # Determine selection dimension (opposite of shard dim for efficiency)
        # If sharded along rows, select columns; if sharded along cols, select rows
        if shard_dim == 0:
            select_dim = -1  # Select columns
            norm_dim = -2  # Compute norm over rows
        else:
            select_dim = -2  # Select rows
            norm_dim = -1  # Compute norm over columns

        num_select = tensor.size(select_dim)
        k = max(1, int(math.ceil(self.fraction * num_select)))

        # Compute L1 norm along norm_dim
        slice_norms = tensor.abs().sum(dim=norm_dim)

        # All-reduce norms across ranks so all ranks select the same indices
        # This is critical for FSDP where each rank has different rows/cols
        # The all-reduce sums the partial norms to get global norms
        if self._process_group is not None:
            dist.all_reduce(slice_norms, group=self._process_group)

        # Top-k selection (now deterministic across all ranks)
        _, indices = torch.topk(slice_norms, k, dim=-1, sorted=False)

        # Extract selected submatrix
        if select_dim == -2:
            submatrix = tensor.index_select(dim=0, index=indices)
        else:
            submatrix = tensor.index_select(dim=1, index=indices)

        # Apply error feedback decay to the selected rows/cols of the momentum buffer.
        # Operate on the LOCAL shard (not the DTensor wrapper): ``indices`` are
        # computed from the local pre-NS slice, and the selection dimension is the
        # non-sharded one (opposite of shard_dim), so local and global indices
        # coincide on that axis. This keeps the buffer in the same (local) coordinate
        # frame as the update applied later, and avoids an unsupported in-place
        # index_copy_ on a DTensor.
        if "momentum_buffer" in state and self.ef_decay < 1.0:
            momentum = get_local_tensor_if_DTensor(state["momentum_buffer"])
            dim = 0 if select_dim == -2 else 1
            selected = momentum.index_select(dim=dim, index=indices)
            momentum.index_copy_(dim=dim, index=indices, source=selected * self.ef_decay)

        return submatrix.to(torch.bfloat16), indices

    def _apply_submatrix_update(
        self,
        param: torch.Tensor,
        ortho: torch.Tensor,
        indices: torch.Tensor | None,
        lr: float | torch.Tensor,
        select_dim: int,
    ) -> None:
        """Apply orthogonalized update to selected indices."""
        ortho = ortho.to(param.dtype)

        if indices is None or self.fraction == 1.0:
            # Full matrix update. lr may be a tensor (capturable), so scale via
            # multiply rather than ``alpha=`` (Tensor.add_ only accepts a Number).
            param.add_(ortho * (-lr))
        else:
            # Submatrix update at selected indices
            scaled_ortho = -lr * ortho
            if select_dim == -2 or select_dim == 0:
                param.index_add_(dim=0, index=indices, source=scaled_ortho)
            else:
                param.index_add_(dim=1, index=indices, source=scaled_ortho)

    def _step_adamw(self) -> None:
        """
        AdamW step using Transformer Engine's fused kernel.

        Iterates over param groups so each group's lr / betas / eps / weight_decay
        (set by the factory's lr_multipliers and disable_weight_decay_for_1d_params)
        is honored. Each parameter owns its active-update step so a ``None`` grad
        freezes both its moments and bias-correction age. Parameters at the same
        active step share one fused-kernel call.

        Params and moments are all FP32 (see :meth:`add_param_group`), so a group is one
        dtype batch for ``multi_tensor_adam_capturable``, which updates the param in
        place -- there is no master weight for it to maintain alongside.
        """
        if not self.adamw_params:
            return

        adam_w_mode = 1
        bias_correction = 1

        for group in self.param_groups:
            # Only the AdamW-categorized params of this group are handled here;
            # the DION2-categorized params were already updated in _step_dion2.
            group_params = [p for p in group["params"] if id(p) in self._adamw_param_ids]
            if not group_params:
                continue

            device = group_params[0].device

            # An LR scheduler may have written a plain float into the group.
            # DCP state initialization can temporarily substitute a CPU tensor.
            # TE's capturable kernel requires an FP32 LR on the parameter's device.
            group["lr"] = torch.as_tensor(group["lr"], dtype=torch.float32, device=device)

            lr = group["lr"]
            wd = group["weight_decay"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]

            step_buckets: dict[
                int,
                tuple[
                    list[torch.Tensor],
                    list[torch.Tensor],
                    list[torch.Tensor],
                    list[torch.Tensor],
                    list[dict[str, Any]],
                ],
            ] = {}
            for p in group_params:
                if p.grad is None:
                    continue

                state = self.state[p]
                next_step = self._step_as_int(state["step"]) + 1
                bucket = step_buckets.setdefault(next_step, ([], [], [], [], []))
                grads, params, exp_avgs, exp_avg_sqs, states = bucket
                states.append(state)
                local_param = get_local_tensor_if_DTensor(p)
                if local_param.numel() == 0:
                    # FSDP can assign an empty local shard for a globally active
                    # output projection. TE's fused multi-tensor Adam can skip
                    # subsequent nonempty tensors when an empty tensor is present,
                    # so omit only the local kernel entry. Retain ``state`` in the
                    # bucket so this rank's global active-step counter stays in
                    # sync with ranks that own a nonempty shard.
                    continue
                grads.append(get_local_tensor_if_DTensor(p.grad))
                params.append(local_param)
                exp_avgs.append(get_local_tensor_if_DTensor(state["exp_avg"]))
                exp_avg_sqs.append(get_local_tensor_if_DTensor(state["exp_avg_sq"]))

            if not step_buckets:
                continue

            # Retain a group-level active-call counter for checkpoint compatibility,
            # but do not advance it on a fully skipped group.
            group["step"] = group["step"].to(device=device, dtype=torch.int32)  # [1]
            group["step"] += 1

            # The capturable kernel requires an inverse-scale argument; bf16-only
            # training has no grad scaler, so it is a constant one.
            kernel_inv_scale = torch.ones((1,), device=device, dtype=torch.float32)
            for step_value, (grads, params, exp_avgs, exp_avg_sqs, states) in sorted(step_buckets.items()):
                if params:
                    step = torch.tensor([step_value], dtype=torch.int32, device=device)  # [1]
                    te.pytorch.optimizers.multi_tensor_applier(
                        self._multi_tensor_adam_capturable,
                        self._dummy_overflow_buf,
                        [grads, params, exp_avgs, exp_avg_sqs],
                        lr,
                        beta1,
                        beta2,
                        eps,
                        step,
                        adam_w_mode,
                        bias_correction,
                        wd,
                        kernel_inv_scale,
                    )
                for state in states:
                    state["step"] = step_value

    def state_dict(self) -> dict[str, Any]:
        """Materialize weight-derived Hyperball radii before building a DCP template.

        DCP loads the model before the optimizer, so this runs after restored
        weights are installed. Keeping radius initialization out of parameter
        categorization also preserves model-only warm starts, where no optimizer
        state is loaded before the first step.
        """
        self._maybe_init_hyperball_radii()
        return super().state_dict()

    def load_state_dict(self, state_dict: dict) -> None:
        """Load optimizer state.

        The optimizer state (per-param momentum / exp_avg / exp_avg_sq / active
        step and the compatibility group step) round-trips through the base
        ``torch.optim.Optimizer`` state dict, so the distributed-checkpoint
        container can save/restore it with FSDP2 resharding. There is no master
        weight to restore: the FP32 weight is the parameter itself, which the
        model checkpoint carries.

        The state needs no dtype fix-up either. ``super().load_state_dict`` casts every
        floating-point state tensor to its param's dtype, which the FP32-param invariant
        makes FP32 -- so the moments and the momentum buffer come back FP32 whatever
        precision the checkpoint stored them in.
        """
        # ``Optimizer.load_state_dict`` casts floating optimizer-state tensors to
        # the parameter dtype. Preserve fixed FP32 radii across that conversion;
        # otherwise loading a BF16 model would permanently quantize its sphere.
        saved_radii: dict[nn.Parameter, torch.Tensor] = {}
        saved_state = state_dict.get("state", {})
        for saved_group, current_group in zip(state_dict.get("param_groups", []), self.param_groups, strict=True):
            for saved_param_id, current_param in zip(
                saved_group.get("params", []), current_group["params"], strict=True
            ):
                saved_param_state = saved_state.get(saved_param_id, {})
                if "hyperball_radius" in saved_param_state:
                    saved_radius = saved_param_state["hyperball_radius"]
                    # Preserve a stacked expert radius DTensor as a DTensor: its
                    # global shape and Shard(0) placement are what allow DCP to
                    # restore or reshard the per-expert values correctly.
                    saved_radii[current_param] = saved_radius.detach().float().clone()

        super().load_state_dict(state_dict)

        for group in self.param_groups:
            device = group["params"][0].device if group["params"] else "cuda"
            # load_state_dict copies param_groups from the checkpoint verbatim, so restore
            # the device tensors the capturable kernels require.
            if isinstance(group["lr"], torch.Tensor):
                group["lr"] = group["lr"].to(device=device)
            else:
                group["lr"] = torch.tensor(group["lr"], dtype=torch.float32, device=device)
            if group.get("step", None) is not None and not isinstance(group["step"], torch.Tensor):
                group["step"] = torch.tensor(group["step"], dtype=torch.int32, device=device)

        # ``super().load_state_dict`` replaces every param_group dict (it rebuilds them
        # from the checkpoint and re-attaches the current params), so the map built in
        # categorize_params now points at the discarded dicts -- the DION2 and AdamW
        # updates would read a pre-resume lr / weight_decay that no scheduler updates.
        self._param_group_map = {id(p): group for group in self.param_groups for p in group["params"]}
        self._initialize_optimizer_state()
        self._maybe_init_hyperball_radii()

        for p, radius in saved_radii.items():
            local_device = get_local_tensor_if_DTensor(p).device
            self.state[p]["hyperball_radius"] = radius.to(device=local_device, dtype=torch.float32)
        if getattr(self, "dion2_hyperball", False):
            self._dense_owner_radii = {}

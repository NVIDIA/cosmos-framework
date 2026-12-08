# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Canonical Hydra-group registry for the optimizer and scheduler SKUs."""

from typing import Any

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.core import PLACEHOLDER
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.trainer.optimization.optimizer_factory import (
    build_dion2withauxadamw_adamh_optimizer,
    build_lr_scheduler,
    build_optimizer,
)

OPTIMIZER_KWARGS: dict[str, Any] = dict(
    # Learning rate for the optimizer.
    lr=1e-4,
    # Weight decay for the optimizer.
    weight_decay=0.1,
    # Beta1 and beta2 for the optimizer.
    betas=[0.9, 0.99],
    # Epsilon for the optimizer.
    eps=1e-8,
    # Whether to use fuse updates to all parameters.
    fused=True,
    # Keys to select for the optimizer.
    keys_to_select=[],
    # Per-key LR multipliers. Maps parameter name patterns to LR multipliers.
    # E.g. {"sound2llm": 5.0, "llm2sound": 5.0} gives those params 5x the base LR.
    lr_multipliers={},
    # Whether to disable weight decay for one-dimensional params such as norm weights and biases.
    # Default is False to preserve historical optimizer behavior.
    disable_weight_decay_for_1d_params=False,
    # Regex-to-multiplier mapping for layer-wise weight decay on one-dimensional params.
    weight_decay_multipliers_for_1d_params={},
)

# Muon / Dion2 share the standard factory knobs (keys_to_select, lr_multipliers,
# disable_weight_decay_for_1d_params, weight_decay_multipliers_for_1d_params)
# plus their own orthogonalization hyperparameters. ``fused`` is required by the
# factory; the AdamW side is fused by construction and ``capturable`` is forced
# on. Both optimizers require FP32 params and update them in place, so they take
# no ``master_weights`` (unlike FusedAdam, which derives it from the parameter
# dtypes -- see
# ``_needs_master_weights`` in utils/optimizer.py).
MUON_OPTIMIZER_KWARGS: dict[str, Any] = dict(
    # Base learning rate. Muon scales matrix params by muon_lr_scale*sqrt(max(A,B));
    # the AdamW side and the per-param-group lr_multipliers use it directly.
    lr=1e-4,
    weight_decay=0.1,
    adam_betas=[0.9, 0.99],
    eps=1e-8,
    fused=True,
    keys_to_select=[],
    lr_multipliers={},
    disable_weight_decay_for_1d_params=False,
    weight_decay_multipliers_for_1d_params={},
    # Name substrings for stacked MoE expert params ([E, M, N]) to orthogonalize
    # per expert slice. Empty = experts stay on AdamW (no behavior change).
    # e.g. ["gate_up_proj", "down_proj"] for grouped-MM MoE experts.
    expert_param_keywords=[],
    # Muon-specific.
    muon_momentum=0.95,
    muon_lr_scale=0.2,
    ns_steps=5,
    nesterov=True,
    use_distributed=True,
    # MoE expert gate/up split and multi-layer NS megabatching.
    # split_expert_gate_up splits gate_up_proj [E,2I,H] into two [E,I,H] halves
    # so gate, up, and down are orthogonalized independently.
    split_expert_gate_up=False,
    # When True (requires split_expert_gate_up), batches gate+up+transposed-down
    # from one layer into a single NS call.
    batch_split_expert_ns=False,
    # Maximum total [E,I,H] matrices per NS call across K consecutive layers.
    # K = max(1, max_moe_expert_ns_matrices // (3 * E_local)).
    # 0 = K=1 (one layer at a time, same as batch_split_expert_ns alone).
    max_moe_expert_ns_matrices=0,
)

DION2_OPTIMIZER_KWARGS: dict[str, Any] = dict(
    lr=1e-4,
    weight_decay=0.1,
    adam_betas=[0.9, 0.99],
    eps=1e-8,
    fused=True,
    keys_to_select=[],
    lr_multipliers={},
    disable_weight_decay_for_1d_params=False,
    weight_decay_multipliers_for_1d_params={},
    # Name substrings for stacked MoE expert params ([E, M, N]) to orthogonalize
    # per expert slice. Empty = experts stay on AdamW (no behavior change).
    # e.g. ["gate_up_proj", "down_proj"] for grouped-MM MoE experts.
    expert_param_keywords=[],
    # Muon/Dion2-specific.
    muon_momentum=0.95,
    muon_lr_scale=0.2,
    ns_steps=5,
    nesterov=True,
    use_distributed=True,
    # Dion2-specific: submatrix selection fraction and error-feedback decay.
    fraction=1.0,
    ef_decay=0.95,
    # Maximum same-shape matrix count processed per rank in one redistribution.
    # Each shape group independently uses the smaller of this cap and ceil(group_size / FSDP size).
    max_dion2_megabatch_width=25,
    # Opt-in Torch/NVTX annotations for forward/NS/reverse/apply phases.
    dion2_profile_phases=False,
    # Opt-in 2-D hierarchical redistribution (intra-domain all-to-all + inter-domain all-gather).
    dion2_allgather_redistribute=False,
    dion2_allgather_intra_group_size=1,
    # Shared and routed MoE expert gate/up splitting, plus multi-layer NS megabatching.
    split_expert_gate_up=False,
    batch_split_expert_ns=False,
    max_moe_expert_ns_matrices=0,
    # Step every fused QKV weight (``qkv_proj`` of a module declaring ``qkv_split_rows``) as its
    # separate Q, K and V matrices, like Megatron's split-QKV Muon / MuonH (--hyperp-split-qkv).
    split_fused_qkv=False,
    # Opt-in Hyperball wrapper for every DION2 matrix update. When enabled,
    # DION2 skips DION2-side weight decay and preserves each matrix's initial
    # global Frobenius norm. Direct mode uses the group LR directly; exact
    # conversion restores vanilla DION2 shape scaling.
    dion2_hyperball=False,
    # Hyperball LR modes:
    # - False (direct): constrained matrices use the group LR directly, and
    #   muon_lr_scale is ignored. Hyperball-skipped matrices retain vanilla scaling.
    # - True (exact): preserve the Newton-Schulz output norm and use the vanilla
    #   DION2 effective LR: group_lr * muon_lr_scale * sqrt(max(M, N)).
    dion2_hyperball_exact_lr_conversion=False,
    # Regexes for matrices that remain DION2-routed but bypass Hyperball. This
    # supports zero-initialized matrices, which cannot define a nonzero sphere.
    # For example, when training from scratch with a shared-expert down
    # projection explicitly initialized to all zeros, use:
    # (r"(?:^|\.)shared_expert\.down_proj\.weight$",)
    # This differs from orthogonalize_skip_patterns: matching parameters remain
    # on vanilla DION2 rather than being routed to AdamW.
    dion2_hyperball_skip_patterns=(),
    hyperball_eps=1e-8,
)


LAMBDACOSINE_KWARGS: dict[str, Any] = dict(
    warm_up_steps=[2000],
    cycle_lengths=[100000],
    f_start=[0.0],
    f_max=[1.0],
    f_min=[0.0],
    verbosity_interval=0,
)


def register_optimizers(optimizer_kwargs: dict[str, Any]) -> None:
    """Register the ``fusedadamw`` and ``adamw`` SKUs."""
    cs = ConfigStore.instance()
    cs.store(
        group="optimizer",
        package="optimizer",
        name="fusedadamw",
        node=L(build_optimizer)(
            model=PLACEHOLDER,
            optimizer_type="FusedAdam",
            **optimizer_kwargs,
        ),
    )
    cs.store(
        group="optimizer",
        package="optimizer",
        name="adamw",
        node=L(build_optimizer)(
            model=PLACEHOLDER,
            optimizer_type="AdamW",
            **optimizer_kwargs,
        ),
    )
    cs.store(
        group="optimizer",
        package="optimizer",
        name="muonwithauxadamw",
        node=L(build_optimizer)(
            model=PLACEHOLDER,
            optimizer_type="MuonWithAuxAdamW",
            **MUON_OPTIMIZER_KWARGS,
        ),
    )
    cs.store(
        group="optimizer",
        package="optimizer",
        name="dion2withauxadamw",
        node=L(build_optimizer)(
            model=PLACEHOLDER,
            optimizer_type="Dion2WithAuxAdamW",
            **DION2_OPTIMIZER_KWARGS,
        ),
    )
    cs.store(
        group="optimizer",
        package="optimizer",
        name="dion2hwithauxadamw",
        node=L(build_optimizer)(
            model=PLACEHOLDER,
            optimizer_type="Dion2WithAuxAdamW",
            **{**DION2_OPTIMIZER_KWARGS, "dion2_hyperball": True},
        ),
    )
    cs.store(
        group="optimizer",
        package="optimizer",
        name="dion2h_adamh",
        node=L(build_dion2withauxadamw_adamh_optimizer)(
            model=PLACEHOLDER,
            # Switching from dion2hwithauxadamw: start in a fresh run directory and set checkpoint.load_path to
            # the old checkpoint. Set checkpoint.load_training_state=False and checkpoint.only_load_scheduler_state=False
            # to load model weights only. Full resume requires a mixed checkpoint with matching parameter roles.
            # Each experiment supplies its parameter roles and AdamH recipe.
            adamh_patterns=PLACEHOLDER,
            adamh_kwargs=PLACEHOLDER,
            **{**DION2_OPTIMIZER_KWARGS, "dion2_hyperball": True},
        ),
    )


def register_schedulers(lambdacosine_kwargs: dict[str, Any]) -> None:
    """Register the learning-rate scheduler SKUs."""
    cs = ConfigStore.instance()
    cs.store(
        group="scheduler",
        package="scheduler",
        name="lambdalinear",
        node=L(build_lr_scheduler)(
            optimizer=PLACEHOLDER,
            lr_scheduler_type="LambdaLinear",
            warm_up_steps=[1000],
            cycle_lengths=[10000000000000],
            f_start=[1.0e-6],
            f_max=[1.0],
            f_min=[1.0],
            # Registered so ``scheduler.hold_after_last_cycle=True`` overrides it without a ``+`` prefix.
            hold_after_last_cycle=False,
        ),
    )
    cs.store(
        group="scheduler",
        package="scheduler",
        name="lambdacosine",
        node=L(build_lr_scheduler)(
            optimizer=PLACEHOLDER,
            lr_scheduler_type="LambdaCosine",
            **{"hold_after_last_cycle": False, **lambdacosine_kwargs},
        ),
    )
    # WSD (Warmup-Stable-Decay) scheduler for LLM pretraining
    cs.store(
        group="scheduler",
        package="scheduler",
        name="wsd",
        node=L(build_lr_scheduler)(
            optimizer=PLACEHOLDER,
            lr_scheduler_type="wsd",
            warm_up_steps=2000,
            total_steps=50000,
            decay_steps=5000,
            decay_type="cosine",
            f_start=0.01,
            f_max=1.0,
            f_min=0.1,
        ),
    )
    # WSFD (Warmup-SlowDecay-FastDecay) scheduler for LLM pretraining
    cs.store(
        group="scheduler",
        package="scheduler",
        name="wsfd",
        node=L(build_lr_scheduler)(
            optimizer=PLACEHOLDER,
            lr_scheduler_type="wsfd",
            warm_up_steps=2000,
            total_steps=50000,
            decay_steps=5000,
            decay_type="cosine",
            f_start=0.01,
            f_max=1.0,
            f_cooldown_start=0.9,
            f_min=0.1,
        ),
    )
    # Constant scheduler: multiplier is always 1 (no-op) for the entire run.
    cs.store(
        group="scheduler",
        package="scheduler",
        name="constant",
        node=L(build_lr_scheduler)(
            optimizer=PLACEHOLDER,
            lr_scheduler_type="constant",
        ),
    )


def register_optimizer() -> None:
    """VFM project-root entry point."""
    register_optimizers(OPTIMIZER_KWARGS)


def register_scheduler() -> None:
    """VFM project-root entry point."""
    register_schedulers(LAMBDACOSINE_KWARGS)

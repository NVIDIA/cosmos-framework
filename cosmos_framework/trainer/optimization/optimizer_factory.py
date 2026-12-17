# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import collections
import copy
import json
import math
import os
import re
from typing import Any, Iterable, Iterator, NamedTuple

import torch
import torch.nn as nn
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict, set_optimizer_state_dict
from torch.distributed.checkpoint.stateful import Stateful
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.optimization.adamh import AdamH
from cosmos_framework.trainer.optimization.lr_scheduler import (
    ConstantScheduler,
    LambdaLinearScheduler,
    LambdaWarmUpCosineScheduler,
    WSDScheduler,
    WSFDScheduler,
)
from cosmos_framework.utils.quantized_optimizer_names import QUANTIZED_OPTIMIZER_NAMES

# Hybrid orthogonalizing optimizers (Muon / Dion2) that own their parameter
# categorization and run their own collective communication. They must be built
# as a single optimizer instance over all selected params (no per-device-mesh
# split) and need ``categorize_params`` called after construction.
_AUX_ADAMW_OPTIMIZERS = ("muonwithauxadamw", "dion2withauxadamw")

# Optimizers that can keep FP32 master copies of the parameters they update.
# Whether they actually do is decided per build by ``_needs_master_weights``.
# FusedAdam is the only one: the Muon/Dion2 pair requires FP32 params and updates them
# in place, so a master there would duplicate the parameter bit-for-bit, and both reject
# the kwarg rather than ignoring it.
_MASTER_WEIGHT_OPTIMIZERS = ("fusedadam",)

# Preserve each optimizer constructor's default when callers omit weight_decay.
_DEFAULT_WEIGHT_DECAY_BY_OPTIMIZER = {
    "adam": 0.0,
    "adamw": 0.01,
    "fusedadam": 0.0,
    "muonwithauxadamw": 0.1,
    "dion2withauxadamw": 0.1,
    # Shared eight-bit AdamW (bitsandbytes AdamW8bit) keeps torch AdamW's default decay.
    "adamw_bnb_8bit": 0.01,
    "paged_adamw_8bit": 0.01,
}


class ParamMetadata(NamedTuple):
    lr: float
    weight_decay: float


def _convert_omegaconf_to_python(obj: Any) -> Any:
    """Convert OmegaConf types to plain Python types.

    This is needed because PyTorch's checkpoint utilities don't handle
    OmegaConf types like ListConfig and DictConfig.
    """
    if isinstance(obj, (ListConfig, DictConfig)):
        return OmegaConf.to_container(obj, resolve=True)
    return obj


def _needs_master_weights(params: list[nn.Parameter] | list[dict[str, Any]]) -> bool:
    """Whether an FP32 master copy of each parameter would buy any precision.

    A master weight exists to give a low-precision parameter a higher-precision
    accumulator. For a parameter that is already FP32 it is a bit-identical duplicate:
    the same update, but 4 extra bytes per element and a copy every step. So masters are
    only worth maintaining when some parameter is not already FP32, which is what setting
    ``parallelism.fsdp_master_dtype`` equal to ``precision`` (no FSDP mixed precision)
    produces. Under FSDP mixed precision the sharded param the optimizer steps IS the
    FP32 master, and it is what the checkpoint stores.

    Args:
        params: Either a flat parameter list or PyTorch param-group dicts.
    """
    for entry in params:
        group = entry["params"] if isinstance(entry, dict) else [entry]
        if any(p.dtype != torch.float32 for p in group):
            return True
    return False


def require_fp32_param_group(param_group: dict, optimizer_name: str, reason: str, master_weights: bool = False) -> None:
    """Normalize ``param_group["params"]`` and reject it if any param isn't FP32.

    No-op when ``master_weights`` is True: a master weight is a higher-precision
    accumulator for a lower-precision parameter, so the parameter's own dtype is
    then unconstrained (see :func:`_needs_master_weights`).

    Otherwise mirrors ``torch.optim.Optimizer.add_param_group``'s own normalization
    (a single Tensor or a generator becomes a list) and writes the normalized list
    back onto ``param_group`` in place, so callers can validate *before* handing the
    group to ``super().add_param_group()`` -- which appends to ``self.param_groups``
    unconditionally, so validating after the call would leave a rejected group
    registered if a caller caught the ``ValueError`` and kept stepping.

    Args:
        param_group: The group dict passed to ``add_param_group``; mutated in place.
        optimizer_name: Name used in the error message (e.g. "Dion2WithAuxAdamW").
        reason: Clause explaining why this optimizer needs FP32 params, appended
            after ``"{optimizer_name} requires FP32 parameters -- "``.
        master_weights: When True, skip validation entirely (see above).
    """
    if master_weights:
        return
    params = param_group["params"]
    params = [params] if isinstance(params, torch.Tensor) else list(params)
    dtypes = {p.dtype for p in params if p.dtype != torch.float32}
    if dtypes:
        raise ValueError(
            f"{optimizer_name} requires FP32 parameters -- {reason} -- but got "
            f"{sorted(str(dtype) for dtype in dtypes)}. Allocate the model in float32 and get "
            "the low-precision forward/backward from FSDP2's MixedPrecisionPolicy("
            "param_dtype=torch.bfloat16, reduce_dtype=torch.float32) rather than casting the "
            "parameters."
        )
    param_group["params"] = params


def _optimizer_cls(
    params: list[nn.Parameter] | list[dict[str, Any]],
    optimizer_type: str,
    **optimizer_kwargs: Any,
) -> torch.optim.Optimizer:
    """Dispatch to the requested optimizer class with the right kwargs.

    Supported ``optimizer_type`` values (case-insensitive):

    - ``"adam"`` / ``"adamw"``: forwarded to ``torch.optim.Adam`` /
      ``torch.optim.AdamW``.  ``fused`` (if present in ``optimizer_kwargs``)
      flows through and selects the fused CUDA kernel.
    - ``"fusedadam"``: NVIDIA's :class:`cosmos_framework.trainer.optimization.fused_adam.FusedAdam`.
      It is fused by construction and rejects a ``fused`` kwarg, so any
      ``fused`` entry is popped before instantiation.  We force ``capturable=True``
      because it is the only mode exercised in our distributed training stack, and
      default ``master_weights`` to whether the params need one (see
      :func:`_needs_master_weights`); an explicit value in ``optimizer_kwargs`` wins.
    - ``"muonwithauxadamw"`` / ``"dion2withauxadamw"``: hybrid orthogonalizing
      optimizers.  ``fused`` is popped and ``capturable`` forced on as above, but
      ``master_weights`` is never passed: both require FP32 params, update them in
      place, and reject the kwarg.

    Raises ``NotImplementedError`` for any other ``optimizer_type``.
    """
    # Master weights are derived, not configured: they are dead weight when the
    # optimizer already owns fp32 params. Computed here for the one branch below
    # that supports them, where an explicit config value still wins.
    master_weights = False
    if optimizer_type.lower() in _MASTER_WEIGHT_OPTIMIZERS:
        master_weights = _needs_master_weights(params)
        log.info(f"{optimizer_type}: master_weights={master_weights} (derived from parameter dtypes)")

    if optimizer_type.lower() == "adam":
        optimizer = torch.optim.Adam(params, **optimizer_kwargs)
    elif optimizer_type.lower() == "adamw":
        optimizer = torch.optim.AdamW(params, **optimizer_kwargs)
    elif optimizer_type.lower() == "fusedadam":
        from cosmos_framework.trainer.optimization.fused_adam import FusedAdam

        # FusedAdam is fused by construction and does not accept a ``fused`` kwarg.
        optimizer_kwargs.pop("fused", None)
        # Force ``capturable`` on -- the only configuration exercised in our
        # distributed-training stack.  Overwrite in-place rather than passing as a
        # positional keyword, otherwise a caller that also sets the flag would trigger a
        # duplicate-kwarg ``TypeError``.
        optimizer_kwargs["capturable"] = True
        # Master weights only when the params are not already FP32: under FSDP mixed
        # precision the sharded param IS the FP32 master, so a second copy would be a
        # bit-identical duplicate. ``setdefault`` leaves an explicit config value alone.
        optimizer_kwargs.setdefault("master_weights", master_weights)
        optimizer = FusedAdam(params, **optimizer_kwargs)
    elif optimizer_type.lower() == "muonwithauxadamw":
        from cosmos_framework.trainer.optimization.muon_with_aux_adamw import MuonWithAuxAdamW

        # Muon's AdamW side is the TE-fused kernel; it is fused by construction and
        # absorbs ``fused`` via **kwargs, but we pop it here to be explicit.
        optimizer_kwargs.pop("fused", None)
        optimizer_kwargs["capturable"] = True
        # ``master_weights`` is deliberately not forced on here (unlike FusedAdam): Muon
        # requires FP32 params and updates them in place, so a master weight would
        # duplicate the param bit-for-bit. It rejects the kwarg rather than ignoring it, so
        # a config that still sets it fails loudly instead of paying for a no-op copy.
        optimizer = MuonWithAuxAdamW(params, **optimizer_kwargs)
    elif optimizer_type.lower() == "dion2withauxadamw":
        from cosmos_framework.trainer.optimization.dion2_with_aux_adamw import Dion2WithAuxAdamW

        optimizer_kwargs.pop("fused", None)
        optimizer_kwargs["capturable"] = True
        # ``master_weights`` is deliberately not forced on here (unlike FusedAdam):
        # Dion2 requires FP32 params and updates them in place, so a master weight would
        # duplicate the param bit-for-bit. It rejects the kwarg rather than ignoring it, so
        # a config that still sets it fails loudly instead of paying for a no-op copy.
        optimizer = Dion2WithAuxAdamW(params, **optimizer_kwargs)
    else:
        raise NotImplementedError(f"Optimizer {optimizer_type} not found.")
    return optimizer


def _build_params_with_metadata(
    model: nn.Module,
    keys_to_select: list[str],
    lr_multipliers: dict[str, float],
    base_lr: float,
    base_weight_decay: float,
    disable_weight_decay_for_1d_params: bool,
    weight_decay_skip_patterns: tuple[str, ...] = (),
    weight_decay_multipliers_for_1d_params: dict[str, float] | None = None,
) -> list[tuple[nn.Parameter, ParamMetadata]]:
    """Filter trainable parameters and tag each with its effective LR and weight decay.

    Walks ``model.named_parameters()`` once and produces one
    ``(param, ParamMetadata)`` entry per parameter that survives the
    ``keys_to_select`` filter and belong to regular model.  Has the side
    effect of freezing (``requires_grad=False``) every parameter that
    does NOT match ``keys_to_select`` when that list is non-empty.

    Selection rule:
        - If ``keys_to_select`` is empty, every parameter is kept.
        - Otherwise, a parameter is kept iff its dotted name contains at least
          one entry of ``keys_to_select`` as a substring.

    Effective LR:
        ``ParamMetadata.lr = base_lr * matched_multiplier`` where
        ``matched_multiplier`` is the value associated with the first
        ``lr_multipliers`` pattern whose key occurs as a substring in the
        parameter name (iteration order of the dict is significant); defaults
        to ``1.0`` if no pattern matches.

    Effective weight decay:
        Every parameter starts with ``base_weight_decay``. Regexes in
        ``weight_decay_multipliers_for_1d_params`` apply only to parameters
        with exactly one dimension and scale the base value. Every configured
        multiplier pattern must apply to at least one selected parameter.
        Explicit skip patterns and ``disable_weight_decay_for_1d_params`` set
        the value to zero.

    Args:
        model: Module whose ``named_parameters()`` to scan.  Only parameters
            under the ``net.`` subtree are considered; EMA-network parameters
            (``net_ema.*``) are intentionally skipped.
        keys_to_select: Substrings used to allowlist parameter names.  Empty
            list = train everything.
        lr_multipliers: Ordered mapping from name-substring to LR multiplier.
            First match wins per parameter.
        base_lr: Base learning rate; each parameter's effective LR is
            ``base_lr * matched_multiplier``.
        base_weight_decay: Base optimizer weight decay; one-dimensional
            multiplier rules scale this value.
        disable_weight_decay_for_1d_params: When ``True``, 1-D parameters are
            tagged with ``weight_decay=0.0``. Mutually exclusive with
            ``weight_decay_multipliers_for_1d_params``.
        weight_decay_skip_patterns: Regex patterns matched (``re.search``) against
            each parameter's dotted name. Any parameter whose name matches is tagged
            with ``weight_decay=0.0``. This
            is the general, name-based way to exclude specific weights from weight
            decay -- e.g. ``r"\\.gate\\.weight$"`` for MoE router/gate weights. Empty
            (default) skips nothing. Applied in addition to the shape-based
            ``disable_weight_decay_for_1d_params`` rule.
        weight_decay_multipliers_for_1d_params: Mapping from parameter-name
            regex to a non-negative multiplier on ``base_weight_decay``. Rules
            apply only to parameters with exactly one dimension. Matching
            rules must be disjoint for every selected parameter, and every
            pattern must apply to at least one selected parameter.

    Returns:
        List of ``(nn.Parameter, ParamMetadata)`` pairs covering every kept
        parameter.  Frozen parameters are not included.
    """
    # Optimize only the regular ``net.`` subtree; the sibling ``net_ema``
    # subtree is intentionally skipped.  Materialize once so we can ``len()``
    # the total below -- ``named_parameters()`` is a generator.
    net_params = dict(model.net.named_parameters())
    param_dict = {pn: p for pn, p in net_params.items() if p.requires_grad}

    weight_decay_multipliers_for_1d_params = weight_decay_multipliers_for_1d_params or {}
    if disable_weight_decay_for_1d_params and weight_decay_multipliers_for_1d_params:
        raise ValueError(
            "`disable_weight_decay_for_1d_params=True` cannot be combined with "
            "`weight_decay_multipliers_for_1d_params`; the former would force every 1-D weight decay to zero."
        )
    for pattern, multiplier in weight_decay_multipliers_for_1d_params.items():
        if not math.isfinite(multiplier) or multiplier < 0:
            raise ValueError(
                f"Weight-decay multiplier for pattern {pattern!r} must be finite and non-negative, got {multiplier}."
            )

    # Precompile the weight-decay regexes once.
    skip_res = [re.compile(pat) for pat in weight_decay_skip_patterns]
    multiplier_res = [
        (pattern, re.compile(pattern), multiplier)
        for pattern, multiplier in weight_decay_multipliers_for_1d_params.items()
    ]
    matched_params_by_multiplier_pattern: dict[str, list[str]] = {
        pattern: [] for pattern in weight_decay_multipliers_for_1d_params
    }

    params_with_metadata: list[tuple[nn.Parameter, ParamMetadata]] = []

    for pn, p in param_dict.items():
        if len(keys_to_select) > 0 and not any(key in pn for key in keys_to_select):
            p.requires_grad = False
            continue

        # Find the matching multiplier for the parameter.
        matched_mult = 1.0
        for pattern, mult in lr_multipliers.items():
            if pattern in pn:
                matched_mult = mult
                break

        # Skip rules take priority. Layer-wise multipliers apply only to 1-D
        # parameters, which hybrid Muon/Dion2 optimizers route through their
        # auxiliary AdamW branch; matrix parameters retain the base weight decay.
        effective_weight_decay = base_weight_decay
        if any(r.search(pn) for r in skip_res):
            effective_weight_decay = 0.0
        elif disable_weight_decay_for_1d_params and p.dim() < 2:
            effective_weight_decay = 0.0
        elif p.dim() == 1:
            matching_rules = [
                (pattern, multiplier) for pattern, regex, multiplier in multiplier_res if regex.search(pn)
            ]
            if len(matching_rules) > 1:
                matching_patterns = [pattern for pattern, _ in matching_rules]
                raise ValueError(
                    f"1-D parameter {pn!r} matches multiple weight-decay multiplier patterns: "
                    f"{matching_patterns}. Make the patterns disjoint."
                )
            if matching_rules:
                pattern, multiplier = matching_rules[0]
                matched_params_by_multiplier_pattern[pattern].append(pn)
                effective_weight_decay *= multiplier

        params_with_metadata.append(
            (
                p,
                ParamMetadata(
                    lr=base_lr * matched_mult,
                    weight_decay=effective_weight_decay,
                ),
            )
        )

    unmatched_multiplier_patterns = [
        pattern for pattern, matched_params in matched_params_by_multiplier_pattern.items() if not matched_params
    ]
    if unmatched_multiplier_patterns:
        raise ValueError(
            "Weight-decay multiplier patterns did not apply to any selected 1-D parameter: "
            f"{unmatched_multiplier_patterns}."
        )
    for pattern, multiplier in weight_decay_multipliers_for_1d_params.items():
        matched_params = matched_params_by_multiplier_pattern[pattern]
        log.info(
            f"Applying weight-decay multiplier {multiplier}x "
            f"(effective weight_decay={base_weight_decay * multiplier}) for pattern {pattern!r} "
            f"to {len(matched_params)} selected 1-D parameters: {matched_params}",
            rank0_only=True,
        )

    log.info(
        f"Total tensors: {len(net_params)}, "
        f"trainable tensors: {len(param_dict)}, "
        f"selected tensors: {len(params_with_metadata)}"
    )

    return params_with_metadata


def _select_params_with_metadata(
    model: nn.Module, optimizer_type: str, optimizer_kwargs: dict[str, Any]
) -> list[tuple[nn.Parameter, ParamMetadata]]:
    """Select trainable parameters and consume factory-only options from optimizer_kwargs."""
    # Pop only the container-level kwargs.  ``fused`` and ``lr`` are
    # intentionally NOT popped: ``fused`` must flow through to
    # ``torch.optim.AdamW`` / ``Adam`` so the fused CUDA kernel is actually
    # selected, and ``lr`` is needed both here (as the base for per-group
    # multipliers) and by the underlying optimizer (as the group-level
    # default).
    keys_to_select = optimizer_kwargs.pop("keys_to_select", [])
    lr_multipliers: dict[str, float] = optimizer_kwargs.pop("lr_multipliers", {})
    disable_weight_decay_for_1d_params = optimizer_kwargs.pop("disable_weight_decay_for_1d_params", False)
    weight_decay_multipliers_for_1d_params: dict[str, float] = optimizer_kwargs.pop(
        "weight_decay_multipliers_for_1d_params", {}
    )
    # General, name-based weight-decay exclusion (regexes matched against param
    # names). Factory-only, so a plain pop. Normalize to a tuple of str.
    weight_decay_skip_patterns = tuple(optimizer_kwargs.pop("weight_decay_skip_patterns", None) or ())
    # Orthogonalization-skip regexes (force matching 2D Linear weights to AdamW).
    # POP (not read) so it never leaks into a plain Adam/AdamW/FusedAdam constructor
    # (fixed signatures -> TypeError); re-inserted below only for the Muon/Dion2
    # (aux) optimizers, which accept it as a named arg. Normalize to a tuple of str.
    orthogonalize_skip_patterns = tuple(optimizer_kwargs.pop("orthogonalize_skip_patterns", None) or ())

    if optimizer_type.lower() in _AUX_ADAMW_OPTIMIZERS:
        optimizer_kwargs["orthogonalize_skip_patterns"] = orthogonalize_skip_patterns

    quantized = optimizer_type.lower() in QUANTIZED_OPTIMIZER_NAMES
    if quantized and optimizer_kwargs.get("fused", False):
        raise ValueError(f"{optimizer_type} does not support fused=True; set optimizer fused=False")
    if not quantized and not optimizer_kwargs.get("fused", False):
        raise ValueError("Optimizers with fused=False are not supported; pass fused=True in optimizer_kwargs.")
    if "lr" not in optimizer_kwargs:
        raise ValueError("`lr` is required in optimizer_kwargs (used as the base for per-group LR multipliers).")

    base_lr = optimizer_kwargs["lr"]
    if "weight_decay" in optimizer_kwargs:
        base_weight_decay = optimizer_kwargs["weight_decay"]
    else:
        try:
            base_weight_decay = _DEFAULT_WEIGHT_DECAY_BY_OPTIMIZER[optimizer_type.lower()]
        except KeyError as error:
            raise ValueError(
                f"No default weight_decay is registered for optimizer {optimizer_type!r}. "
                "Add its constructor default to _DEFAULT_WEIGHT_DECAY_BY_OPTIMIZER or configure "
                "weight_decay explicitly."
            ) from error
    return _build_params_with_metadata(
        model,
        keys_to_select=keys_to_select,
        lr_multipliers=lr_multipliers,
        base_lr=base_lr,
        base_weight_decay=base_weight_decay,
        disable_weight_decay_for_1d_params=disable_weight_decay_for_1d_params,
        weight_decay_skip_patterns=weight_decay_skip_patterns,
        weight_decay_multipliers_for_1d_params=weight_decay_multipliers_for_1d_params,
    )


def _build_param_groups(
    params_with_metadata: list[tuple[nn.Parameter, ParamMetadata]],
) -> list[dict[str, Any]]:
    """Group parameters with identical effective LR and weight decay."""
    params_by_metadata: dict[ParamMetadata, list[nn.Parameter]] = collections.defaultdict(list)
    for param, metadata in params_with_metadata:
        params_by_metadata[metadata].append(param)

    param_groups: list[dict[str, Any]] = []
    for metadata, params in sorted(params_by_metadata.items()):
        log.info(
            f"Param group (lr={metadata.lr}, weight_decay={metadata.weight_decay}): "
            f"{len(params):,} tensors, {sum(p.numel() for p in params):,} elements"
        )

        param_group: dict[str, Any] = {
            "params": params,
            "lr": metadata.lr,
            "weight_decay": metadata.weight_decay,
        }
        param_groups.append(param_group)

    return param_groups


def _build_optimizer_internal(
    params_with_metadata: list[tuple[nn.Parameter, ParamMetadata]],
    optimizer_type: str,
    **optimizer_kwargs: Any,
) -> torch.optim.Optimizer:
    """Bucket per-parameter metadata into PyTorch param groups and instantiate the optimizer.

    Parameters sharing the same ``ParamMetadata`` (i.e. identical effective LR
    and effective weight decay) are collapsed into a single ``torch.optim``
    param group. Each resulting group carries explicit ``"lr"`` and
    ``"weight_decay"`` values.

    Args:
        params_with_metadata: Output of :func:`_build_params_with_metadata` —
            one ``(param, ParamMetadata)`` entry per trainable parameter.
        optimizer_type: Optimizer kind string accepted by :func:`_optimizer_cls`
            (``"adam"``, ``"adamw"``, or ``"fusedadam"``).
        **optimizer_kwargs: Forwarded to the optimizer constructor.  ``"lr"`` is
            ignored at the group level (each group sets its own LR) but must
            still be present because PyTorch optimizers require a default.

    Returns:
        A ``torch.optim.Optimizer`` configured with one param group per distinct
        ``ParamMetadata`` value found in ``params_with_metadata``.
    """
    return _optimizer_cls(_build_param_groups(params_with_metadata), optimizer_type, **optimizer_kwargs)


def rank_local_skip_matches(keys_to_skip_loading: list[str], optimizer_names: Iterable[str]) -> list[str]:
    """``keys_to_skip_loading`` patterns that name a parameter the rank-local optimizer trains.

    Matched as the DCP ``CustomLoadPlanner`` matches model keys: a substring of the model
    state-dict FQN, which carries the ``net.`` prefix that the optimizer's ``model.net``-relative
    names lack.
    """
    names = [f"net.{name}" for name in optimizer_names]
    return [skip for skip in keys_to_skip_loading if any(skip in name for name in names)]


# Shared eight-bit AdamW (``cosmos_framework.utils.quantized_optimizer``) behind the
# shared FP32 update owner. Selected only by name (``QUANTIZED_OPTIMIZER_NAMES``); the
# legacy optimizers are unchanged.
# Constructor options the eight-bit backend can honor exactly. Anything else (e.g. amsgrad,
# master_weights, foreach) is rejected rather than silently dropped.
_QUANTIZED_OPTIMIZER_KWARGS = frozenset(
    {"lr", "betas", "eps", "weight_decay", "fused", "bnb_min_8bit_size", "bnb_fp32_state_names"}
)


def _build_quantized_optimizer(
    model: nn.Module,
    params_with_metadata: list[tuple[nn.Parameter, ParamMetadata]],
    optimizer_type: str,
    optimizer_kwargs: dict[str, Any],
    base_weight_decay: float,
) -> torch.optim.Optimizer:
    """One shared FP32-update-owner optimizer over the final (FSDP2) trainables.

    Uses the identical (lr, weight_decay) grouping as the legacy path
    (``_build_param_groups``); every group carries its resolved decay, and
    ``base_weight_decay`` is the container's already-resolved default. FP32 FSDP shards
    are their own masters (aliased, no copy); BF16 storage gets one tracked FP32 copy.
    Gradients arrive after native reduction and the native global-norm clip callback.
    Only a single one-dimensional full-world FSDP2 shard mesh (or one unsharded device)
    is supported; HSDP/TP/EP layouts fail here, before any optimizer state exists.

    A nonfinite gradient on any rank skips the step on every rank without changing masters,
    moments or weights, and logs it. That matches the legacy generator optimizers, which
    survive such a step (``GradClip``/``SkipNaNStep``); as there, the trainer still advances
    the LR scheduler.

    Resume also follows the legacy container: the checkpoint's structure must match, but its
    group hyperparameters need not; the configured weight decay and epsilon are re-applied after
    loading (``resume_hyperparameters="configured"``).
    """
    from types import SimpleNamespace

    from cosmos_framework.utils.optimizer_master import MasterWeightOptimizer
    from cosmos_framework.utils.quantized_optimizer_names import validate_quantized_options

    unsupported = set(optimizer_kwargs) - _QUANTIZED_OPTIMIZER_KWARGS
    if unsupported:
        raise ValueError(f"{optimizer_type} does not support optimizer options {sorted(unsupported)}")
    lr = optimizer_kwargs["lr"]
    betas = tuple(optimizer_kwargs.get("betas", (0.9, 0.999)))
    eps = optimizer_kwargs.get("eps", 1e-8)
    bnb_min_8bit_size = optimizer_kwargs.get("bnb_min_8bit_size", 4096)
    bnb_fp32_state_names = list(optimizer_kwargs.get("bnb_fp32_state_names", ()))
    # The same checks OptimizerConfig runs, on the raw values, before any conversion or allocation.
    validate_quantized_options(
        lr=lr,
        eps=eps,
        weight_decay=base_weight_decay,
        betas=betas,
        bnb_min_8bit_size=bnb_min_8bit_size,
        bnb_fp32_state_names=bnb_fp32_state_names,
        owner="optimizer",
    )
    param_groups = _build_param_groups(params_with_metadata)
    for group in param_groups:
        # Each group's effective values, after lr_multipliers and the 1-D weight-decay rules.
        for key in ("lr", "weight_decay"):
            if not math.isfinite(group[key]) or group[key] < 0:
                raise ValueError(
                    f"{optimizer_type} parameter group {key}={group[key]} must be finite and non-negative "
                    "(after lr_multipliers and weight_decay_multipliers_for_1d_params)"
                )
    config = SimpleNamespace(
        name=optimizer_type.lower(),
        impl="",
        lr=float(lr),
        betas=tuple(float(b) for b in betas),
        eps=float(eps),
        weight_decay=float(base_weight_decay),
        bnb_min_8bit_size=int(bnb_min_8bit_size),
        bnb_fp32_state_names=bnb_fp32_state_names,
    )
    optimizer = MasterWeightOptimizer(model.net, param_groups, config)
    optimizer.nonfinite_policy = "skip"
    optimizer.resume_hyperparameters = "configured"
    return optimizer


class OptimizersContainer(Stateful):
    """
    Utility for calling step/zero_grad on multiple optimizers, and
    saving/loading optimizer state_dict at checkpoint.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer_type: str,
        **optimizer_kwargs: Any,
    ) -> None:
        """Build per-device-mesh optimizers and expose them as a single Stateful container.

        Parameters are first filtered + tagged with metadata via
        :func:`_build_params_with_metadata` and then sub-grouped by
        ``param.device_mesh.mesh_dim_names`` (or ``"default"`` when no mesh is
        attached).  One ``torch.optim`` instance is created per resulting mesh
        bucket so fused kernels see only same-mesh DTensors — required for
        FSDP2-aware optimizer state-dict resharding.

        Args:
            model: Model to build the optimizer(s) for.  ``model.parameters()``
                provides the parameter universe and is also passed through to
                ``get_optimizer_state_dict`` / ``set_optimizer_state_dict`` for
                checkpointing.
            optimizer_type: Optimizer kind string accepted by
                :func:`_optimizer_cls` (``"adam"``, ``"adamw"``, ``"fusedadam"``).
            **optimizer_kwargs: Forwarded to the optimizer constructor, with the
                following container-level kwargs intercepted first:

                - ``fused`` (required): Must be truthy. Forwarded to
                  ``torch.optim.AdamW`` / ``Adam`` so they use the fused CUDA
                  kernel; ignored for ``"fusedadam"`` which is fused by
                  construction.  Eager optimizers are not supported.
                - ``lr`` (required): Base learning rate.  Each param group's
                  effective LR is ``lr * matched_multiplier``; ``lr`` is still
                  required because PyTorch optimizers expect a default.
                - ``keys_to_select`` (optional, default ``[]``): List of
                  substrings; only params whose names contain at least one are
                  trained.  Empty list = train every parameter.
                - ``lr_multipliers`` (optional, default ``{}``): Ordered dict
                  mapping param-name substrings to LR multipliers.  First match
                  wins; unmatched selected params use multiplier ``1.0``.
                - ``disable_weight_decay_for_1d_params`` (optional, default
                  ``False``): When true, parameters with ``dim() < 2`` (norm
                  weights, biases, etc.) get ``weight_decay=0.0`` in their
                  param group regardless of the optimizer-wide ``weight_decay``.
                - ``weight_decay_skip_patterns`` (optional, default ``[]``): List of
                  regexes matched against parameter names; matching params get
                  ``weight_decay=0.0`` in their param group (honored by AdamW and
                  Muon/Dion2 alike). General, name-based way to exclude specific
                  weights from weight decay -- e.g. ``r"\\.gate\\.weight$"`` for MoE
                  router/gate weights. Independent of the router-to-AdamW routing.
                - ``weight_decay_multipliers_for_1d_params`` (optional, default
                  ``{}``): Regex-to-multiplier mapping applied to the base weight
                  decay for matching 1-D parameters only.
        """
        self.model = model
        self.optimizers: list[torch.optim.Optimizer] = []

        params_with_metadata = _select_params_with_metadata(model, optimizer_type, optimizer_kwargs)
        quantized = optimizer_type.lower() in QUANTIZED_OPTIMIZER_NAMES
        base_weight_decay = optimizer_kwargs.get(
            "weight_decay", _DEFAULT_WEIGHT_DECAY_BY_OPTIMIZER.get(optimizer_type.lower(), 0.0)
        )

        self.rank_local_checkpoint = quantized
        # Opt-in, once per run: read here, not on every step.
        self._state_report_pending = bool(os.environ.get("COSMOS_OPTIMIZER_STATE_REPORT"))
        if self.rank_local_checkpoint:
            self.optimizers.append(
                _build_quantized_optimizer(
                    model, params_with_metadata, optimizer_type, optimizer_kwargs, base_weight_decay
                )
            )
        elif optimizer_type.lower() in _AUX_ADAMW_OPTIMIZERS:
            # Muon / Dion2 categorize parameters into an orthogonalized-matrix group
            # and an auxiliary AdamW group internally, and run their own collective
            # communication across the FULL device mesh. They must therefore be a
            # single optimizer instance over all selected params (no per-mesh split).
            #
            # The factory's param grouping is preserved: ``_build_optimizer_internal``
            # still produces the same (lr, weight_decay) param groups (from
            # ``lr_multipliers`` / ``disable_weight_decay_for_1d_params``), and
            # Muon/Dion2 read lr/weight_decay per group — degenerating to a single
            # global lr/wd when there is only one group (the reference behavior).
            # The selector forwards orthogonalize_skip_patterns only to Muon/Dion2
            # for the AdamW-vs-orthogonalize decision in categorize_params.
            optimizer = _build_optimizer_internal(params_with_metadata, optimizer_type, **optimizer_kwargs)
            # Categorize against the trainable network only, mirroring
            # ``_build_params_with_metadata`` which optimizes the ``net`` subtree
            # and skips ``net_ema``.
            optimizer.categorize_params(model.net)
            self.optimizers.append(optimizer)
        else:
            # Sub-group by device mesh so fused optimizers operate on same-mesh params.
            mesh_groups: dict[str, list[tuple[nn.Parameter, ParamMetadata]]] = collections.defaultdict(list)
            for param, metadata in params_with_metadata:
                if hasattr(param, "device_mesh"):
                    # ``mesh_dim_names`` is ``tuple[str, ...] | None`` on DeviceMesh —
                    # fall back to ``default`` when names weren't assigned.
                    names = param.device_mesh.mesh_dim_names
                    mesh_key = "-".join(names) if names else "default"
                else:
                    mesh_key = "default"
                mesh_groups[mesh_key].append((param, metadata))

            # Create one optimizer per mesh, each with per-LR,weight-decay param groups.
            for mesh_key, mesh_params in mesh_groups.items():
                log.info(f"Building optimizer for mesh '{mesh_key}'")
                optimizer = _build_optimizer_internal(
                    mesh_params,
                    optimizer_type,
                    **optimizer_kwargs,
                )
                self.optimizers.append(optimizer)

        self._configured_weight_decay_by_param_id: dict[int, float] = {
            id(param): float(param_group["weight_decay"])
            for optimizer in self.optimizers
            for param_group in optimizer.param_groups
            for param in param_group["params"]
        }
        self._configured_eps_by_param_id: dict[int, float] = {
            id(param): float(param_group["eps"])
            for optimizer in self.optimizers
            for param_group in optimizer.param_groups
            if "eps" in param_group
            for param in param_group["params"]
        }
        log.info(f"Created {len(self.optimizers)} optimizers")

    @classmethod
    def from_optimizers(cls, model: nn.Module, optimizers: list[torch.optim.Optimizer]) -> "OptimizersContainer":
        """Preserve caller-defined parameter groups while using framework DCP state handling."""
        from cosmos_framework.utils.quantized_optimizer_names import refuse_rank_local_optimizer

        for optimizer in optimizers:
            refuse_rank_local_optimizer(optimizer, "OptimizersContainer.from_optimizers", "use build_optimizer")
        if not optimizers:
            raise ValueError("At least one optimizer is required")
        model_parameters = {id(parameter) for parameter in model.parameters()}
        parameters = [parameter for opt in optimizers for group in opt.param_groups for parameter in group["params"]]
        if len({id(parameter) for parameter in parameters}) != len(parameters):
            raise ValueError("Optimizers must not share parameters")
        if any(id(parameter) not in model_parameters for parameter in parameters):
            raise ValueError("Optimizer parameters must belong to the supplied model")
        container = cls.__new__(cls)
        container.model = model
        container.optimizers = optimizers
        container.rank_local_checkpoint = False
        container._state_report_pending = bool(os.environ.get("COSMOS_OPTIMIZER_STATE_REPORT"))
        container._configured_weight_decay_by_param_id = {
            id(parameter): group.get("weight_decay", 0.0)
            for opt in optimizers
            for group in opt.param_groups
            for parameter in group["params"]
        }
        container._configured_eps_by_param_id = {
            id(parameter): float(group["eps"])
            for opt in optimizers
            for group in opt.param_groups
            for parameter in group["params"]
            if "eps" in group
        }
        return container

    def __iter__(self) -> Iterator[torch.optim.Optimizer]:
        return iter(self.optimizers)

    def __len__(self) -> int:
        return len(self.optimizers)

    def step(self) -> None:

        # inner optimizers, and training here is bf16 with the scaler disabled
        # (``grad_scaler_args={"enabled": False}``), so step() always runs unscaled.
        # MuonWithAuxAdamW / Dion2WithAuxAdamW are intentionally bf16-only (their
        # AMP grad-scaler support was removed to keep the Newton-Schulz path simple);
        # only FusedAdam still carries a scaler hook. Enabling fp16 + dynamic loss
        # scaling end-to-end would require re-adding scaler passthrough here and in
        # the Muon/Dion2 step paths, which is deliberately not supported.
        for optimizer in self.optimizers:
            optimizer.step()
        if getattr(self, "_state_report_pending", False):
            # Opt-in, once: initialized optimizer-owned bytes per rank for memory accounting.
            self._state_report_pending = False
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            log.info(
                f"optimizer_state_report rank={rank} {json.dumps(self.state_report(), default=str)}", rank0_only=False
            )

    def zero_grad(self, set_to_none: bool = True) -> None:
        # Default matches ``torch.optim.Optimizer.zero_grad`` (set_to_none=True
        # since PyTorch 1.7); zero-in-place is strictly slower and uses extra
        # memory, so callers must opt-in explicitly.
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def _initialize_checkpoint_state(self) -> None:
        for optimizer in self.optimizers:
            initialize = getattr(optimizer, "initialize_state_for_checkpoint", None)
            if callable(initialize):
                initialize()

    def state_report(self) -> dict[str, Any]:
        """Initialized optimizer-owned tensor bytes on this rank (moments, scales, masters)."""
        if self.rank_local_checkpoint:
            # Byte and element counters plus the backend's scalar identity fields; the per-group and
            # per-parameter layouts (master identity, groups, topology) stay out of the log line.
            report = self.optimizers[0].state_report()
            reduced = {k: v for k, v in report.items() if k not in ("master_identity", "backend", "exceptions")}
            reduced["exceptions"] = dict(report.get("exceptions", {}))
            reduced["backend"] = {
                k: list(v) if isinstance(v, list) else v
                for k, v in report.get("backend", {}).items()
                if k not in ("groups", "topology")
            }
            return reduced
        moment = metadata = master = 0
        seen: set[int] = set()
        for optimizer in self.optimizers:
            for state in optimizer.state.values():
                for key, value in state.items():
                    if not isinstance(value, torch.Tensor):
                        continue
                    # Dedup on the local shard: a DTensor wrapper has no storage of its own.
                    local = value.to_local() if hasattr(value, "to_local") else value
                    if local.data_ptr() in seen:
                        continue
                    seen.add(local.data_ptr())
                    size = local.numel() * local.element_size()
                    if key in ("exp_avg", "exp_avg_sq"):
                        moment += size
                    else:
                        metadata += size
            for group in getattr(optimizer, "param_groups_master", None) or []:
                for value in group["params"]:
                    if value is None:  # FusedAdam keeps None where no master is needed
                        continue
                    local = value.to_local() if hasattr(value, "to_local") else value
                    master += local.numel() * local.element_size()
        return {"moment_bytes": moment, "metadata_bytes": metadata, "master_bytes": master}

    def checkpoint_load_template(self, metadata: Any) -> dict[str, Any] | None:
        """Allocation-only DCP load target for this rank's rank-local payload, from the checkpoint's
        DCP ``Metadata``; None when the checkpoint holds no such payload (e.g. a legacy optimizer)."""
        from cosmos_framework.posttrain.checkpoint.master_optimizer import load_template, tensor_shapes

        return load_template(self.optimizers[0], tensor_shapes(metadata))

    def state_dict(self) -> dict[str, Any]:
        if self.rank_local_checkpoint:
            # Opaque per-rank payload (masters, uint8 moments, block scales, counters).
            # DCP writes each unique rank key once and never reshards it as a parameter.
            # Its size is the live state's, so a load target must come from the checkpoint
            # (``checkpoint_load_template``), not from this method: the DCP checkpointers do that,
            # and the checkpointers that cannot refuse rank-local optimizers at startup.
            from cosmos_framework.posttrain.checkpoint.master_optimizer import optimizer_payload
            from cosmos_framework.posttrain.utils.dist import run_rank_converged

            # Its state_dict() syncs scheduler-owned groups, and may refuse on one rank (masters that
            # disagree with a model changed under its moments): converge before DCP's save collectives.
            return run_rank_converged(
                lambda: optimizer_payload(self.optimizers[0]), "quantized optimizer checkpoint snapshot"
            )
        self._initialize_checkpoint_state()
        return get_optimizer_state_dict(
            model=self.model,
            optimizers=self.optimizers,
            options=StateDictOptions(flatten_optimizer_state_dict=True),
        )

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self.rank_local_checkpoint:
            # Strict: saved masters must equal the restored model shards (the model loads first).
            self._restore_rank_local(state_dict, strict=True)
            return
        self._initialize_checkpoint_state()
        set_optimizer_state_dict(
            model=self.model,
            optimizers=self.optimizers,
            optim_state_dict=state_dict,
            options=StateDictOptions(flatten_optimizer_state_dict=True),
        )
        for optimizer in self.optimizers:
            for param_group in optimizer.param_groups:
                configured_values = {
                    self._configured_weight_decay_by_param_id[id(param)] for param in param_group["params"]
                }
                if len(configured_values) != 1:
                    raise ValueError(
                        "Checkpoint loading merged parameters with different configured weight decays into "
                        f"one optimizer group: {sorted(configured_values)}."
                    )
                param_group["weight_decay"] = configured_values.pop()

                configured_eps_values = {
                    self._configured_eps_by_param_id[id(param)]
                    for param in param_group["params"]
                    if id(param) in self._configured_eps_by_param_id
                }
                if len(configured_eps_values) > 1:
                    raise ValueError(
                        "Checkpoint loading merged parameters with different configured epsilons into "
                        f"one optimizer group: {sorted(configured_eps_values)}."
                    )
                if configured_eps_values:
                    param_group["eps"] = configured_eps_values.pop()

    def _restore_rank_local(self, state_dict: dict[str, Any], *, strict: bool) -> bool:
        """Validate on every rank before mutation, commit, and roll back if any rank fails.

        The model component is restored before the optimizer (DCP key order), so saved masters
        must equal the restored local model shards exactly (``strict``); otherwise a difference
        on any rank returns False on every rank without loading. Same-topology resume only.
        """
        from cosmos_framework.posttrain.checkpoint.master_optimizer import restore_into_live_model

        return restore_into_live_model(self.optimizers[0], state_dict, "quantized optimizer restore", strict=strict)

    def load_rank_local_checkpoint(
        self, storage_reader: Any, *, path: str, strict_resume: bool, keys_to_skip_loading: list[str]
    ) -> None:
        """The DCP checkpointer's load of this rank's payload, after the model component.

        Every rank takes the same branch before the load's collectives: the decisions come from
        the config, the global DCP metadata, or a rank-converged comparison.

        - A ``keys_to_skip_loading`` pattern naming a trained parameter: start fresh.
        - No payload (e.g. another optimizer wrote it), or one written by another world size:
          raise under ``strict_resume``, else start fresh.
        - A payload of another structure (changed parameter grouping or eight-bit options), or saved
          masters that differ from the loaded model (e.g. a lenient partial model load that kept
          initial values): raise under ``strict_resume``, else start fresh.

        Fresh means no moments and FP32 masters re-seeded from the loaded model; it is logged.
        """
        import torch.distributed.checkpoint as dcp

        from cosmos_framework.checkpoint.safe_dcp import SafeLoadPlanner
        from cosmos_framework.posttrain.checkpoint.master_optimizer import TopologyMismatchError

        optimizer = self.optimizers[0]
        fresh = None
        skipped = rank_local_skip_matches(keys_to_skip_loading, optimizer.names)
        if skipped:
            fresh = f"keys_to_skip_loading={skipped}"
        else:
            try:
                template = self.checkpoint_load_template(storage_reader.read_metadata())
            except TopologyMismatchError as error:
                if strict_resume:
                    raise
                fresh = f"strict_resume=False: {error}"
            else:
                if template is None:
                    if strict_resume:
                        raise ValueError(
                            f"{path} has no rank-local quantized optimizer state (e.g. it was written by another "
                            "optimizer). Set checkpoint.strict_resume=False to start this optimizer fresh from the "
                            "loaded model."
                        )
                    fresh = "strict_resume=False: no rank-local optimizer state"
                else:
                    log.info("- Loading the rank-local optimizer...")
                    # Each rank reads only its own key; the payload bytes are decoded with weights_only=True.
                    dcp.load(
                        template,
                        storage_reader=storage_reader,
                        planner=SafeLoadPlanner(allow_partial_load=False),
                        no_dist=True,
                    )
                    if self._restore_rank_local(template, strict=strict_resume):
                        return
                    fresh = (
                        "strict_resume=False: the saved state does not match this optimizer's structure "
                        "(e.g. changed parameter grouping or eight-bit options) or the loaded model "
                        "(e.g. a partial model load)"
                    )
        log.warning(
            f"- Not loading the rank-local optimizer ({fresh}): fresh moments, FP32 masters re-seeded from the "
            "loaded model."
        )
        optimizer.reset_state()


def build_optimizer(
    model: nn.Module,
    optimizer_type: str,
    **optimizer_kwargs: Any,
) -> "OptimizersContainer":
    """Build an :class:`OptimizersContainer` for a model.

    Returns the container — NOT a raw ``torch.optim.Optimizer`` — because the
    underlying implementation creates one optimizer per device mesh.  Callers
    that need PyTorch ``param_groups`` must iterate ``container.optimizers``.

    Before instantiation, every kwarg is normalized via
    :func:`_convert_omegaconf_to_python` so that OmegaConf containers
    (``ListConfig`` / ``DictConfig``) become plain Python types — PyTorch's
    checkpoint utilities ``_copy_state_dict`` does not handle OmegaConf types.

    Args:
        model: The model to build an optimizer for.  Trainable-parameter
            selection happens inside the container; parameters not matched by
            ``keys_to_select`` (when non-empty) are frozen as a side effect.
        optimizer_type: Optimizer kind string accepted by :func:`_optimizer_cls`
            (``"adam"``, ``"adamw"``, or ``"fusedadam"``).
        **optimizer_kwargs: Forwarded to :class:`OptimizersContainer`, which
            intercepts a few container-level kwargs and forwards the rest to
            the underlying ``torch.optim`` constructor.  Container-level kwargs:

            - ``fused`` (required, truthy): Use the fused CUDA kernel.  Eager
              optimizers are intentionally not supported.
            - ``lr`` (required): Base learning rate.  Each param group's
              effective LR is ``lr * matched_multiplier``.
            - ``keys_to_select`` (optional, default ``[]``): Substrings used to
              allowlist parameter names; empty list = train everything.
            - ``lr_multipliers`` (optional, default ``{}``): Ordered dict
              mapping parameter-name substrings to LR multipliers.  E.g.
              ``{"sound2llm": 5.0, "llm2sound": 5.0}`` gives those params 5x
              the base LR.  First match wins; unmatched selected params use
              multiplier ``1.0``.
            - ``disable_weight_decay_for_1d_params`` (optional, default
              ``False``): If true, one-dimensional parameters such as norm
              weights and biases get ``weight_decay=0.0`` in their param group
              regardless of the optimizer-wide ``weight_decay``.
            - ``weight_decay_multipliers_for_1d_params`` (optional, default
              ``{}``): Regex-to-multiplier mapping applied only to 1-D
              parameters. Matching parameters use
              ``weight_decay * multiplier``.

    Returns:
        An :class:`OptimizersContainer` wrapping one ``torch.optim.Optimizer``
        per device mesh discovered on the model's parameters.
    """
    # Convert OmegaConf types to plain Python types to avoid issues with checkpoint saving.
    # PyTorch's _copy_state_dict doesn't handle OmegaConf types like ListConfig.
    optimizer_kwargs = {k: _convert_omegaconf_to_python(v) for k, v in optimizer_kwargs.items()}
    return OptimizersContainer(model, optimizer_type, **optimizer_kwargs)


def _partition_adamh_params(
    net: nn.Module,
    params_with_metadata: list[tuple[nn.Parameter, ParamMetadata]],
    patterns: list[re.Pattern[str]],
) -> tuple[list[tuple[nn.Parameter, ParamMetadata]], list[tuple[nn.Parameter, ParamMetadata]]]:
    """Resolve shared-parameter roles, then partition in the original metadata order."""
    selected_ids = {id(parameter) for parameter, _ in params_with_metadata}
    assignments: dict[int, tuple[bool, str]] = {}
    matched_patterns: set[int] = set()
    for name, parameter in net.named_parameters(remove_duplicate=False):
        parameter_id = id(parameter)
        if parameter_id not in selected_ids:
            continue
        matches = [index for index, pattern in enumerate(patterns) if pattern.search(name)]
        matched_patterns.update(matches)
        use_adamh = bool(matches)
        previous = assignments.get(parameter_id)
        if previous is not None and previous[0] != use_adamh:
            raise ValueError(f"Shared parameter has conflicting AdamH and Dion2/AdamW roles: {previous[1]!r}, {name!r}")
        assignments.setdefault(parameter_id, (use_adamh, name))

    unmatched = [pattern.pattern for index, pattern in enumerate(patterns) if index not in matched_patterns]
    if unmatched:
        raise ValueError(f"AdamH patterns did not match selected parameters: {unmatched}")

    adamh_metadata: list[tuple[nn.Parameter, ParamMetadata]] = []
    remaining_metadata: list[tuple[nn.Parameter, ParamMetadata]] = []
    for parameter, metadata in params_with_metadata:
        use_adamh, _ = assignments[id(parameter)]
        if use_adamh:
            adamh_metadata.append((parameter, ParamMetadata(lr=metadata.lr, weight_decay=0.0)))
        else:
            remaining_metadata.append((parameter, metadata))
    return adamh_metadata, remaining_metadata


def build_dion2withauxadamw_adamh_optimizer(
    model: nn.Module,
    *,
    adamh_patterns: tuple[str, ...] | list[str] | None,
    adamh_kwargs: dict[str, Any] | None,
    **optimizer_kwargs: Any,
) -> OptimizersContainer:
    """Assign explicit parameter roles to AdamH and the remainder to Dion2/AdamW.

    Patterns use ``re.search`` on names relative to ``model.net``. Every pattern
    must match a selected parameter, and shared parameters cannot have aliases
    on both sides of the assignment. Selection and per-parameter LR/WD follow
    ``build_optimizer``; selection is performed once because it can freeze params.

    AdamH uses the effective outer LR and zero weight decay. Its ``betas`` and
    ``eps`` inherit outer ``adam_betas`` and ``eps`` when provided. Each field
    can be overridden in ``adamh_kwargs``. Its ``hyperball_eps`` is independent.
    The remaining groups preserve their metadata and all existing Dion2 options.
    AdamH accepts dense two-dimensional FP32 parameters, either complete tensors
    or DTensors with placements (Shard(0),) or HSDP (Replicate(), Shard(0)).
    """
    if adamh_patterns is None or isinstance(adamh_patterns, str) or not adamh_patterns:
        raise ValueError("Set adamh_patterns to a nonempty sequence of parameter-name regexes")
    if adamh_kwargs is None:
        raise ValueError("Set adamh_kwargs explicitly; use {} to inherit the configured Adam betas and eps")
    adamh_patterns = tuple(_convert_omegaconf_to_python(adamh_patterns))
    adamh_kwargs = {k: _convert_omegaconf_to_python(v) for k, v in adamh_kwargs.items()}
    optimizer_kwargs = {k: _convert_omegaconf_to_python(v) for k, v in optimizer_kwargs.items()}
    if "adam_betas" in optimizer_kwargs:
        adamh_kwargs.setdefault("betas", optimizer_kwargs["adam_betas"])
    if "eps" in optimizer_kwargs:
        adamh_kwargs.setdefault("eps", optimizer_kwargs["eps"])
    if "lr" in adamh_kwargs:
        raise ValueError("Configure AdamH learning rates with outer lr/lr_multipliers, not adamh_kwargs.lr")
    if adamh_kwargs.get("weight_decay", 0.0) != 0.0:
        raise ValueError("AdamH only supports weight_decay=0")
    patterns = [re.compile(pattern) for pattern in adamh_patterns]
    params_with_metadata = _select_params_with_metadata(model, "Dion2WithAuxAdamW", optimizer_kwargs)
    adamh_metadata, remaining_metadata = _partition_adamh_params(model.net, params_with_metadata, patterns)
    if not remaining_metadata:
        raise ValueError("The mixed optimizer requires parameters outside adamh_patterns for Dion2/AdamW")

    adamh = AdamH(_build_param_groups(adamh_metadata), lr=optimizer_kwargs["lr"], **adamh_kwargs)
    dion = _build_optimizer_internal(remaining_metadata, "Dion2WithAuxAdamW", **optimizer_kwargs)
    dion.categorize_params(model.net)
    return OptimizersContainer.from_optimizers(model, [dion, adamh])


def _lr_scheduler_cls(
    lr_scheduler_type: str,
    **lr_scheduler_kwargs: Any,
) -> LambdaLinearScheduler | LambdaWarmUpCosineScheduler | WSDScheduler | WSFDScheduler | ConstantScheduler:
    """Instantiate a lambda-style scheduler whose ``.schedule(step)`` returns an LR multiplier.

    Both returned classes expose a ``schedule(step) -> float`` callable that
    :class:`LRSchedulersContainer` wraps with ``torch.optim.lr_scheduler.LambdaLR``
    to drive each optimizer's param-group LRs.  ``lr_scheduler_type`` matching is
    case-insensitive; valid values are ``"lambdalinear"`` (linear decay),
    ``"lambdacosine"`` (warmup + cosine decay), ``"wsd"``
    (warmup-stable-decay), ``"wsfd"`` (warmup-slow-decay-fast-decay), and
    ``"constant"`` (fixed multiplier for the entire run).
    Any other value raises ``NotImplementedError``.
    All remaining ``**lr_scheduler_kwargs`` are forwarded verbatim to the
    underlying scheduler constructor (e.g. ``warm_up_steps``, ``cycle_lengths``,
    ``total_steps``, ``decay_steps``, ``f_start``, ``f_max``,
    ``f_cooldown_start``, ``f_min``, ``verbosity_interval``).
    """
    if lr_scheduler_type.lower() == "lambdalinear":
        lr_scheduler = LambdaLinearScheduler(**lr_scheduler_kwargs)
    elif lr_scheduler_type.lower() == "lambdacosine":
        lr_scheduler = LambdaWarmUpCosineScheduler(**lr_scheduler_kwargs)
    elif lr_scheduler_type.lower() == "wsd":
        lr_scheduler = WSDScheduler(**lr_scheduler_kwargs)
    elif lr_scheduler_type.lower() == "wsfd":
        lr_scheduler = WSFDScheduler(**lr_scheduler_kwargs)
    elif lr_scheduler_type.lower() == "constant":
        lr_scheduler = ConstantScheduler(**lr_scheduler_kwargs)
    else:
        raise NotImplementedError(f"LR Scheduler {lr_scheduler_type} not found.")
    return lr_scheduler


class LRSchedulersContainer(Stateful):
    """Wraps one ``torch.optim.lr_scheduler.LambdaLR`` per inner optimizer.

    Mirrors the structure of :class:`OptimizersContainer`: one scheduler is
    created per element of an ``OptimizersContainer`` (i.e. one per device
    mesh), and ``step()`` / ``state_dict()`` / ``load_state_dict()`` fan out
    over them.  All schedulers share the same underlying lambda
    (``lr_scheduler.schedule``), so they advance in lock-step but multiply each
    of their optimizer's per-group ``base_lr`` values independently.

    Note:
        Subclasses must keep the ``step``, ``state_dict``, and
        ``load_state_dict`` signatures compatible with
        ``torch.optim.lr_scheduler.LRScheduler`` so that downstream training
        and checkpoint code can treat the container as a drop-in scheduler.

    Checkpoint format:
        ``LambdaLR.state_dict`` contains both scalar fields (``last_epoch``,
        ``_step_count``, ``verbose``, ``_get_lr_called_within_step`` — all
        identical across schedulers because they step in lock-step) and
        per-param-group lists (``base_lrs``, ``_last_lr``, ``lr_lambdas`` —
        whose length and values depend on the underlying optimizer's
        ``param_groups``).

        When ``len(self.schedulers) == 1`` (the common single-mesh case),
        :meth:`state_dict` returns scheduler-0's dict verbatim.  This matches
        the historical on-disk shape, so single-scheduler checkpoints written
        by earlier versions of this class continue to round-trip.

        When ``len(self.schedulers) > 1`` (heterogeneous mesh case), the
        per-scheduler list fields differ in length and content across
        schedulers.  :meth:`state_dict` augments scheduler-0's dict with a
        ``"schedulers"`` entry — a ``list[dict]`` of per-scheduler
        ``LambdaLR.state_dict`` values — so each scheduler's
        ``base_lrs`` / ``_last_lr`` / ``lr_lambdas`` are persisted and
        restored without corruption.

    Args:
        optimizers: The optimizer container to drive.  Each inner optimizer
            gets its own ``LambdaLR`` instance sharing the same schedule
            lambda.
    """

    schedulers: list[LRScheduler]

    def __init__(
        self,
        optimizers: OptimizersContainer,
        lr_scheduler_type: str,
        **lr_scheduler_kwargs: Any,
    ) -> None:
        if len(optimizers) == 0:
            raise ValueError("Must have at least one optimizer to create LRScheduler")
        lr_scheduler = _lr_scheduler_cls(lr_scheduler_type, **lr_scheduler_kwargs)

        self.schedulers = [LambdaLR(optimizer, lr_scheduler.schedule) for optimizer in optimizers]
        self._configured_base_lrs = [list(scheduler.base_lrs) for scheduler in self.schedulers]
        log.info(f"Created {len(self.schedulers)} schedulers")

    def __iter__(self) -> Iterator[LRScheduler]:
        return iter(self.schedulers)

    def __len__(self) -> int:
        return len(self.schedulers)

    def step(self) -> None:
        for scheduler in self.schedulers:
            scheduler.step()

    def state_dict(self) -> dict[str, Any]:
        # Single-scheduler: return the legacy shape verbatim so existing
        # on-disk checkpoints continue to round-trip with strict_resume=True.
        # Multi-scheduler: also persist per-scheduler state so heterogeneous
        # param-group structures (different base_lrs / _last_lr lengths) are
        # captured without corrupting one scheduler with another's data.
        state_dict = self.schedulers[0].state_dict()
        if len(self.schedulers) > 1:
            state_dict["schedulers"] = [scheduler.state_dict() for scheduler in self.schedulers]
        return state_dict

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # Inverse of ``state_dict``: presence of ``"schedulers"`` implies the
        # multi-scheduler shape and *exactly* matches ``len(self.schedulers)``;
        # absence implies the single-scheduler shape.  ``state_dict`` is always
        # produced by ``self.state_dict()`` on either the same or a compatible
        # container, so a mismatch is a real config drift, not a recoverable
        # path — raise with an actionable message.
        per_scheduler_states = state_dict.get("schedulers")
        if per_scheduler_states is None:
            if len(self.schedulers) != 1:
                raise ValueError(
                    f"LRSchedulersContainer.load_state_dict: checkpoint holds a single "
                    f"scheduler's state, but this container has {len(self.schedulers)}. "
                    "For same-job resume, use a checkpoint saved with a matching number of schedulers. "
                    "To start scheduler state fresh instead, create a new run with this checkpoint as "
                    "`checkpoint.load_path` and add `scheduler` to `checkpoint.keys_not_to_resume`."
                )
            self._load_scheduler_state(self.schedulers[0], state_dict, self._configured_base_lrs[0])
            return

        if len(per_scheduler_states) != len(self.schedulers):
            raise ValueError(
                f"LRSchedulersContainer.load_state_dict: checkpoint has state for "
                f"{len(per_scheduler_states)} schedulers, but this container has "
                f"{len(self.schedulers)}. For same-job resume, use a checkpoint saved with a matching "
                "number of schedulers. To start scheduler state fresh instead, create a new run with "
                "this checkpoint as `checkpoint.load_path` and add `scheduler` to "
                "`checkpoint.keys_not_to_resume`."
            )
        for scheduler, sub_state, configured_base_lrs in zip(
            self.schedulers, per_scheduler_states, self._configured_base_lrs
        ):
            self._load_scheduler_state(scheduler, sub_state, configured_base_lrs)

    def _load_scheduler_state(
        self,
        scheduler: LRScheduler,
        state_dict: dict[str, Any],
        configured_base_lrs: list[float],
    ) -> None:
        """Load scheduler progress while retaining current per-group LR configuration."""
        current_group_count = len(scheduler.optimizer.param_groups)
        if len(configured_base_lrs) != current_group_count:
            raise ValueError(
                f"Configured scheduler has {len(configured_base_lrs)} base LRs for "
                f"{current_group_count} optimizer parameter groups."
            )

        migrated_state = copy.deepcopy(state_dict)
        migrated_state["base_lrs"] = list(configured_base_lrs)
        migrated_state["lr_lambdas"] = scheduler.state_dict()["lr_lambdas"]
        last_epoch = int(migrated_state["last_epoch"])
        migrated_state["_last_lr"] = [
            base_lr * lr_lambda(last_epoch) for base_lr, lr_lambda in zip(configured_base_lrs, scheduler.lr_lambdas)
        ]
        scheduler.load_state_dict(migrated_state)
        for param_group, lr in zip(scheduler.optimizer.param_groups, migrated_state["_last_lr"]):
            param_group["lr"] = lr

    def get_last_lr(self) -> list[float | torch.Tensor]:
        # Concatenate the per-optimizer ``get_last_lr()`` lists.  Each
        # underlying scheduler reports one entry per param group, and
        # different optimizers (one per device mesh) may carry distinct
        # ``base_lr`` values via ``lr_multipliers``, so the full snapshot
        # requires aggregating across schedulers.
        return [lr for scheduler in self.schedulers for lr in scheduler.get_last_lr()]

    def get_lr(self) -> list[float | torch.Tensor]:
        # Same aggregation as ``get_last_lr``; see comment there.
        return [lr for scheduler in self.schedulers for lr in scheduler.get_lr()]


def build_lr_scheduler(
    optimizer: OptimizersContainer,
    lr_scheduler_type: str,
    **lr_scheduler_kwargs: Any,
) -> LRSchedulersContainer:
    """Create an :class:`LRSchedulersContainer` for the given optimizer container.

    Thin factory used by Hydra/LazyConfig scheduler registrations (see
    ``projects/cosmos3/cosmos3/configs/base/defaults/optimizer.py``).  At
    instantiation time, ``optimizer`` is supplied by the model's
    ``init_optimizer_scheduler`` hook via
    ``lazy_instantiate(scheduler_config, optimizer=optimizer)``.

    Note:
        Callers who need different scheduler behavior can subclass
        :class:`LRSchedulersContainer` and write their own factory; pointing
        the Hydra ``_target_`` at that factory swaps it in.

    Args:
        optimizer: The optimizer container the scheduler should drive.  One
            :class:`torch.optim.lr_scheduler.LambdaLR` will be built per
            element of this container.
        lr_scheduler_type: Scheduler kind accepted by :func:`_lr_scheduler_cls`
            — ``"lambdalinear"``, ``"lambdacosine"``, or ``"wsd"`` (case-insensitive).
        **lr_scheduler_kwargs: Forwarded verbatim to the underlying lambda
            scheduler constructor (e.g. ``warm_up_steps``, ``cycle_lengths``,
            ``f_start``, ``f_max``, ``f_min``, ``verbosity_interval``).

    Returns:
        An :class:`LRSchedulersContainer` wrapping one ``LambdaLR`` per inner
        optimizer.
    """
    return LRSchedulersContainer(optimizer, lr_scheduler_type, **lr_scheduler_kwargs)

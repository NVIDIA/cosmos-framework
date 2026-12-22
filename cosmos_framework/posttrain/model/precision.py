# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The forward-time half of `rl.mixed_precision_mode`: how the compute dtype reaches a forward.

"fsdp": nothing here -- `model/parallelize.py` attaches a `MixedPrecisionPolicy` whose parameter cast delivers
`ShardPlan.param_dtype`. "autocast": `torch.autocast(param_dtype)` around the forward with parameters left in the
storage dtype; the plan then carries `param_dtype=None` (`fsdp_param_dtype`), so the FSDP wrap casts neither
parameters nor forward inputs and a wrapped forward equals an unwrapped one at every world size. "fsdp_autocast":
both -- the wrap all-gathers `param_dtype` parameters and casts forward inputs, and the forward also runs under
`torch.autocast(param_dtype)`, so ops autocast keeps in fp32 (norms, softmax, losses) upcast their bf16 inputs.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING

import torch

from cosmos_framework.posttrain.config.rl import (
    AUTOCAST_PRECISION_MODES,
    PARAMETER_CAST_PRECISION_MODES,
    PRECISION_DTYPES,
    PRECISION_MODES,
)

if TYPE_CHECKING:
    from cosmos_framework.posttrain.config.build import Precision


def cast_floating_buffers(
    root: torch.nn.Module,
    dtype: torch.dtype,
    *,
    originals: list[tuple[torch.nn.Module, str, torch.Tensor]] | None = None,
) -> None:
    """Cast registered bindings like Module.to, leaving ordinary aliases untouched.

    A temporary caller supplies its restoration journal before conversion, so even
    a failed conversion can restore all earlier bindings. Permanent callers omit it.
    """
    for module in root.modules():
        for name, buffer in module.named_buffers(recurse=False, remove_duplicate=False):
            if buffer.is_floating_point() and buffer.dtype != dtype:
                if originals is not None:
                    originals.append((module, name, buffer))
                module._buffers[name] = buffer.to(dtype)


def _known(mode: str) -> str:
    if mode not in PRECISION_MODES:
        raise ValueError(f"unknown mixed precision mode {mode!r}; expected one of {PRECISION_MODES}")
    return mode


def compute_context(mode: str, dtype: torch.dtype, device_type: str = "cuda") -> AbstractContextManager:
    """Return the context a forward runs under. Build it once and re-enter it every forward."""
    return torch.autocast(device_type, dtype=dtype) if _known(mode) in AUTOCAST_PRECISION_MODES else nullcontext()


def fsdp_param_dtype(mode: str, compute_dtype: torch.dtype) -> torch.dtype | None:
    """What `ShardPlan.param_dtype` carries: the compute dtype the FSDP2 parameter cast delivers in modes "fsdp" and
    "fsdp_autocast", or `None` in mode "autocast", where the context above owns the compute dtype and the wrap must
    stay out of the way. `None` is FSDP2's documented "no cast", and it also disarms
    `MixedPrecisionPolicy.cast_forward_inputs`, which otherwise casts every wrapped module's floating inputs to
    `param_dtype`; carrying the storage dtype instead would make a wrapped block see fp32 where the unwrapped one
    sees bf16."""
    return compute_dtype if _known(mode) in PARAMETER_CAST_PRECISION_MODES else None


def framework_parallelism_precision(precision: Precision) -> dict[str, str]:
    """Translate a resolved posttrain `Precision` into the framework's three precision knobs.

    The framework spells the same arrangement as the model config's `precision` (compute dtype,
    `MixedPrecisionPolicy.param_dtype`) plus `ParallelismConfig.fsdp_master_dtype` (storage) and
    `fsdp_reduce_dtype` (grad reduce-scatter). Its DEFAULTS differ from posttrain's resolution
    (`config/build.py::resolve_precision`): the framework stores fp32 masters and reduces in the master
    dtype, posttrain stores in the compute dtype and reduces in fp32. Every returned value is therefore
    explicit, so a consumer that applies these knobs never inherits a framework default posttrain did not
    resolve. Both sides spell dtypes by the same `torch` attribute names ("bfloat16"/"float16"/"float32";
    the framework parses them through `PRECISION_TO_TORCH_DTYPE`), so no renaming is needed. Not wired
    into any call path: this is the one place the two rule sets meet, so they cannot drift unnoticed.

    Raises:
        ValueError: the mode is an autocast one. The framework has no autocast mode -- its policy is the
            parameter cast only -- so there posttrain's `Precision` stays authoritative and nothing is
            translated. Also for a model-owned preset (`None` dtypes) or an unknown dtype name: neither
            has one framework knob value.
    """
    if _known(precision.mode) in AUTOCAST_PRECISION_MODES:
        raise ValueError(
            f"mixed_precision_mode={precision.mode!r} has no framework counterpart (the framework's precision "
            "is the FSDP2 parameter cast only, no autocast mode); posttrain's Precision stays authoritative"
        )
    # (framework knob, posttrain field): compute, storage, grad reduce.
    pairs = (("precision", "param"), ("fsdp_master_dtype", "master"), ("fsdp_reduce_dtype", "reduce"))
    knobs: dict[str, str] = {}
    for knob, field in pairs:
        name = getattr(precision, field)
        if name not in PRECISION_DTYPES:
            raise ValueError(
                f"Precision.{field}={name!r} has no framework {knob!r} value; need one explicit name from {PRECISION_DTYPES}"
            )
        knobs[knob] = str(name)
    return knobs

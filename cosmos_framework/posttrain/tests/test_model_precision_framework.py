# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""L0/CPU tests for `model/precision.py::framework_parallelism_precision`.

Pins the translation from a resolved posttrain `Precision` to the framework's explicit knobs
(`precision`, `fsdp_master_dtype`, `fsdp_reduce_dtype`). The load-bearing cases are the posttrain
DEFAULTS, where the two rule sets disagree on what "unset" means (posttrain: master == compute, reduce
fp32; framework: master fp32, reduce follows master), so every knob must come out explicit.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.distributed.fsdp import MixedPrecisionPolicy

from cosmos_framework.configs.base.defaults.parallelism import (
    PRECISION_TO_TORCH_DTYPE,
    ParallelismConfig,
)
from cosmos_framework.posttrain.config.build import Precision, resolve_precision
from cosmos_framework.posttrain.config.model import HFModelConfig
from cosmos_framework.posttrain.config.rl import AUTOCAST_PRECISION_MODES, GRPOConfig
from cosmos_framework.posttrain.model.precision import framework_parallelism_precision

_FRAMEWORK_KNOBS = ("precision", "fsdp_master_dtype", "fsdp_reduce_dtype")


def _resolved(rl: GRPOConfig | None = None, model_hf: HFModelConfig | None = None) -> Precision:
    """Resolve through the real chain from the minimal root stand-in `resolve_precision` reads."""
    return resolve_precision(SimpleNamespace(rl=rl or GRPOConfig(), model_hf=model_hf or HFModelConfig()))


_CASES = [
    # (case id, rl config, model_hf config, expected framework knobs). Ids double as CI manifest node-id suffixes.
    (
        "posttrain_defaults",
        GRPOConfig(),
        HFModelConfig(),
        {"precision": "bfloat16", "fsdp_master_dtype": "bfloat16", "fsdp_reduce_dtype": "float32"},
    ),
    (
        "explicit_fp32_master",
        GRPOConfig(master_dtype="float32", param_dtype="bfloat16"),
        HFModelConfig(),
        {"precision": "bfloat16", "fsdp_master_dtype": "float32", "fsdp_reduce_dtype": "float32"},
    ),
    (
        "explicit_bf16_reduce",
        GRPOConfig(master_dtype="float32", param_dtype="bfloat16", reduce_dtype="bfloat16"),
        HFModelConfig(),
        {"precision": "bfloat16", "fsdp_master_dtype": "float32", "fsdp_reduce_dtype": "bfloat16"},
    ),
    (
        "model_hf_fallbacks",
        GRPOConfig(),
        HFModelConfig(dtype="float32", fsdp_reduce_dtype="bfloat16"),
        {"precision": "float32", "fsdp_master_dtype": "float32", "fsdp_reduce_dtype": "bfloat16"},
    ),
]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("rl", "model_hf", "expected"), [c[1:] for c in _CASES], ids=[c[0] for c in _CASES])
def test_translation_is_explicit_and_matches_posttrain_resolution(rl, model_hf, expected):
    """Every knob is present and spelled with the framework's own dtype names; none is left to a default."""
    knobs = framework_parallelism_precision(_resolved(rl, model_hf))
    assert knobs == expected
    assert tuple(knobs) == _FRAMEWORK_KNOBS
    assert set(knobs.values()) <= set(PRECISION_TO_TORCH_DTYPE)


@pytest.mark.L0
@pytest.mark.CPU
def test_posttrain_defaults_differ_from_framework_defaults_so_explicit_values_matter():
    """The framework's unset master is fp32 and its unset reduce follows master; posttrain's defaults are
    neither. If this ever stops holding the explicit-value requirement becomes moot, so it is asserted."""
    framework_defaults = ParallelismConfig()
    knobs = framework_parallelism_precision(_resolved())
    assert framework_defaults.fsdp_master_dtype == "float32" != knobs["fsdp_master_dtype"]
    assert framework_defaults.fsdp_reduce_dtype is None
    assert knobs["fsdp_reduce_dtype"] != knobs["fsdp_master_dtype"]  # "follow master" would be wrong here


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mode", sorted(AUTOCAST_PRECISION_MODES))
def test_autocast_modes_have_no_framework_counterpart(mode):
    with pytest.raises(ValueError, match="no framework counterpart"):
        framework_parallelism_precision(_resolved(GRPOConfig(mixed_precision_mode=mode)))


@pytest.mark.L0
@pytest.mark.CPU
def test_model_owned_none_dtypes_are_refused():
    """A native preset's `None` dtypes mean "per-module, model-declared"; there is no single knob value."""
    with pytest.raises(ValueError, match=r"Precision\.(param|master|reduce)=None has no framework"):
        framework_parallelism_precision(Precision(master=None, param=None, reduce=None, transfer=None))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("rl", "model_hf", "expected"), [c[1:] for c in _CASES], ids=[c[0] for c in _CASES])
def test_framework_policy_built_from_knobs_equals_posttrain_torch_dtypes(rl, model_hf, expected):
    """Round trip through the framework's parser: `PRECISION_TO_TORCH_DTYPE[knob]` into the
    `MixedPrecisionPolicy(param_dtype, reduce_dtype)` that `shard_blocks_then_root` installs must equal the
    torch dtypes posttrain's own build resolves (`getattr(torch, name)`, as `model/hf.py` does)."""
    precision = _resolved(rl, model_hf)
    knobs = framework_parallelism_precision(precision)
    policy = MixedPrecisionPolicy(
        param_dtype=PRECISION_TO_TORCH_DTYPE[knobs["precision"]],
        reduce_dtype=PRECISION_TO_TORCH_DTYPE[knobs["fsdp_reduce_dtype"]],
    )
    assert policy.param_dtype == getattr(torch, precision.param)
    assert policy.reduce_dtype == getattr(torch, precision.reduce)
    assert PRECISION_TO_TORCH_DTYPE[knobs["fsdp_master_dtype"]] == getattr(torch, precision.master)

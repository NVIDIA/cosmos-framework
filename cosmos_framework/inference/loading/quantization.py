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

"""Install published ModelOpt FP8 bytes and scales on the canonical FP8 linear; nothing is requantized."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot, modelopt_fp8_scales
from cosmos_framework.runtime.manifests.mot_hf import build_modelopt_fp8_linear

if TYPE_CHECKING:
    from torchao.float8.inference import Float8MMConfig
    from torchao.quantization.quantize_.workflows import QuantizeTensorToFloat8Kwargs


def _static_fp8_runtime() -> tuple[type[torch.Tensor], Float8MMConfig, QuantizeTensorToFloat8Kwargs]:
    from torchao.float8.inference import Float8MMConfig
    from torchao.prototype.quantization.float8_static_quant.prototype_float8_tensor import PrototypeFloat8Tensor
    from torchao.quantization import PerTensor
    from torchao.quantization.quantize_.workflows import QuantizeTensorToFloat8Kwargs

    mm_config = Float8MMConfig(use_fast_accum=True)
    activation = QuantizeTensorToFloat8Kwargs(
        float8_dtype=torch.float8_e4m3fn, granularity=PerTensor(), mm_config=mm_config
    )
    return PrototypeFloat8Tensor, mm_config, activation


def prepare_published_quantization(
    model: nn.Module, snapshot: DiffusersSnapshot, *, dp_shard_size: int = 1
) -> tuple[str, ...]:
    """Register the calibrated FP8 tensor subclasses on the meta model before FSDP wrapping and loading."""
    if not snapshot.is_modelopt_fp8:
        return ()
    if type(dp_shard_size) is not int or dp_shard_size < 1:
        raise ValueError("dp_shard_size must be a positive integer.")
    _, mm_config, activation = _static_fp8_runtime()
    from cosmos_framework.inference.loading.float8_tensor import PublishedFloat8Tensor

    scales = modelopt_fp8_scales(model, snapshot)
    targets = tuple(sorted(name.removesuffix(".weight") for name in scales))
    for name in targets:
        module = model.get_submodule(name)
        if not module.weight.is_meta or type(module.weight) is not nn.Parameter:
            raise ValueError(f"Prepare ModelOpt FP8 on plain meta parameters before materialization: {name}")
        if module.weight.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"ModelOpt FP8 requires BF16 or FP16 compute dtype: {name}")
    for name in targets:
        module = model.get_submodule(name)
        replacement = build_modelopt_fp8_linear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            device="meta",
            dtype=module.weight.dtype,
        )
        replacement._modelopt_high_precision_dtype = module.weight.dtype
        replacement._mixed_precision_path = "generation" if "_moe_gen" in name else "reasoner"
        replacement.weight = nn.Parameter(
            PublishedFloat8Tensor(
                torch.empty_like(module.weight, dtype=torch.float8_e4m3fn),
                torch.empty(1, 1, device="meta", dtype=torch.float32),
                act_quant_scale=torch.empty(1, 1, device="meta", dtype=torch.float32),
                block_size=list(module.weight.shape),
                mm_config=mm_config,
                act_quant_kwargs=activation,
                dtype=module.weight.dtype,
            ),
            requires_grad=False,
        )
        replacement.bias = module.bias
        replacement.train(module.training)
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, replacement)
    model._modelopt_fp8_targets = targets
    return targets


def finalize_published_quantization(model: nn.Module, snapshot: DiffusersSnapshot) -> tuple[str, ...]:
    """Check that every prepared FP8 weight was loaded, without replacing the registered parameters."""
    if not snapshot.is_modelopt_fp8:
        return ()
    from torch.distributed.tensor import DTensor

    from cosmos_framework.inference.loading.float8_tensor import PublishedFloat8Tensor

    targets = model._modelopt_fp8_targets
    for name in targets:
        module = model.get_submodule(name)
        local = module.weight.to_local() if isinstance(module.weight, DTensor) else module.weight
        if (
            not isinstance(local, PublishedFloat8Tensor)
            or local.is_meta
            or local.qdata.dtype != torch.float8_e4m3fn
            or not getattr(module, "_modelopt_weight_loaded", False)
        ):
            raise ValueError(f"Load every ModelOpt FP8 weight before finalizing: {name}")
    return targets

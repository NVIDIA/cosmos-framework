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

"""Inference-only FSDP transport for TorchAO's published per-tensor FP8 weights."""

from __future__ import annotations

from typing import Any

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torchao.prototype.quantization.float8_static_quant.prototype_float8_tensor import PrototypeFloat8Tensor
from torchao.utils import return_and_correct_aliasing


class PublishedFloat8Tensor(PrototypeFloat8Tensor):
    """Keep calibrated scalar scales local while FSDP gathers only E4M3 bytes."""

    def __new__(
        cls: type[PublishedFloat8Tensor], qdata: torch.Tensor, scale: torch.Tensor, *args: Any, **kwargs: Any
    ) -> PublishedFloat8Tensor:
        with torch.inference_mode(False):
            return super().__new__(cls, qdata, scale, *args, **kwargs)

    def fsdp_pre_all_gather(
        self,
        mesh: DeviceMesh,
        outer_size: torch.Size,
        outer_stride: tuple[int, ...],
        module: torch.nn.Module,
        mp_policy: MixedPrecisionPolicy,
    ) -> tuple[tuple[torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.dtype]]:
        qdata = self.qdata
        if qdata.ndim != len(outer_size) or tuple(qdata.shape[1:]) != tuple(outer_size[1:]):
            raise ValueError("Published FP8 FSDP requires dimension-zero weight sharding.")
        rows = (outer_size[0] + mesh.size() - 1) // mesh.size()
        if qdata.shape[0] > rows:
            raise ValueError("Published FP8 local weight exceeds its FSDP shard size.")
        if qdata.shape[0] != rows:
            padded = qdata.new_zeros((rows, *qdata.shape[1:]))
            padded[: qdata.shape[0]].copy_(qdata)
            qdata = padded
        return (qdata,), (self.scale, self.act_quant_scale, self.dtype)

    def fsdp_post_all_gather(
        self,
        all_gather_outputs: tuple[torch.Tensor, ...],
        metadata: tuple[torch.Tensor, torch.Tensor, torch.dtype],
        param_dtype: torch.dtype | None,
        *,
        out: PublishedFloat8Tensor | None = None,
    ) -> tuple[PublishedFloat8Tensor, tuple[torch.Tensor]] | None:
        (qdata,) = all_gather_outputs
        scale, activation_scale, dtype = metadata
        if out is not None:
            if out.qdata.data_ptr() != qdata.data_ptr():
                out.qdata.copy_(qdata.as_strided(out.qdata.shape, out.qdata.stride()))
            out.scale.copy_(scale)
            out.act_quant_scale.copy_(activation_scale)
            return None
        gathered = _rewrap(self, qdata, scale=scale, activation_scale=activation_scale, dtype=param_dtype or dtype)
        return gathered, (qdata,)


def _rewrap(
    source: PublishedFloat8Tensor,
    qdata: torch.Tensor,
    *,
    scale: torch.Tensor | None = None,
    activation_scale: torch.Tensor | None = None,
    dtype: torch.dtype | None = None,
) -> PublishedFloat8Tensor:
    if source.scale.numel() != 1 or source.act_quant_scale is None or source.act_quant_scale.numel() != 1:
        raise ValueError("Published FP8 transport requires scalar weight and activation scales.")
    return PublishedFloat8Tensor(
        qdata,
        source.scale if scale is None else scale,
        act_quant_scale=source.act_quant_scale if activation_scale is None else activation_scale,
        output_act_quant_scale=source.output_act_quant_scale,
        block_size=list(qdata.shape),
        mm_config=source.mm_config,
        act_quant_kwargs=source.act_quant_kwargs,
        kernel_preference=source.kernel_preference,
        dtype=source.dtype if dtype is None else dtype,
        output_act_quant_kwargs=source.output_act_quant_kwargs,
    )


_aten = torch.ops.aten
_implements = PublishedFloat8Tensor.implements


@_implements([_aten.view.default, _aten._unsafe_view.default, _aten.reshape.default])
def _view(func: Any, types: tuple[type, ...], args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
    source, size = args[:2]
    qdata = func(source.qdata, size, **kwargs)
    return return_and_correct_aliasing(func, args, kwargs, _rewrap(source, qdata))


@_implements(_aten.split.Tensor)
def _split(func: Any, types: tuple[type, ...], args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[torch.Tensor]:
    source = args[0]
    return [_rewrap(source, part) for part in func(source.qdata, *args[1:], **kwargs)]


@_implements(_aten.slice.Tensor)
def _slice(func: Any, types: tuple[type, ...], args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
    source = args[0]
    qdata = func(source.qdata, *args[1:], **kwargs)
    return return_and_correct_aliasing(func, args, kwargs, _rewrap(source, qdata))


@_implements(_aten.as_strided.default)
def _as_strided(func: Any, types: tuple[type, ...], args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
    source = args[0]
    qdata = func(source.qdata, *args[1:], **kwargs)
    return return_and_correct_aliasing(func, args, kwargs, _rewrap(source, qdata))


@_implements(_aten.new_zeros.default)
def _new_zeros(func: Any, types: tuple[type, ...], args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
    source = args[0]
    qdata = func(source.qdata, *args[1:], **{key: value for key, value in kwargs.items() if key != "dtype"})
    return _rewrap(source, qdata)


@_implements([_aten.empty_like.default, _aten.zeros_like.default])
def _allocate_like(func: Any, types: tuple[type, ...], args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
    source = args[0]
    qdata = func(source.qdata, **{key: value for key, value in kwargs.items() if key != "dtype"})
    if func is _aten.empty_like.default or source.scale.is_meta:
        scale = torch.empty_like(source.scale, device=qdata.device)
        activation_scale = torch.empty_like(source.act_quant_scale, device=qdata.device)
    else:
        scale = source.scale.to(device=qdata.device)
        activation_scale = source.act_quant_scale.to(device=qdata.device)
    return _rewrap(source, qdata, scale=scale, activation_scale=activation_scale)


@_implements([_aten.detach.default, _aten.clone.default])
def _copy_or_detach(func: Any, types: tuple[type, ...], args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
    source = args[0]
    qdata = func(source.qdata, **kwargs)
    if func is _aten.clone.default:
        result = _rewrap(source, qdata, scale=source.scale.clone(), activation_scale=source.act_quant_scale.clone())
    else:
        result = _rewrap(source, qdata)
    return return_and_correct_aliasing(func, args, kwargs, result)


@_implements(_aten._to_copy.default)
def _to_copy(func: Any, types: tuple[type, ...], args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
    source = args[0]
    qdata = func(source.qdata, **{key: value for key, value in kwargs.items() if key != "dtype"})
    result = _rewrap(
        source,
        qdata,
        scale=source.scale.to(device=qdata.device),
        activation_scale=source.act_quant_scale.to(device=qdata.device),
    )
    return return_and_correct_aliasing(func, args, kwargs, result)


@_implements(_aten.copy_.default)
def _copy_into(func: Any, types: tuple[type, ...], args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
    destination, source = args[:2]
    if not isinstance(destination, PublishedFloat8Tensor):
        raise ValueError("Published FP8 storage must be copied into a prepared FP8 tensor.")
    if isinstance(source, PrototypeFloat8Tensor):
        destination.qdata.copy_(source.qdata)
        destination.scale.copy_(source.scale)
        destination.act_quant_scale.copy_(source.act_quant_scale)
    elif source.dtype == torch.float8_e4m3fn:
        destination.qdata.copy_(source)
    else:
        raise ValueError("Published FP8 storage accepts only E4M3 bytes, without implicit quantization.")
    return destination

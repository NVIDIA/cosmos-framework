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

"""Per-tensor FP8 transport preserves storage, calibration and native dispatch."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torchao.prototype.quantization.float8_static_quant.prototype_float8_tensor import PrototypeFloat8Tensor

from cosmos_framework.inference.loading.float8_tensor import PublishedFloat8Tensor
from cosmos_framework.inference.loading.quantization import _static_fp8_runtime

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _tensor(*, device: str = "cpu", rows: int = 5) -> PublishedFloat8Tensor:
    _, mm_config, activation = _static_fp8_runtime()
    return PublishedFloat8Tensor(
        torch.arange(rows * 3, dtype=torch.float32, device=device).reshape(rows, 3).to(torch.float8_e4m3fn),
        torch.tensor([[0.25]], device=device),
        act_quant_scale=torch.tensor([[0.5]], device=device),
        block_size=[rows, 3],
        mm_config=mm_config,
        act_quant_kwargs=activation,
        dtype=torch.bfloat16,
    )


@pytest.mark.parametrize("operation", ["detach", "view", "reshape", "slice", "strided", "split"])
def test_transport_views_keep_subclass_shared_scales_and_correct_blocks(operation: str) -> None:
    source = _tensor()
    if operation == "detach":
        output = source.detach()
    elif operation == "view":
        output = source.view(-1)
    elif operation == "reshape":
        output = source.reshape(3, 5)
    elif operation == "slice":
        output = source[1:4]
    elif operation == "strided":
        output = source.as_strided((2, 3), (3, 1), 3)
    else:
        output = source.split(3, dim=0)[1]
    assert isinstance(output, PublishedFloat8Tensor)
    assert output.scale is source.scale
    assert output.act_quant_scale is source.act_quant_scale
    assert output.block_size == list(output.qdata.shape)
    assert source.block_size == [5, 3]
    output.qdata.view(torch.uint8).zero_()
    assert (source.qdata.view(torch.uint8) == 0).sum() > 1


def test_clone_owns_its_bytes_and_calibration() -> None:
    source = _tensor()
    output = source.clone()
    output.qdata.view(torch.uint8).zero_()
    output.scale.fill_(2)
    output.act_quant_scale.fill_(3)
    assert source.qdata.float().sum() > 0
    assert source.scale.item() == 0.25
    assert source.act_quant_scale.item() == 0.5


def test_parameter_views_inside_inference_mode_retain_version_counters() -> None:
    source = torch.nn.Parameter(_tensor(), requires_grad=False)
    with torch.inference_mode():
        for view in (source.view(-1), source.detach(), source[:2], source.t(), source.transpose(0, 1)):
            assert isinstance(view, PublishedFloat8Tensor)
            assert not view.is_inference()
            assert view._version == source._version
        gathered, _ = source.fsdp_post_all_gather(
            (source.qdata.clone(),), (source.scale, source.act_quant_scale, source.dtype), None
        )
        assert not gathered.as_strided(source.shape, source.stride()).is_inference()


def test_meta_allocation_allocates_fp8_bytes_and_both_scalars() -> None:
    source = _tensor(device="meta")
    result = torch.empty_like(source, device="cpu")
    assert isinstance(result, PublishedFloat8Tensor)
    assert result.qdata.dtype == torch.float8_e4m3fn
    assert result.dtype == torch.bfloat16
    assert result.scale.dtype == result.act_quant_scale.dtype == torch.float32
    assert result.qdata.device == result.scale.device == result.act_quant_scale.device == torch.device("cpu")
    assert source.is_meta and source.scale.is_meta


def test_compute_dtype_copy_never_casts_e4m3_storage() -> None:
    source = _tensor()
    result = source.to(dtype=torch.float32, copy=True)
    assert result.qdata.dtype == torch.float8_e4m3fn
    assert result.dtype == torch.bfloat16
    assert result.scale.dtype == torch.float32
    torch.testing.assert_close(result.qdata.view(torch.uint8), source.qdata.view(torch.uint8), rtol=0, atol=0)


def test_copy_transfers_bytes_and_scales_without_parameter_replacement() -> None:
    source = _tensor()
    destination = source.new_zeros(source.shape)
    parameter = torch.nn.Parameter(destination, requires_grad=False)
    original_scale = parameter.scale
    parameter.copy_(source)
    assert parameter.scale is original_scale
    torch.testing.assert_close(parameter.qdata.view(torch.uint8), source.qdata.view(torch.uint8), rtol=0, atol=0)
    with pytest.raises(ValueError, match="without implicit quantization"):
        parameter.copy_(torch.ones(parameter.shape))


def test_subclass_keeps_base_dispatch_and_native_linear_math() -> None:
    assert PublishedFloat8Tensor._ATEN_OP_TABLE is not PrototypeFloat8Tensor._ATEN_OP_TABLE
    assert PublishedFloat8Tensor._TORCH_FN_TABLE is not PrototypeFloat8Tensor._TORCH_FN_TABLE
    for op in (torch.ops.aten.linear.default, torch.ops.aten.mm.default):
        assert (
            PublishedFloat8Tensor._ATEN_OP_TABLE[PublishedFloat8Tensor][op]
            is (PrototypeFloat8Tensor._ATEN_OP_TABLE[PrototypeFloat8Tensor][op])
        )
    assert not hasattr(PrototypeFloat8Tensor, "fsdp_pre_all_gather")
    assert not hasattr(PrototypeFloat8Tensor, "fsdp_post_all_gather")


def test_uneven_allgather_pads_bytes_and_retains_calibration_as_metadata() -> None:
    source = _tensor(rows=2)
    mesh: Any = SimpleNamespace(size=lambda: 2)
    inputs, metadata = source.fsdp_pre_all_gather(mesh, torch.Size((5, 3)), (3, 1), torch.nn.Linear(3, 5), None)
    assert len(inputs) == 1
    assert inputs[0].dtype == torch.float8_e4m3fn
    assert inputs[0].shape == (3, 3)
    torch.testing.assert_close(inputs[0][:2].view(torch.uint8), source.qdata.view(torch.uint8), rtol=0, atol=0)
    assert not inputs[0][2].float().any()
    assert metadata[0] is source.scale
    assert metadata[1] is source.act_quant_scale


def test_allgather_output_reuses_parameter_for_later_forwards() -> None:
    source = _tensor()
    first = source.qdata.clone()
    metadata = (source.scale, source.act_quant_scale, source.dtype)
    gathered, buffers = source.fsdp_post_all_gather((first,), metadata, None)
    assert buffers[0] is first
    parameter = torch.nn.Parameter(gathered, requires_grad=False)
    old_scale = parameter.scale
    replacement = first.float().add(1).to(torch.float8_e4m3fn)
    assert source.fsdp_post_all_gather((replacement,), metadata, None, out=parameter) is None
    assert parameter.scale is old_scale
    torch.testing.assert_close(parameter.qdata.view(torch.uint8), replacement.view(torch.uint8), rtol=0, atol=0)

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

"""Tests for shared tokenizer tensor-operation helpers."""

from collections import UserList

import pytest
import torch

import cosmos_framework.model.tokenizer.visual.uniae.tensor_ops as tensor_utils

pytestmark = [pytest.mark.L0]


def test_cat_with_bounded_inputs_preserves_order_and_gradients(monkeypatch: pytest.MonkeyPatch) -> None:
    tensors = [torch.tensor([float(index)], requires_grad=True) for index in range(132)]
    original_cat = torch.cat
    cat_fan_ins: list[int] = []

    def _recording_cat(
        inputs: list[torch.Tensor] | tuple[torch.Tensor, ...],
        dim: int = 0,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cat_fan_ins.append(len(inputs))
        if out is None:
            return original_cat(inputs, dim=dim)
        return original_cat(inputs, dim=dim, out=out)

    monkeypatch.setattr(tensor_utils.torch, "cat", _recording_cat)
    combined = tensor_utils.cat_with_bounded_inputs(tensors, dim=0)  # [132]

    assert cat_fan_ins
    assert max(cat_fan_ins) <= tensor_utils.MAX_CAT_INPUTS_PER_CALL
    assert torch.equal(combined, torch.arange(132, dtype=torch.float32))

    combined.sum().backward()
    assert all(tensor.grad is not None and tensor.grad.item() == 1.0 for tensor in tensors)


def test_stack_with_bounded_inputs_preserves_dimension_order_and_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tensors = [torch.tensor([float(index), float(index + 1)], requires_grad=True) for index in range(132)]
    original_cat = torch.cat
    cat_fan_ins: list[int] = []

    def _recording_cat(
        inputs: list[torch.Tensor] | tuple[torch.Tensor, ...],
        dim: int = 0,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cat_fan_ins.append(len(inputs))
        if out is None:
            return original_cat(inputs, dim=dim)
        return original_cat(inputs, dim=dim, out=out)

    monkeypatch.setattr(tensor_utils.torch, "cat", _recording_cat)
    stacked = tensor_utils.stack_with_bounded_inputs(tensors, dim=1)  # [2,132]

    assert cat_fan_ins
    assert max(cat_fan_ins) <= tensor_utils.MAX_CAT_INPUTS_PER_CALL
    assert torch.equal(stacked[0], torch.arange(132, dtype=torch.float32))
    assert torch.equal(stacked[1], torch.arange(1, 133, dtype=torch.float32))

    stacked.sum().backward()
    assert all(tensor.grad is not None and torch.equal(tensor.grad, torch.ones_like(tensor)) for tensor in tensors)


def test_bounded_helpers_preserve_native_mixed_dtype_promotion() -> None:
    tensors = [torch.tensor([16_777_217], dtype=torch.int64)]  # [[1]]
    tensors.extend(torch.zeros(1, dtype=torch.float32) for _ in range(63))  # [[1],...]
    tensors.append(torch.zeros(1, dtype=torch.float64))  # [[1],...]

    native_cat = torch.cat(tensors, dim=0)  # [65]
    bounded_cat = tensor_utils.cat_with_bounded_inputs(tensors, dim=0)  # [65]
    native_stack = torch.stack(tensors, dim=0)  # [65,1]
    bounded_stack = tensor_utils.stack_with_bounded_inputs(tensors, dim=0)  # [65,1]

    assert bounded_cat.dtype == native_cat.dtype == torch.float64
    assert bounded_stack.dtype == native_stack.dtype == torch.float64
    assert torch.equal(bounded_cat, native_cat)
    assert torch.equal(bounded_stack, native_stack)
    assert bounded_cat[0].item() == 16_777_217.0


@pytest.mark.parametrize("count", [64, 65])
def test_bounded_helpers_accept_generic_sequences_at_fan_in_boundary(count: int) -> None:
    tensors = UserList(torch.tensor([index], dtype=torch.int64) for index in range(count))  # [[1],...]
    expected = torch.arange(count, dtype=torch.int64)  # [count]

    combined = tensor_utils.cat_with_bounded_inputs(tensors, dim=0)  # [count]
    stacked = tensor_utils.stack_with_bounded_inputs(tensors, dim=0)  # [count,1]

    assert torch.equal(combined, expected)
    assert torch.equal(stacked[:, 0], expected)


def test_cat_with_bounded_inputs_rejects_mixed_devices_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tensors = [torch.zeros(1, device="cpu") for _ in range(64)]  # [[1],...]
    tensors.append(torch.zeros(1, device="meta"))  # [[1],...]

    def _unexpected_cat(*args: object, **kwargs: object) -> torch.Tensor:
        del args, kwargs
        raise AssertionError("torch.cat must not receive an unbounded mixed-device input list")

    monkeypatch.setattr(tensor_utils.torch, "cat", _unexpected_cat)

    with pytest.raises(RuntimeError, match="requires tensors to share one device"):
        tensor_utils.cat_with_bounded_inputs(tensors, dim=0)


def test_cat_with_bounded_inputs_handles_multiple_hierarchy_levels(monkeypatch: pytest.MonkeyPatch) -> None:
    tensor_count = tensor_utils.MAX_CAT_INPUTS_PER_CALL**2 + 1
    tensors = [torch.tensor([index], dtype=torch.int64) for index in range(tensor_count)]  # [[1],...]
    original_cat = torch.cat
    cat_fan_ins: list[int] = []

    def _recording_cat(
        inputs: list[torch.Tensor] | tuple[torch.Tensor, ...],
        dim: int = 0,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cat_fan_ins.append(len(inputs))
        if out is None:
            return original_cat(inputs, dim=dim)  # [N]
        return original_cat(inputs, dim=dim, out=out)  # [N]

    monkeypatch.setattr(tensor_utils.torch, "cat", _recording_cat)
    combined = tensor_utils.cat_with_bounded_inputs(tensors, dim=0)  # [tensor_count]
    expected = torch.arange(tensor_count, dtype=torch.int64)  # [tensor_count]

    assert len(cat_fan_ins) > tensor_utils.MAX_CAT_INPUTS_PER_CALL
    assert max(cat_fan_ins) <= tensor_utils.MAX_CAT_INPUTS_PER_CALL
    assert torch.equal(combined, expected)

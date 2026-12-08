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

from typing import Any, ClassVar

import pytest
import torch

from cosmos_framework.callbacks.skip_nan_step import SkipNaNStep

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_HOST_READS = {"__bool__", "item", "is_nonzero", "_local_scalar_dense", "tolist"}


class _Watched(torch.Tensor):
    """A tensor that logs every torch call made on it or on what it produces."""

    calls: ClassVar[list[str]] = []

    @classmethod
    def __torch_function__(cls, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        cls.calls.append(getattr(func, "__name__", repr(func)))
        return super().__torch_function__(func, types, args, kwargs or {})


@pytest.mark.parametrize(
    ("losses", "nonfinite"),
    [
        ([1.0], False),
        ([float("nan")], True),
        ([float("inf")], True),
        ([float("-inf")], True),
        # Gradient accumulation: any non-finite micro-step marks the whole optimizer step.
        ([1.0, float("nan"), 2.0], True),
        ([1.0, 2.0], False),
    ],
)
def test_flags_a_nonfinite_loss_without_reading_it_back(losses: list[float], nonfinite: bool) -> None:
    callback = SkipNaNStep()
    assert callback._nan_detected is None
    _Watched.calls.clear()
    for value in losses:
        loss = torch.tensor([value, 0.5]).as_subclass(_Watched)  # [2]
        callback.on_before_backward(model=None, loss=loss)  # type: ignore[arg-type]
    assert not _HOST_READS & set(_Watched.calls), "on_before_backward must not wait for the loss"
    assert bool(callback._nan_detected) == nonfinite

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

"""The sampling callback's decoded pixel rows move to the host before their fp32 conversion.

A bf16 decode (a 265-scan radar clip is ~3.1 GiB) used to get a ~6.2 GiB fp32 copy on the GPU before it
moved to the host. The rows are the same values either way: these tests pin the output to the old
``.float().cpu()`` result and check the conversion order.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch.overrides import TorchFunctionMode

from cosmos_framework.callbacks.every_n_draw_sample import (
    MultiviewTransferMetadata,
    _decode_transfer_pixel_row,
)
from cosmos_framework.data.generator.processors.multiview import split_multiview_tensor_by_view

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _decoded(dtype: torch.dtype, views: int = 2, frames: int = 3, hw: tuple[int, int] = (8, 16)) -> torch.Tensor:
    """A decoded clip ``[1,C,V*F,H,W]`` in ``dtype``, as a VAE decode returns it."""
    generator = torch.Generator().manual_seed(0)
    return (torch.rand((1, 6, views * frames, *hw), generator=generator) * 2 - 1).to(dtype)


class _RecordConversions(TorchFunctionMode):
    """Records, in order, the device each dtype conversion and host copy runs on."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        name = getattr(func, "__name__", "")
        if name in ("float", "cpu", "to") and args and isinstance(args[0], torch.Tensor):
            self.calls.append(name)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_the_row_is_identical_to_the_fp32_on_device_result(dtype: torch.dtype) -> None:
    decoded = _decoded(dtype)
    metadata = MultiviewTransferMetadata(num_vision_items=1, sample_n_views=2, num_video_frames_per_view=3)

    row = _decode_transfer_pixel_row(
        None, torch.zeros(1), {}, metadata, decode=lambda _: decoded, decode_per_view=False
    )

    split = split_multiview_tensor_by_view(decoded, 2, 3)
    assert split is not None
    reference = split.detach().float().cpu()  # what the callback returned before the change
    assert row is not None
    assert row.dtype == torch.float32 and row.device.type == "cpu"
    assert row.shape == (2, 6, 3, 8, 16)
    torch.testing.assert_close(row, reference, rtol=0, atol=0)


def test_the_row_moves_to_the_host_before_its_fp32_conversion() -> None:
    decoded = _decoded(torch.bfloat16)
    metadata = MultiviewTransferMetadata(num_vision_items=1, sample_n_views=2, num_video_frames_per_view=3)

    with _RecordConversions() as recorder:
        _decode_transfer_pixel_row(None, torch.zeros(1), {}, metadata, decode=lambda _: decoded, decode_per_view=False)

    assert recorder.calls == ["cpu", "float"]


def test_an_unsplittable_decode_still_returns_none() -> None:
    metadata = MultiviewTransferMetadata(num_vision_items=1, sample_n_views=4, num_video_frames_per_view=3)
    row = _decode_transfer_pixel_row(
        None, torch.zeros(1), {}, metadata, decode=lambda _: _decoded(torch.bfloat16), decode_per_view=False
    )
    assert row is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU to see the device-side copy")
def test_a_bf16_gpu_decode_gets_no_fp32_copy_on_the_device() -> None:
    decoded = _decoded(torch.bfloat16, frames=16, hw=(256, 256)).cuda()  # 24 MiB
    metadata = MultiviewTransferMetadata(num_vision_items=1, sample_n_views=2, num_video_frames_per_view=16)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()

    row = _decode_transfer_pixel_row(
        None, torch.zeros(1), {}, metadata, decode=lambda _: decoded, decode_per_view=False
    )

    assert row is not None and row.device.type == "cpu"
    # The split's contiguous copy is bf16 (one decode's size); an fp32 copy would add twice that again.
    assert torch.cuda.max_memory_allocated() - baseline <= decoded.numel() * decoded.element_size()

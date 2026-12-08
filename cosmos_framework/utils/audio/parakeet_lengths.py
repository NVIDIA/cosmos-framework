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


from numbers import Integral

import torch
from transformers import ParakeetEncoderConfig


def _validate_subsampling_factor(subsampling_factor: object) -> int:
    """Return a valid power-of-two factor before Transformers builds its stack."""
    if (
        isinstance(subsampling_factor, bool)
        or not isinstance(subsampling_factor, Integral)
        or subsampling_factor < 2
        or (int(subsampling_factor) & (int(subsampling_factor) - 1)) != 0
    ):
        raise ValueError(
            "config.subsampling_factor must be an integer power of two greater than or equal to 2, "
            f"got {subsampling_factor!r}"
        )
    return int(subsampling_factor)


def get_subsampled_lengths(input_lengths: torch.Tensor, config: ParakeetEncoderConfig) -> torch.Tensor:
    """Compute valid output lengths after Parakeet's strided convolution stack."""
    if input_lengths.ndim != 1:
        raise ValueError(f"input_lengths must have shape [batch], got {tuple(input_lengths.shape)}")
    if input_lengths.dtype == torch.bool or input_lengths.dtype.is_floating_point or input_lengths.dtype.is_complex:
        raise TypeError(f"input_lengths must use an integer dtype, got {input_lengths.dtype}")

    subsampling_factor = _validate_subsampling_factor(config.subsampling_factor)

    kernel_size = config.subsampling_conv_kernel_size
    stride = config.subsampling_conv_stride
    padding = (kernel_size - 1) // 2
    num_layers = subsampling_factor.bit_length() - 1
    output_lengths = input_lengths
    for _ in range(num_layers):
        output_lengths = (
            torch.div(
                output_lengths + 2 * padding - kernel_size,
                stride,
                rounding_mode="floor",
            )
            + 1
        )
    return output_lengths.to(dtype=torch.int)

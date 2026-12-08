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

# Source Repository: https://github.com/huggingface/transformers
# This is adapted from src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py.
# Transformers Version: v4.57.1
# Commit Hash: 8cb5963cc22174954e7dca2c0a3320b7dc2f4edc


import torch


def get_qwen3_omni_audio_output_lengths(input_lengths: torch.Tensor) -> torch.Tensor:
    """Compute the native output length for each packed mel sequence."""
    input_lengths_leave = input_lengths % 100
    feature_lengths = (input_lengths_leave - 1) // 2 + 1
    return ((feature_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // 100) * 13

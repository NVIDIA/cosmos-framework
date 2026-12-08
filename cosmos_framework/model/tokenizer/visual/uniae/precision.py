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

"""Precision helper shared by tokenizer training and inference (source ``uniae/utils/precision.py``).

``activation_dtype`` is the model-side member; the three model/metric autocast
helpers live in ``cosmos_framework.runtime.backends.precision``.
"""

import torch


def activation_dtype(param_dtype: torch.dtype, device_type: str = "cuda") -> torch.dtype:
    """Return the dtype activations should be staged in for weights of ``param_dtype``.

    Training keeps parameters in FP32 so the parameter is its own master copy, and takes
    reduced-precision compute from autocast instead. The parameter dtype is therefore no
    longer the dtype tensors flow in: matmuls and convolutions cast their operands down
    themselves, so staging activations at the parameter dtype would run the residual
    stream at FP32 width for no numerical benefit. Outside autocast the parameter dtype
    is the only dtype those ops accept, which covers inference against a network that has
    been cast to bf16 wholesale.

    Args:
        param_dtype: Dtype of the weights the activations are about to be fed to.
        device_type: Autocast device type to query.

    Returns:
        The autocast dtype when autocast is active, else ``param_dtype``.
    """
    if torch.is_autocast_enabled(device_type):
        return torch.get_autocast_dtype(device_type)
    return param_dtype

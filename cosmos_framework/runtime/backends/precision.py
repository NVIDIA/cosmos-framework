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

"""Precision helpers shared by tokenizer training and inference (source ``uniae/utils/precision.py``).

Model/metric autocast selection for callers that drive a tokenizer network directly;
``activation_dtype`` lives with the model in ``cosmos_framework.model.tokenizer.visual.uniae.precision``.
"""

from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch


def model_compute_dtype(model: Any, default: torch.dtype = torch.bfloat16) -> torch.dtype:
    """Return the dtype ``model`` computes in, for callers staging its input activations.

    Args:
        model: Model whose compute precision is being queried.
        default: Dtype to assume for objects without the tokenizer precision helpers,
            such as the mock models in the callback tests.
    """
    get_compute_dtype = getattr(model, "_get_compute_dtype", None)
    return get_compute_dtype() if callable(get_compute_dtype) else default


def model_compute_autocast(model: Any) -> AbstractContextManager[Any]:
    """Return the autocast context ``model``'s own step methods run under.

    Callbacks and eval probes that drive the network directly rather than through
    ``training_step``/``validation_step`` have to enter this themselves, since the
    parameters are FP32 masters and all reduced-precision compute comes from autocast.

    Args:
        model: Model the caller is about to run.
    """
    compute_autocast = getattr(model, "_compute_autocast", None)
    return compute_autocast() if callable(compute_autocast) else nullcontext()


def metric_compute_autocast(device: torch.device | str) -> AbstractContextManager[Any]:
    """Disable autocast while computing validation metrics on ``device``.

    Tokenizer model inference intentionally runs under reduced-precision autocast, but
    metric implementations historically consumed those reconstructions in FP32. A
    nested disabled context preserves that boundary for convolutional metrics such as
    SSIM, LPIPS, FID, and rFVD instead of letting the model's autocast leak into them.

    Args:
        device: Device on which the metric computation executes.
    """
    return torch.autocast(device_type=torch.device(device).type, enabled=False)

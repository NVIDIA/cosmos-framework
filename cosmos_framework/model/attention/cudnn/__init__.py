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

"""
the internal repository Attention Subpackage:
Unified implementation for all Attention implementations.

cuDNN Backend
"""

import torch

from cosmos_framework.model.attention.support.safe_ops import log

# Minimum cuDNN runtime version, in ``torch.backends.cudnn.version()`` encoding
# (major * 10000 + minor * 100 + patch). 91500 == cuDNN 9.15.0.
#
# This backend dispatches through PyTorch's own cuDNN SDPA ATen op, which is
# present and correct from 9.15. Requiring 9.20 silently excluded the whole
# cuDNN path on stacks shipping 9.15.1 -- on Blackwell that left NATTEN as the
# only survivor, since the arch-103 preference order is cudnn/natten/flash2 and
# flash2 needs a flash-attn package the CUDA base image does not carry.
# Measured on a GB300 (cuDNN 91501): cuDNN attention matched the other fused
# backends numerically (max|err| 0.01562 against the math reference, identical
# to FLASH and EFFICIENT) and cut Cosmos3-Nano LoRA SFT from 2.94s/step to
# 2.62s/step with training loss preserved.
CUDNN_MIN_BACKEND_VERSION = 91500


def cudnn_supported() -> bool:
    """
    Returns whether cuDNN Attention is supported in this environment.
    Requirements are:
        * Presence of CUDA Runtime (via PyTorch)
        * Presence of the cuDNN runtime that ships with / is linked by PyTorch, meeting the minimum
          version requirement

    The backend runs cuDNN attention through PyTorch's own SDPA cuDNN dispatch
    (``F.scaled_dot_product_attention`` / ``aten._scaled_dot_product_cudnn_attention``), so it no
    longer depends on the standalone cuDNN Python frontend package -- only on the cuDNN that PyTorch
    itself uses.
    """
    if not torch.cuda.is_available():
        log.debug("cuDNN Attention is not supported because PyTorch did not detect CUDA runtime.")
        return False

    if not torch.backends.cudnn.is_available():
        log.debug("cuDNN Attention is not supported because PyTorch reports cuDNN is unavailable.")
        return False

    backend_version = torch.backends.cudnn.version()
    if backend_version is None or backend_version < CUDNN_MIN_BACKEND_VERSION:
        log.debug(
            "cuDNN Attention is not supported due to insufficient cuDNN runtime version "
            f"{backend_version=}, expected at least {CUDNN_MIN_BACKEND_VERSION=}."
        )
        return False

    # The cuDNN SDPA ATen op is the mechanism this backend relies on; if it is missing (unexpected on
    # a CUDA build), decline rather than fail later at call time.
    if not hasattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention"):
        log.debug("cuDNN Attention is not supported because torch lacks the cuDNN SDPA ATen op.")
        return False

    return True


CUDNN_SUPPORTED = cudnn_supported()


if CUDNN_SUPPORTED:
    from cosmos_framework.model.attention.cudnn.functions import cudnn_attention

else:
    from cosmos_framework.model.attention.cudnn.stubs import cudnn_attention

__all__ = ["cudnn_attention", "CUDNN_SUPPORTED"]

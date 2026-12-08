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

Flash Attention v4 (flash4) Backend
"""

import torch

from cosmos_framework.model.attention.support.safe_ops import log


def flash4_supported() -> bool:
    """
    Returns whether Flash Attention v4 is supported in this environment.
    Requirements are:
        * Presence of CUDA Runtime (via PyTorch)
        * Presence of the `flash_attn.cute` module, which carries the CuTe-DSL
          (FA4) kernels, and both of its varlen / dense entrypoints
        * Presence of the NVIDIA CUTLASS Python DSL, which `flash_attn.cute`
          JIT-compiles through

    This check guards imports / dependencies on the Flash Attention package.

    NOTE: unlike flash2 / flash3 there is deliberately no version gate here.
    FA4 ships *inside* the `flash_attn` distribution as the `flash_attn.cute`
    subpackage, and `flash_attn.__version__` reports the Flash Attention v2
    version of the surrounding wheel (e.g. "2.7.4.post1"), which says nothing
    about whether the FA4 kernels are present. `flash_attn.cute.__version__`
    resolves to "0.0.0" unless the separate `fa4` distribution is installed.
    Importability of the entrypoints is therefore the only reliable signal.
    Version-dependent kernel coverage uses `get_flash4_version` instead.
    """
    if not torch.cuda.is_available():
        log.debug("Flash Attention v4 is not supported because PyTorch did not detect CUDA runtime.")
        return False

    try:
        # pyrefly: ignore  # missing-import
        from flash_attn.cute import flash_attn_func, flash_attn_varlen_func  # noqa: F401
        from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd  # noqa: F401

    except ImportError:
        log.debug(
            "Flash Attention v4 is not supported because the 'flash_attn.cute' module was not found. "
            "FA4 ships as a subpackage of the 'flash_attn' distribution; a wheel carrying only the v2 "
            "kernels will not provide it."
        )
        return False
    except Exception as e:
        log.debug(f"Flash Attention v4 is not supported because importing 'flash_attn.cute' failed: {e}")
        return False

    try:
        # pyrefly: ignore  # missing-import
        import cutlass  # noqa: F401

    except ImportError:
        log.debug(
            "Flash Attention v4 is not supported because the NVIDIA CUTLASS Python DSL "
            "('nvidia-cutlass-dsl') was not found; the FA4 kernels JIT-compile through it."
        )
        return False
    except Exception as e:
        log.debug(f"Flash Attention v4 is not supported because importing the CUTLASS DSL failed: {e}")
        return False

    return True


def get_flash4_version() -> str:
    """
    Returns the installed FA4 version from its distribution metadata, or "0.0.0" if unknown.

    The PyPI wheel is `flash-attn-4` (e.g. "4.0.0b37"); `flash_attn.cute.__version__` looks up a
    distribution named `fa4` instead and so reports "0.0.0" for it. Check the PyPI name first and
    `fa4` second. "0.0.0" makes version-gated relaxations (e.g. `backward_head_dims_supported`)
    keep their conservative behavior.
    """
    from importlib.metadata import PackageNotFoundError, version

    for distribution in ("flash-attn-4", "fa4"):
        try:
            return version(distribution)
        except PackageNotFoundError:
            continue
    return "0.0.0"


FLASH4_SUPPORTED = flash4_supported()
# Read once at import: attention checks run on every call, including under torch.compile tracing.
FLASH4_VERSION = get_flash4_version() if FLASH4_SUPPORTED else "0.0.0"


if FLASH4_SUPPORTED:
    from cosmos_framework.model.attention.flash4.functions import flash4_attention

else:
    from cosmos_framework.model.attention.flash4.stubs import flash4_attention

__all__ = ["flash4_attention", "FLASH4_SUPPORTED", "FLASH4_VERSION"]

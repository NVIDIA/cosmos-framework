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

"""Compatibility with PyTorch's avoid_32bit_indexing_guards flag."""

from __future__ import annotations

import functools
import inspect
from typing import Any

import torch
import torch._inductor.config as inductor_config
import torch._inductor.utils as inductor_utils

_VERIFIED_NVIDIA_TORCH_BUILDS = frozenset(
    {
        "2.13.0a0+8145d630e8.nv26.06",
        "2.13.0a0+9186a08b2c.nv26.07",
        "2.14.0a0+4fdf77b940.nv26.08",
        "2.14.0a0+b2c75dd062.nv26.09",
        "2.15.0a0+875d815502.nv26.10",
        "2.15.0a0+fd23299d96.nv26.11",
    }
)


def supports_avoid_32bit_indexing_guards() -> bool:
    """Whether this PyTorch build can enable the flag without a compatibility error."""
    if getattr(inductor_config, "assume_32bit_indexing", False):
        return False
    if hasattr(inductor_config, "avoid_32bit_indexing_guards"):
        return True
    if torch.__version__ not in _VERIFIED_NVIDIA_TORCH_BUILDS:
        return False

    from torch._inductor.codegen import simd, triton_utils

    original = inductor_utils.expr_fits_within_32bit
    if getattr(original, "_cosmos_avoid_32bit_indexing_guards", False):
        return simd.expr_fits_within_32bit is original and triton_utils.expr_fits_within_32bit is original
    try:
        source = inspect.getsource(original)
    except (OSError, TypeError):
        return False
    return (
        "if config.assume_32bit_indexing:" in source
        and "if V.graph.sizevars.statically_known_true(e <= int_max):" in source
        and "return has_guarding_hint(e) and guarding_hint_or_throw(e) <= int_max" in source
        and simd.expr_fits_within_32bit is original
        and triton_utils.expr_fits_within_32bit is original
    )


def enable_avoid_32bit_indexing_guards() -> None:
    """Avoid dynamic int32 indexing guards before the first compiled forward.

    PyTorch builds with the upstream flag use it directly. The verified NVIDIA
    containers without that flag need the equivalent three-line behavior in
    their Python helper.
    Inductor imports that helper by value in two codegen modules, so update all
    three references. Reject an unfamiliar implementation rather than silently
    compiling with the old guard.
    """
    if getattr(inductor_config, "assume_32bit_indexing", False):
        raise RuntimeError("avoid_32bit_indexing_guards conflicts with assume_32bit_indexing")
    if hasattr(inductor_config, "avoid_32bit_indexing_guards"):
        setattr(inductor_config, "avoid_32bit_indexing_guards", True)
        return
    if not supports_avoid_32bit_indexing_guards():
        raise RuntimeError("Unsupported PyTorch indexing helper; use a build with the native flag")

    from torch._inductor.codegen import simd, triton_utils
    from torch._inductor.virtualized import V

    original = inductor_utils.expr_fits_within_32bit
    if getattr(original, "_cosmos_avoid_32bit_indexing_guards", False):
        if simd.expr_fits_within_32bit is not original or triton_utils.expr_fits_within_32bit is not original:
            raise RuntimeError("Inductor indexing helper references changed after patching")
        return

    @functools.wraps(original)
    def prefer_64bit_when_unbounded(expr: Any) -> bool:
        if not V.graph.sizevars.statically_known_true(expr <= torch.iinfo(torch.int32).max):
            return False
        return original(expr)

    prefer_64bit_when_unbounded._cosmos_avoid_32bit_indexing_guards = True  # type: ignore[attr-defined]
    inductor_utils.expr_fits_within_32bit = prefer_64bit_when_unbounded
    simd.expr_fits_within_32bit = prefer_64bit_when_unbounded
    triton_utils.expr_fits_within_32bit = prefer_64bit_when_unbounded

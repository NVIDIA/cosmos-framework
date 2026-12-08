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

"""Existing experimental LLM dtype and process-wide SDPA backend policy."""

from __future__ import annotations

import torch

from cosmos_framework.runtime.logging import log

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def resolve_dtype(name: str) -> torch.dtype:
    if name not in _DTYPE_MAP:
        raise ValueError(f"Unknown precision '{name}'. Choose from {list(_DTYPE_MAP)}")
    return _DTYPE_MAP[name]


_SDPA_BACKEND_ALIASES = {
    "efficient": "mem_efficient",
    "memory_efficient": "mem_efficient",
}


_SDPA_BACKEND_FLAG_FUNCTIONS = {
    "flash": "enable_flash_sdp",
    "mem_efficient": "enable_mem_efficient_sdp",
    "math": "enable_math_sdp",
    "cudnn": "enable_cudnn_sdp",
}


def normalize_sdpa_kernel_backends(backends: list[str]) -> list[str]:
    """Normalize and validate user-provided PyTorch SDPA backend names."""
    normalized_backends: list[str] = []
    for backend in backends:
        normalized_backend = _SDPA_BACKEND_ALIASES.get(backend, backend)
        if normalized_backend not in _SDPA_BACKEND_FLAG_FUNCTIONS:
            raise ValueError(
                f"Unknown SDPA backend '{backend}'. Supported values: {sorted(_SDPA_BACKEND_FLAG_FUNCTIONS)}"
            )
        if normalized_backend not in normalized_backends:
            normalized_backends.append(normalized_backend)
    return normalized_backends


def get_sdp_backend_flags() -> dict[str, bool | str]:
    """Return PyTorch CUDA SDPA backend flags without requiring a CUDA context."""
    cuda_backends = torch.backends.cuda
    flag_names = {
        "flash": "flash_sdp_enabled",
        "mem_efficient": "mem_efficient_sdp_enabled",
        "math": "math_sdp_enabled",
        "cudnn": "cudnn_sdp_enabled",
    }
    flags: dict[str, bool | str] = {}
    for flag_name, function_name in flag_names.items():
        flag_fn = getattr(cuda_backends, function_name, None)
        if flag_fn is None:
            flags[flag_name] = "unavailable"
            continue
        try:
            flags[flag_name] = bool(flag_fn())
        except Exception as error:
            flags[flag_name] = f"error:{type(error).__name__}"
    return flags


def set_sdp_backend_flags(backends: list[str] | str | None, log_prefix: str) -> None:
    """Apply a process-wide PyTorch SDPA backend allow-list."""
    if backends is None:
        return

    raw_backends = [backends] if isinstance(backends, str) else list(backends)
    normalized_backends = normalize_sdpa_kernel_backends(raw_backends)
    missing_requested_backends: list[str] = []
    for backend, function_name in _SDPA_BACKEND_FLAG_FUNCTIONS.items():
        enabled = backend in normalized_backends
        enable_fn = getattr(torch.backends.cuda, function_name, None)
        if enable_fn is None:
            if enabled:
                missing_requested_backends.append(backend)
            continue
        enable_fn(enabled)

    if missing_requested_backends:
        raise RuntimeError(
            f"Requested PyTorch SDPA backend(s) are unavailable in this torch build: {missing_requested_backends}"
        )

    log.critical(
        f"[{log_prefix}] configured PyTorch SDPA backends: "
        f"requested={normalized_backends}, flags={get_sdp_backend_flags()}"
    )

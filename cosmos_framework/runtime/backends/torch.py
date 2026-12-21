# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The existing MoT compiler process settings and Triton ptxas compatibility checks."""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass

import torch

from cosmos_framework.runtime.logging import log

_PTXAS_PROBE_TIMEOUT_S = 5.0
_PTXAS_PROBE_CACHE: dict[tuple[str, str, str], TritonPtxasCheckResult] = {}


@dataclass(frozen=True)
class TritonPtxasCheckResult:
    """Result of checking whether Triton's ``ptxas`` supports a CUDA target architecture."""

    supported: bool
    sm_arch: str | None = None
    ptxas_path: str | None = None
    detail: str | None = None


def configure_torch_compiler() -> None:
    # Torch optimization settings
    torch._dynamo.config.cache_size_limit = 512
    torch._dynamo.config.accumulated_cache_size_limit = 4096


def clear_triton_ptxas_probe_cache() -> None:
    """Clear the process-local Triton ``ptxas`` probe cache (primarily for tests)."""
    _PTXAS_PROBE_CACHE.clear()


def _resolve_cuda_device(device: torch.device | str | int | None) -> torch.device | None:
    """Return the concrete CUDA device to check, or ``None`` for CPU / non-NVIDIA execution."""
    if not (torch.cuda.is_available() and torch.version.cuda):
        return None
    resolved = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    if resolved.type != "cuda":
        return None
    return torch.device("cuda", torch.cuda.current_device()) if resolved.index is None else resolved


def check_triton_ptxas_support(
    device: torch.device | str | int | None = None,
    *,
    timeout_s: float = _PTXAS_PROBE_TIMEOUT_S,
) -> TritonPtxasCheckResult:
    """Check whether Triton's active ``ptxas`` binary can assemble kernels for ``device``.

    Returns ``supported=True`` on CPU, non-NVIDIA runtimes, or environments without Triton.
    """
    cuda_device = _resolve_cuda_device(device)
    if cuda_device is None:
        return TritonPtxasCheckResult(supported=True)

    try:
        from triton.backends.nvidia import compiler as nvidia_compiler
    except ImportError:
        return TritonPtxasCheckResult(supported=True)

    major, minor = torch.cuda.get_device_capability(cuda_device)
    arch_int = major * 10 + minor
    sm_arch_fn = getattr(nvidia_compiler, "sm_arch_from_capability", None)
    sm_arch = str(sm_arch_fn(arch_int)) if callable(sm_arch_fn) else f"sm_{arch_int}{'a' if arch_int >= 90 else ''}"

    try:
        tool = nvidia_compiler.get_ptxas(arch_int)
        ptxas_path = str(tool.path)
        ptx_get_version = getattr(nvidia_compiler, "ptx_get_version", None)
        ver_int = int(ptx_get_version(tool.version)) if callable(ptx_get_version) else 80
        ptx_isa = f"{ver_int // 10}.{ver_int % 10}"
    except Exception as exc:
        return TritonPtxasCheckResult(supported=False, sm_arch=sm_arch, detail=str(exc))

    cache_key = (ptxas_path, sm_arch, ptx_isa)
    if cache_key in _PTXAS_PROBE_CACHE:
        return _PTXAS_PROBE_CACHE[cache_key]

    ptx_source = f".version {ptx_isa}\n.target {sm_arch}\n.address_size 64\n.visible .entry _probe() {{ ret; }}\n"
    try:
        with tempfile.TemporaryDirectory(prefix="cosmos-ptxas-probe-") as tmpdir:
            src_path = os.path.join(tmpdir, "probe.ptx")
            out_path = os.path.join(tmpdir, "probe.cubin")
            with open(src_path, "w", encoding="utf-8") as handle:
                handle.write(ptx_source)
            completed = subprocess.run(
                [ptxas_path, f"--gpu-name={sm_arch}", src_path, "-o", out_path],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if completed.returncode == 0 and os.path.isfile(out_path):
                result = TritonPtxasCheckResult(supported=True, sm_arch=sm_arch, ptxas_path=ptxas_path)
            else:
                output = f"{completed.stderr}\n{completed.stdout}"
                detail = next(
                    (line.strip() for line in output.splitlines() if line.strip()),
                    f"ptxas exited with code {completed.returncode}",
                )
                result = TritonPtxasCheckResult(supported=False, sm_arch=sm_arch, ptxas_path=ptxas_path, detail=detail)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return TritonPtxasCheckResult(supported=False, sm_arch=sm_arch, ptxas_path=ptxas_path, detail=str(exc))

    _PTXAS_PROBE_CACHE[cache_key] = result
    return result


def warn_if_triton_ptxas_unsupported(
    device: torch.device | str | int | None = None,
    *,
    scope: str,
) -> bool:
    """Return ``True`` when Triton's ``ptxas`` supports ``device``, else log a warning and return ``False``."""
    result = check_triton_ptxas_support(device)
    if result.supported:
        return True
    target = result.sm_arch or "unknown GPU architecture"
    assembler = result.ptxas_path or "Triton ptxas"
    reason = f" ({result.detail})" if result.detail else ""
    log.warning(
        f"Disabling {scope}: Triton's assembler ('{assembler}') cannot target '{target}'{reason}. "
        "Falling back to eager execution (equivalent to --no-use-torch-compile). "
        "To re-enable compilation on this GPU, upgrade PyTorch/Triton or set TRITON_PTXAS_BLACKWELL_PATH "
        "to a compatible CUDA toolkit ptxas.",
        rank0_only=False,
    )
    return False

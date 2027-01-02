# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Routed-expert grouped GEMM and backward using quack's dynamic SM100 scheduler.
The input has shape [P, K], expert weights have shape [E, K, N], and each offset
marks the exclusive end of an expert's rows. The output has shape [P, N].
Trailing padding rows are untouched. Kernel settings are fixed to avoid tuning
on every batch shape. Compilation stays in memory, and PDL is disabled to avoid
the sequence-length race described in quack issue 206.
"""

import dataclasses
import functools
import inspect
from collections.abc import Callable
from contextvars import ContextVar

import torch
from torch import Tensor


@dataclasses.dataclass(frozen=True)
class GemmSetting:
    """The quack ``GemmConfig`` fields that matter for these products."""

    tile_m: int
    tile_n: int
    cluster_m: int
    cluster_n: int
    swap_ab: bool = False  # varlen-M products cannot swap A and B


# GEMM kind -> setting. "varlen_m" is forward and dgrad (the per-group row count M varies);
# "varlen_k" is wgrad (the contraction K varies).
_SETTINGS: dict[str, GemmSetting] = {
    "varlen_m": GemmSetting(256, 256, 2, 1),
    "varlen_k": GemmSetting(256, 256, 2, 2, swap_ab=True),
}


def require_sm100(device: torch.device) -> None:
    """Raise unless ``device`` is an SM100-family GPU (compute capability 10.x).

    The settings use SM100 tiles and clusters that quack does not offer on SM90 or SM12x, and the
    contention loss this op avoids was measured on SM100's ``torch._grouped_mm``. Fail here rather
    than inside a CuTe-DSL compile.
    """
    if device.type != "cuda":
        raise RuntimeError(f"quack_grouped_mm needs a CUDA device, got {device}")
    major, minor = torch.cuda.get_device_capability(device)
    if major != 10:
        raise RuntimeError(
            f"quack_grouped_mm (moe.grouped_gemm='quack_dynamic') is tested only on SM100 GPUs "
            f"(compute capability 10.x, e.g. B200, GB200, B300, GB300); {device} is SM{major}{minor}. "
            "Use moe.grouped_gemm='torch'."
        )


@functools.cache
def _disable_pdl() -> None:
    """Build quack's SM100 GEMMs with ``use_pdl=False`` (see the module docstring).

    quack constructs ``GemmSm100`` without passing ``use_pdl``, so the constructor default is
    replaced here, once, before the first compile. This is a workaround for
    https://github.com/Dao-AILab/quack/issues/206 and changes every quack SM100 GEMM in the process,
    not only these ones. Remove it once the installed quack waits before reading ``cu_seqlens``.
    """
    from quack.gemm_sm100 import GemmSm100

    init = GemmSm100.__init__
    if "use_pdl" not in inspect.signature(init).parameters:
        raise RuntimeError(
            "quack's GemmSm100 no longer takes use_pdl; check whether the installed quack still needs "
            "PDL turned off (quack issue #206) and update quack_grouped_mm._disable_pdl."
        )

    @functools.wraps(init)
    def init_without_pdl(self, *args, **kwargs):
        init(self, *args, **{**kwargs, "use_pdl": False})

    GemmSm100.__init__ = init_without_pdl


@functools.cache
def _compile_without_disk_cache() -> None:
    """Turn off quack's on-disk kernel cache for this process (see the module docstring).

    Each process compiles its kernels in memory instead. quack reads the flag on every compile, so
    this takes effect even after quack is imported. It applies to every quack kernel in the process,
    and it overrides ``QUACK_CACHE_ENABLED``.
    """
    import quack.cache

    quack.cache.CACHE_ENABLED = False


@functools.cache
def _gemm_config(setting: GemmSetting, capability: int):
    from quack.gemm_config import GemmConfig

    return GemmConfig(
        tile_m=setting.tile_m,
        tile_n=setting.tile_n,
        pingpong=False,
        is_dynamic_persistent=True,
        cluster_m=setting.cluster_m,
        cluster_n=setting.cluster_n,
        cluster_k=1,
        swap_ab=setting.swap_ab,
        max_swizzle_size=8,
        device_capacity=capability,
    )


_layout_observer: ContextVar[Callable[[str, Tensor, Tensor, Tensor, Tensor | None, Tensor | None], None] | None] = (
    ContextVar("quack_layout_observer", default=None)
)


def _gemm(
    a: Tensor, b: Tensor, out: Tensor, *, cu_seqlens_m: Tensor | None = None, cu_seqlens_k: Tensor | None = None
) -> None:
    """quack's GEMM with the pinned setting, called through the function behind its autotuner."""
    require_sm100(a.device)
    observer = _layout_observer.get()
    if observer is not None:
        observer("gemm", a, b, out, cu_seqlens_m, cu_seqlens_k)
    from quack.gemm_interface import gemm_tuned

    _disable_pdl()
    _compile_without_disk_cache()
    capability = torch.cuda.get_device_capability(a.device)[0]
    setting = _SETTINGS["varlen_m" if cu_seqlens_m is not None else "varlen_k"]
    gemm_tuned.fn(
        a,
        b,
        out,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        dynamic_scheduler=True,
        config=_gemm_config(setting, capability),
    )


def _cu_seqlens(offs: Tensor) -> Tensor:  # [E] int32 group ends -> [E+1] int32 starting at 0
    return torch.cat([offs.new_zeros(1), offs.to(torch.int32)])


@torch.library.custom_op("cosmos::quack_grouped_mm", mutates_args=())
def quack_grouped_mm(a: Tensor, b: Tensor, offs: Tensor) -> Tensor:  # [P,K], [E,K,N], [E] -> [P,N]
    out = a.new_empty(a.shape[0], b.shape[-1])  # [P,N]
    _gemm(a, b, out, cu_seqlens_m=_cu_seqlens(offs))
    return out


@quack_grouped_mm.register_fake
def _(a: Tensor, b: Tensor, offs: Tensor) -> Tensor:
    return a.new_empty(a.shape[0], b.shape[-1])


def _wgrad_buffer(a: Tensor, dout: Tensor, num_groups: int, k_major: bool) -> Tensor:  # [E,K,N]
    if k_major:  # stored [E,N,K], like the output-first expert weights (``gate_up_proj.mT``)
        return a.new_empty(num_groups, dout.shape[1], a.shape[1]).mT
    return a.new_empty(num_groups, a.shape[1], dout.shape[1])


@torch.library.custom_op("cosmos::quack_grouped_mm_wgrad", mutates_args=())
def quack_grouped_mm_wgrad(a: Tensor, dout: Tensor, offs: Tensor, num_groups: int, k_major: bool) -> Tensor:  # [E,K,N]
    """Weight gradient laid out like the weight (``k_major``: K contiguous), so autograd's
    AccumulateGrad can take it as the parameter's ``.grad`` without a full-size layout copy."""
    db = _wgrad_buffer(a, dout, num_groups, k_major)
    _gemm(a.t(), dout, db, cu_seqlens_k=_cu_seqlens(offs))
    return db


@quack_grouped_mm_wgrad.register_fake
def _(a: Tensor, dout: Tensor, offs: Tensor, num_groups: int, k_major: bool) -> Tensor:
    return _wgrad_buffer(a, dout, num_groups, k_major)


def _setup_context(ctx, inputs, output) -> None:
    a, b, offs = inputs
    ctx.save_for_backward(a, b, offs)


def _backward(ctx, dout: Tensor):
    a, b, offs = ctx.saved_tensors
    dout = dout.contiguous()  # [P,N]
    da = db = None
    if ctx.needs_input_grad[0]:
        da = quack_grouped_mm(dout, b.transpose(-2, -1), offs)  # [P,K]
    if ctx.needs_input_grad[1]:
        k_major = b.stride(-2) == 1 and b.stride(-1) != 1
        db = quack_grouped_mm_wgrad(a, dout, offs, b.shape[0], k_major)  # [E,K,N], strided like b
    return da, db, None


quack_grouped_mm.register_autograd(_backward, setup_context=_setup_context)

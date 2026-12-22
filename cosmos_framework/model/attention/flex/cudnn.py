# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Compile-compatible cuDNN interval attention for the packed multiview GEN stream.

Build a plan once outside the decoder and share it between layers with the same
post-context-parallel head geometry. Native forward/backward are opaque operators:
the cuDNN Python wrappers inspect tensor addresses and cannot themselves be traced.
Only first-order differentiation is supported.

Inductor excludes these operators from automatic CUDA graphs because a new CPU
handle can select different native plan pointers without changing tensor shapes.
Surrounding decoder operations remain eligible for CUDA graph partitioning.

Plans belong to their CPU handle's *storage*, including saved autograd aliases.
The weak registry therefore cannot retain old batches, while deleting the Python
plan after forward does not release memory needed by backward. A manually captured
CUDA graph must retain the plan for as long as that graph can be replayed.
"""

import itertools
import sys
import weakref
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from types import ModuleType
from typing import Any

import torch
from packaging.version import Version

# Compute capabilities cudnn.flex_attention ships kernels for: its kernels/ package holds only
# sm90 and sm100 code (runtime.arch.SUPPORTED_ARCHES), with no SM8x kernel.
FLEX_CUDNN_CAPABILITIES: tuple[tuple[int, int], ...] = ((9, 0), (10, 0), (10, 3))

_INSTALL_HINT = (
    "flex_cudnn requires nvidia-cudnn-frontend>=1.32.0 and nvidia-cutlass-dsl>=4.8.0 "
    "(tested with 1.32.0 and 4.8.1). Install them in the Python environment before importing attention libraries."
)


@cache
def _native_modules() -> tuple[ModuleType, ModuleType]:
    """Load optional native dependencies only when this backend is selected."""
    try:
        if Version(version("nvidia-cudnn-frontend")) < Version("1.32.0"):
            raise ImportError(_INSTALL_HINT)
        if Version(version("nvidia-cutlass-dsl")) < Version("4.8.0"):
            raise ImportError(_INSTALL_HINT)
        api = import_module("cudnn.flex_attention")
        execution = import_module("cudnn.flex_attention.execution")
    except (ImportError, PackageNotFoundError) as error:
        raise ImportError(f"{_INSTALL_HINT} Native import failed: {error}") from error
    return api, execution


def flex_cudnn_unavailable_reason(device: torch.device) -> str | None:
    """Explain unavailable dependencies/hardware without compiling a mask or kernel."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return "flex_cudnn requires a CUDA device"
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) not in FLEX_CUDNN_CAPABILITIES:
        return f"flex_cudnn supports SM90, SM100, and SM103; got SM{major}{minor}"
    try:
        _native_modules()
    except ImportError as error:
        return str(error)
    return None


@dataclass
class _Runtime:
    native_plan: Any
    deterministic_backward: bool


class _PlanHandleStorage(bytearray):
    """torch.frombuffer retains this owner even when only a tensor alias survives."""

    runtime: _Runtime


_RUNTIMES: weakref.WeakValueDictionary[int, _Runtime] = weakref.WeakValueDictionary()
_NEXT_PLAN_ID = itertools.count()


@dataclass(frozen=True)
class FlexCudnnPlan:
    """Immutable per-pack native topology, reachable through its storage-owning handle.

    Do not clone, serialize, or move the handle: its identity is local to this process.
    Changing a batch produces a new handle value with the same tensor metadata, so
    it does not introduce a Python plan-id specialization into the compiled decoder.
    """

    handle: torch.Tensor  # [1] int64 on CPU
    q_seq_len: int
    kv_seq_len: int


def _register_plan(
    native_plan: Any, q_seq_len: int, kv_seq_len: int, *, deterministic_backward: bool = False
) -> FlexCudnnPlan:
    identifier = next(_NEXT_PLAN_ID)
    runtime = _Runtime(native_plan=native_plan, deterministic_backward=deterministic_backward)
    storage = _PlanHandleStorage(identifier.to_bytes(8, byteorder=sys.byteorder, signed=True))
    storage.runtime = runtime
    _RUNTIMES[identifier] = runtime
    handle = torch.frombuffer(storage, dtype=torch.int64)  # [1] on CPU
    return FlexCudnnPlan(handle=handle, q_seq_len=q_seq_len, kv_seq_len=kv_seq_len)


def _runtime(handle: torch.Tensor) -> _Runtime:  # handle: [1] CPU int64
    runtime = _RUNTIMES.get(int(handle.item()))
    if runtime is None:
        raise RuntimeError(
            "The cuDNN Flex plan has expired; use the original plan handle, not a cloned or loaded tensor."
        )
    return runtime


def create_flex_cudnn_plan(
    endpoints: torch.Tensor,  # [1,F,Q] contiguous CUDA int32; F is odd
    *,
    kv_seq_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    deterministic_backward: bool = False,
) -> FlexCudnnPlan:
    """Compile fixed B=1 visibility endpoints before entering compiled decoder layers.

    Each query admits ``[0,F0) U [F1,F2) U ...`` in the global packed key stream.
    Planning reads only Q/K/V geometry, so expanded tiny tensors describe a large
    pack without allocating dummy Q/K/V activations. The native plan owns its
    compiled topology and does not depend on these tensors or the endpoint input.
    The handle also pins the backward reduction mode across recomputation and saved-tensor aliases.
    """
    api, _ = _native_modules()
    q_seq_len = endpoints.shape[-1]
    q_sample = torch.empty((1, 1, num_q_heads, head_dim), dtype=dtype, device=endpoints.device)  # [1,1,Hq,D]
    kv_sample = torch.empty((1, 1, num_kv_heads, head_dim), dtype=dtype, device=endpoints.device)  # [1,1,Hkv,D]
    q_geometry = q_sample.expand(1, q_seq_len, num_q_heads, head_dim)  # [1,Q,Hq,D]
    kv_geometry = kv_sample.expand(1, kv_seq_len, num_kv_heads, head_dim)  # [1,K,Hkv,D]
    native_plan = api.create_mask_plan(endpoints, q_geometry, kv_geometry, kv_geometry, build_backward=True)
    return _register_plan(native_plan, q_seq_len, kv_seq_len, deterministic_backward=deterministic_backward)


@torch.library.custom_op(
    "cosmos3_flex_cudnn::flex_cudnn_fwd",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.cudagraph_unsafe,),
)
def _native_forward(
    q: torch.Tensor,  # [1,Q,Hq,D]
    k: torch.Tensor,  # [1,K,Hkv,D]
    v: torch.Tensor,  # [1,K,Hkv,D]
    handle: torch.Tensor,  # [1] CPU int64
) -> tuple[torch.Tensor, torch.Tensor]:  # [1,Q,Hq,D], [1,Hq,Q] FP32
    _, execution = _native_modules()
    out, lse, _ = execution._flex_attention_forward(
        q, k, v, mask_plan=_runtime(handle).native_plan, return_lse=True
    )  # [1,Q,Hq,D], [1,Hq,Q], None
    return out, lse


@_native_forward.register_fake
def _forward_fake(
    q: torch.Tensor,  # [1,Q,Hq,D]
    k: torch.Tensor,  # [1,K,Hkv,D]
    v: torch.Tensor,  # [1,K,Hkv,D]
    handle: torch.Tensor,  # [1] CPU int64
) -> tuple[torch.Tensor, torch.Tensor]:  # [1,Q,Hq,D], [1,Hq,Q] FP32
    out = q.new_empty((*q.shape[:-1], v.shape[-1]))  # [1,Q,Hq,D]
    lse = q.new_empty((q.shape[0], q.shape[2], q.shape[1]), dtype=torch.float32)  # [1,Hq,Q]
    return out, lse


@torch.library.custom_op(
    "cosmos3_flex_cudnn::flex_cudnn_bwd",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.cudagraph_unsafe,),
)
def _native_backward(
    q: torch.Tensor,  # [1,Q,Hq,D]
    k: torch.Tensor,  # [1,K,Hkv,D]
    v: torch.Tensor,  # [1,K,Hkv,D]
    out: torch.Tensor,  # [1,Q,Hq,D]
    dout: torch.Tensor,  # [1,Q,Hq,D]
    lse: torch.Tensor,  # [1,Hq,Q]
    handle: torch.Tensor,  # [1] CPU int64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # [1,Q,Hq,D], [1,K,Hkv,D], [1,K,Hkv,D]
    _, execution = _native_modules()
    dout = dout.contiguous()  # [1,Q,Hq,D]
    runtime = _runtime(handle)
    dq, dk, dv = execution._flex_attention_backward(
        q, k, v, out, dout, lse, mask_plan=runtime.native_plan, deterministic=runtime.deterministic_backward
    )  # [1,Q,Hq,D], [1,K,Hkv,D], [1,K,Hkv,D]
    return dq, dk, dv


@_native_backward.register_fake
def _backward_fake(
    q: torch.Tensor,  # [1,Q,Hq,D]
    k: torch.Tensor,  # [1,K,Hkv,D]
    v: torch.Tensor,  # [1,K,Hkv,D]
    out: torch.Tensor,  # [1,Q,Hq,D]
    dout: torch.Tensor,  # [1,Q,Hq,D]
    lse: torch.Tensor,  # [1,Hq,Q]
    handle: torch.Tensor,  # [1] CPU int64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # [1,Q,Hq,D], [1,K,Hkv,D], [1,K,Hkv,D]
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)  # [1,Q,Hq,D], [1,K,Hkv,D], [1,K,Hkv,D]


def _setup_context(ctx: Any, inputs: tuple[torch.Tensor, ...], output: tuple[torch.Tensor, torch.Tensor]) -> None:
    q, k, v, handle = inputs  # [1,Q,Hq,D], [1,K,Hkv,D], [1,K,Hkv,D], [1]
    out, lse = output  # [1,Q,Hq,D], [1,Hq,Q]
    ctx.save_for_backward(q, k, v, out, lse, handle)
    ctx.mark_non_differentiable(lse)


def _autograd_backward(
    ctx: Any,
    dout: torch.Tensor,  # [1,Q,Hq,D]
    dlse: torch.Tensor | None,  # [1,Hq,Q] non-differentiable
) -> tuple[torch.Tensor | None, ...]:
    q, k, v, out, lse, handle = ctx.saved_tensors  # [1,Q,Hq,D], [1,K,Hkv,D], [1,K,Hkv,D], [1,Q,Hq,D], [1,Hq,Q], [1]
    dq, dk, dv = _native_backward(q, k, v, out, dout, lse, handle)  # [1,Q,Hq,D], [1,K,Hkv,D], [1,K,Hkv,D]
    return dq, dk, dv, None


torch.library.register_autograd("cosmos3_flex_cudnn::flex_cudnn_fwd", _autograd_backward, setup_context=_setup_context)


def flex_cudnn_attention(
    q: torch.Tensor,  # [1,Q,Hq,D]
    k: torch.Tensor,  # [1,K,Hkv,D]
    v: torch.Tensor,  # [1,K,Hkv,D]
    plan: FlexCudnnPlan,
) -> torch.Tensor:  # [1,Q,Hq,D]
    """Run one masked GEN pass without gathering or duplicating its key/value tokens."""
    out, _ = _native_forward(q, k, v, plan.handle)  # [1,Q,Hq,D], [1,Hq,Q]
    return out


# Learnable attention sinks (one logit per query head, no value) add ``exp(sink_h)`` to every
# softmax denominator. With ``lse`` the kernel's log-sum-exp over the visible keys, the sink
# softmax is the plain one renormalized by ``lse' = logaddexp(lse, sink)``:
#     p'_ij = exp(s_ij - lse'_i),   out'_i = out_i * exp(lse_i - lse'_i).
# The native backward recomputes probabilities as ``exp(s - lse)`` and its row term as
# ``rowsum(dout * out)``, so handing it ``(out', lse')`` yields the exact sink-softmax dq/dk/dv;
# the sink logit's own gradient is ``-sum_i exp(sink - lse'_i) * rowsum(dout_i * out'_i)``.
# Only the native kernels are opaque operators. The renormalization and the sink gradient are
# ordinary tensor operations, so a compiled decoder fuses each into a few Inductor kernels (as
# an opaque op body they ran as separate eager kernels, upcasting the whole output to fp32).
# The native forward is the plain ``flex_cudnn_fwd`` op, which the default ``save_ops_regex``
# saves under selective activation checkpointing; the cheap renormalization is recomputed.
def _sink_renormalize(
    out: torch.Tensor,  # [1,Q,Hq,D]
    lse: torch.Tensor,  # [1,Hq,Q] FP32
    sinks: torch.Tensor,  # [Hq]
) -> tuple[torch.Tensor, torch.Tensor]:  # [1,Q,Hq,D], [1,Hq,Q] FP32
    sink_lse = torch.logaddexp(lse, sinks.to(torch.float32).view(1, -1, 1))  # [1,Hq,Q]
    scale = torch.exp(lse - sink_lse).transpose(1, 2).unsqueeze(-1)  # [1,Q,Hq,1]
    return (out.to(torch.float32) * scale).to(out.dtype), sink_lse  # [1,Q,Hq,D], [1,Hq,Q]


class _FlexCudnnSinkAttention(torch.autograd.Function):
    """Native masked attention renormalized by the sinks, with the native backward on ``(out', lse')``."""

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,  # [1,Q,Hq,D]
        k: torch.Tensor,  # [1,K,Hkv,D]
        v: torch.Tensor,  # [1,K,Hkv,D]
        sinks: torch.Tensor,  # [Hq]
        handle: torch.Tensor,  # [1] CPU int64
    ) -> torch.Tensor:  # [1,Q,Hq,D]
        out, lse = _native_forward(q, k, v, handle)  # [1,Q,Hq,D], [1,Hq,Q]
        out, sink_lse = _sink_renormalize(out, lse, sinks)  # [1,Q,Hq,D], [1,Hq,Q]
        ctx.save_for_backward(q, k, v, sinks, out, sink_lse, handle)
        return out

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # dout: [1,Q,Hq,D]
        q, k, v, sinks, out, sink_lse, handle = ctx.saved_tensors
        dq, dk, dv = _native_backward(q, k, v, out, dout, sink_lse, handle)  # [1,Q,Hq,D], [1,K,Hkv,D], [1,K,Hkv,D]
        row_term = (dout.to(torch.float32) * out.to(torch.float32)).sum(dim=-1).transpose(1, 2)  # [1,Hq,Q]
        sink_probability = torch.exp(sinks.to(torch.float32).view(1, -1, 1) - sink_lse)  # [1,Hq,Q]
        dsinks = -(sink_probability * row_term).sum(dim=(0, 2))  # [Hq]
        return dq, dk, dv, dsinks.to(sinks.dtype), None


def flex_cudnn_attention_with_sinks(
    q: torch.Tensor,  # [1,Q,Hq,D]
    k: torch.Tensor,  # [1,K,Hkv,D]
    v: torch.Tensor,  # [1,K,Hkv,D]
    plan: FlexCudnnPlan,
    sinks: torch.Tensor,  # [Hq]
) -> torch.Tensor:  # [1,Q,Hq,D]
    """Masked attention whose softmax denominators include one learnable logit per query head.

    ``sinks`` holds the logits of the heads present in ``q`` (a context-parallel head shard
    passes its own slice). Every query must see at least one key, which a causal mask
    guarantees by admitting the query's own position.
    """
    if sinks.shape != (q.shape[2],):
        raise ValueError(f"Expected one sink logit per query head, got {tuple(sinks.shape)} for {q.shape[2]} heads")
    return _FlexCudnnSinkAttention.apply(q, k, v, sinks, plan.handle)  # [1,Q,Hq,D]

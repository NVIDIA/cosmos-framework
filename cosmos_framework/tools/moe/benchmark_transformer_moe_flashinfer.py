# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Single-GPU Qwen- and simplified-DeepSeek-style MoE block benchmark.

README
======

This benchmark models a local MoE block with static synthetic routing. It
reports separate router and MoE-compute timings, then extrapolates each result
across ``--num-layers``. The router is BF16 in every experiment; its output is
not connected to the fixed uniform/skewed routes used by MoE compute.

Timed paths
-----------

    router (timed separately)
        inputs [S,D]
        score projection
        Qwen or simplified DeepSeek sigmoid top-k
        expert IDs and weights [S,K]

    moe_compute
        inputs [S,D]
        RMSNorm
        static uniform/skewed dispatch
        native PyTorch: per-expert gather -> SwiGLU -> weighted scatter, or Qwen grouped-MM
            or FlashInfer: CUTLASS (BF16/NVFP4) or CuTeDSL MegaMoE (BF16)
        add shared SwiGLU FFN output
        add original inputs [S,D]
        output [S,D]

The router output intentionally does not drive ``moe_compute``: static routes
let the benchmark control uniform versus skewed load without trained weights.

CUTLASS versus CuTeDSL MegaMoE BF16 on SM100 (B200/GB200):

    python -m cosmos_framework.tools.moe.benchmark_transformer_moe_flashinfer \
        --flashinfer-backends cutlass cutedsl --methods bf16 --no-native \
        --hidden-sz 2048 --expert-ffn 768 --shared-ffn 768 --num-experts 128 \
        --topk 8 --num-tokens 3510 --csv flashinfer_backends.csv

Both FlashInfer paths default to eager BF16 norm/shared/residual operations and
the same seeded weights, inputs and routes. --compile affects native PyTorch;
--compile-cutedsl compiles the complete CuTeDSL block through its custom operator.
Both use torch.compile(fullgraph=True, dynamic=False). CUTLASS stays eager.
MegaMoE includes staging and top-k reduction; packing/JIT are excluded.
Timings default to ordinary CUDA events. --cuda-graph measures captured replay
and validates the replayed output against the pre-capture backend result.
--wall-iters adds separate synchronized caller-visible block timings, including
Python submission and synchronization. Neither is model E2E inference latency.
MegaMoE uses the private SM100 API pinned by its custom adapter;
the CUTLASS-only path does not import that API. --flashinfer-cutlass remains
a compatible shorthand for including the cutlass backend.

Fullgraph comparison against the repository's Qwen grouped-MM baseline:

    PYTHONPATH=. MEGA_NO_DIST=1 python -m cosmos_framework.tools.moe.benchmark_transformer_moe_flashinfer \
        --methods bf16 --native-backend grouped_mm --compile \
        --flashinfer-backends cutedsl --compile-cutedsl --cuda-graph --wall-iters 20 \
        --hidden-sz 2048 --expert-ffn 768 --shared-ffn 768 --num-experts 128 --topk 8 \
        --token-counts 540 3510 8280 --repeats 3 --output build/fused_moe/fullgraph.json

All MoE timings include RMSNorm, optional shared SwiGLU, and residual. There is
no expert-only timing mode; isolated routed outputs are checked only for correctness
so the residual cannot hide expert errors. The router is timed separately, always
eager and without graph replay. Dense mode retains its original norm + FFN scope.
--native-backend per_expert preserves the original native quantization benchmark.
--native-backend grouped_mm uses the repository Qwen experts with those same weights
and fixed routes (BF16 only). Historical standalone MegaMoE results used different
synthetic distributions and must be remeasured for comparison in this harness.
CuTeDSL source pin: FlashInfer a31c72523ae37d82fd657de36ce2b35156c3c559.

FlashInfer installation
-----------------------

Thor NVFP4 support requires FlashInfer 0.7.0rc3 or newer. Install it in the
same container that runs the benchmark:

    python -m pip install --no-build-isolation 'flashinfer-python[cu13]==0.7.0rc3'

When using a source checkout for CuTeDSL, initialize its pinned CUTLASS, CCCL,
and spdlog submodules as well: the CUTLASS backend needs those headers for JIT.

Sample runs
-----------

Native PyTorch, with static torch.compile:

    PYTHONPATH=. python -m cosmos_framework.tools.moe.benchmark_transformer_moe_flashinfer \
        --compile --num-tokens 3200 --hidden-sz 1536 --expert-ffn 1024 \
        --shared-ffn 1024 --num-experts 32 --topk 4 --num-layers 24 \
        --router-type deepseekv3 --methods bf16 mxfp8 nvfp4 --csv native_moe.csv

FlashInfer BF16 and NVFP4, selected through the single ``--flashinfer-cutlass``
flag. ``mxfp8`` remains a native-PyTorch-only method:

    PYTHONPATH=. python -m cosmos_framework.tools.moe.benchmark_transformer_moe_flashinfer \
        --router-type deepseekv3 --routing-patterns uniform --methods bf16 nvfp4 \
        --flashinfer-cutlass --hidden-sz 1536 --expert-ffn 1024 --shared-ffn 1024 \
        --num-experts 32 --topk 4 --num-tokens 3200 --num-layers 24 \
        --warmup-iters 20 --measure-iters 100 --csv flashinfer_moe.csv

The first FlashInfer NVFP4 invocation may JIT compile CUTLASS artifacts and
therefore take substantially longer than the steady-state timed iterations.

Nsight Systems capture
----------------------

Capture one steady-state FlashInfer NVFP4 MoE iteration with Thor SoC and GPU
metrics:

    nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi --capture-range-end=stop \
        --soc-metrics=true --soc-metrics-set=t264 --soc-metrics-frequency=10000 \
        --gpu-metrics-devices=all --force-overwrite=true -o flashinfer_nvfp4_soc \
        env PYTHONPATH=. python -m cosmos_framework.tools.moe.benchmark_transformer_moe_flashinfer \
        --router-type deepseekv3 --routing-patterns uniform --methods nvfp4 \
        --flashinfer-cutlass --hidden-sz 1536 --expert-ffn 1024 --shared-ffn 1024 \
        --num-experts 32 --topk 4 --num-tokens 3200 --num-layers 24 \
        --nsys-profile --nsys-profile-method nvfp4 \
        --nsys-profile-operation flashinfer_cutlass_moe \
        --nsys-profile-iters 1 --warmup-iters 20 --measure-iters 1
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated, Any, Literal

import torch
import torch.nn.functional as F
import tyro
from torch import nn

from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
from cosmos_framework.runtime.transforms.quantization import apply_quantization_inplace

Precision = Literal["bf16", "mxfp8", "nvfp4"]
RouterType = Literal["qwen", "deepseekv3"]
RoutingPattern = Literal["uniform", "skewed"]
FlashInferBackend = Literal["cutlass", "cutedsl"]
ProfileOperation = Literal["moe_compute", "flashinfer_cutlass_moe", "flashinfer_cutedsl_moe"]


class RMSNorm(nn.Module):
    """RMSNorm with a learned scale and no bias."""

    def __init__(self, hidden_sz: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_sz, dtype=torch.bfloat16))  # [D]
        self.eps = eps

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # inputs: [S,D], returns: [S,D]
        variance = inputs.float().square().mean(dim=-1, keepdim=True)  # [S,1]
        normalized = inputs * torch.rsqrt(variance + self.eps).to(inputs.dtype)  # [S,D]
        return normalized * self.weight  # [S,D]


class SwiGLU(nn.Module):
    """Bias-free SwiGLU FFN used for dense, shared, and routed experts."""

    def __init__(self, hidden_sz: int, intermediate_sz: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_sz, intermediate_sz, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(hidden_sz, intermediate_sz, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(intermediate_sz, hidden_sz, bias=False, dtype=torch.bfloat16)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # inputs: [S,D], returns: [S,D]
        gate = self.gate_proj(inputs)  # [S,I]
        up = self.up_proj(inputs)  # [S,I]
        fused = F.silu(gate) * up  # [S,I]
        return self.down_proj(fused)  # [S,D]


class QwenRouter(nn.Module):
    """Qwen-style learned score projection, softmax, top-k, and optional renormalization."""

    def __init__(self, hidden_sz: int, num_experts: int, topk: int, normalize_topk_weights: bool) -> None:
        super().__init__()
        self.proj: nn.Linear = nn.Linear(hidden_sz, num_experts, bias=False, dtype=torch.bfloat16)
        self.topk: int = topk
        self.normalize_topk_weights: bool = normalize_topk_weights

    def forward(
        self, inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:  # inputs: [S,D], returns: weights/ids [S,K]
        logits = self.proj(inputs)  # [S,E]
        probabilities = logits.float().softmax(dim=-1).to(inputs.dtype)  # [S,E]
        weights, expert_ids = probabilities.topk(self.topk, dim=-1)  # [S,K], [S,K]
        if self.normalize_topk_weights:
            weights = weights / weights.sum(dim=-1, keepdim=True)  # [S,K]
        return weights, expert_ids  # [S,K], [S,K]


class DeepSeekV3Router(nn.Module):
    """Supported non-grouped DeepSeek-style sigmoid router: sigmoid scores followed by top-k."""

    def __init__(self, hidden_sz: int, num_experts: int, topk: int) -> None:
        super().__init__()
        self.proj: nn.Linear = nn.Linear(hidden_sz, num_experts, bias=False, dtype=torch.bfloat16)
        self.topk: int = topk

    def forward(
        self, inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:  # inputs: [S,D], returns: weights/ids [S,K]
        scores = self.proj(inputs).float().sigmoid().to(inputs.dtype)  # [S,E]
        weights, expert_ids = scores.topk(self.topk, dim=-1)  # [S,K], [S,K]
        return weights, expert_ids  # [S,K], [S,K]


class ExpertRoute(nn.Module):
    """Static token indices and routing weights for one local routed expert."""

    def __init__(self, token_ids: torch.Tensor, weights: torch.Tensor) -> None:  # token_ids/weights: [M]
        super().__init__()
        self.register_buffer("token_ids", token_ids)
        self.register_buffer("weights", weights)


class PyTorchMoe(nn.Module):
    """Single-GPU MoE compute with fixed synthetic dispatch for controlled benchmarks.

    This module has no router: callers supply precomputed route IDs and weights
    to hold uniform or skewed expert load constant. All experts execute locally
    on one GPU; expert-parallel placement and communication are not modeled.
    """

    def __init__(
        self,
        hidden_sz: int,
        expert_ffn: int,
        shared_ffn: int,
        routes: list[ExpertRoute],
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(hidden_sz)
        self.experts = nn.ModuleList(SwiGLU(hidden_sz, expert_ffn) for _ in routes)
        self.routes = nn.ModuleList(routes)
        self.shared = SwiGLU(hidden_sz, shared_ffn) if shared_ffn > 0 else None

    def routed_forward(self, normalized: torch.Tensor) -> torch.Tensor:  # [S,D] -> [S,D]
        # Each fixed route maps one local expert to token rows and routing weights.
        # Gather those rows, evaluate that expert, and scatter-add its weighted
        # outputs back to their token positions. forward then adds the optional
        # shared FFN output and the original input residual.
        routed_output = normalized.new_zeros(normalized.shape)  # [S,D]
        for expert, route in zip(self.experts, self.routes, strict=True):
            expert_inputs = normalized.index_select(0, route.token_ids)  # [M,D]
            expert_output = expert(expert_inputs)  # [M,D]
            weighted_output = expert_output * route.weights.unsqueeze(-1)  # [M,D]
            routed_output.index_add_(0, route.token_ids, weighted_output)  # [S,D]
        return routed_output  # [S,D]

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # [S,D] -> [S,D]
        normalized = self.norm(inputs)  # [S,D]
        routed_output = self.routed_forward(normalized)  # [S,D]
        if self.shared is not None:
            shared_output = self.shared(normalized)  # [S,D]
            routed_output = routed_output + shared_output  # [S,D]
        return inputs + routed_output  # [S,D]


class FlashInferMoE(nn.Module):
    """One unified FlashInfer ``MoELayer`` adapter for BF16 and NVFP4 routed experts.

    The routed experts use FlashInfer CUTLASS. RMSNorm, the optional shared
    SwiGLU FFN, and residual addition stay in BF16 PyTorch, matching
    ``PyTorchMoe``. ``method`` selects the CUTLASS backend and its weight and
    activation formats; both methods use the same prepared-weight and forward
    flow below.
    """

    @staticmethod
    def _pack_bf16_swiglu_expert_weights(experts: nn.ModuleList) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack canonical PyTorch SwiGLU weights into FlashInfer CUTLASS layouts."""
        up_weights = torch.stack([expert.up_proj.weight for expert in experts])  # [E,I,D]
        gate_weights = torch.stack([expert.gate_proj.weight for expert in experts])  # [E,I,D]
        gemm1_weights = torch.cat((up_weights, gate_weights), dim=1)  # [E,2I,D]
        gemm2_weights = torch.stack([expert.down_proj.weight for expert in experts])  # [E,D,I]
        return gemm1_weights, gemm2_weights  # [E,2I,D], [E,D,I]

    @staticmethod
    def _routes_to_topk(
        routes: list[ExpertRoute],
        num_tokens: int,
        topk: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert fixed per-expert routes to FlashInfer's per-token top-k layout."""
        topk_ids = torch.empty((num_tokens, topk), device="cuda", dtype=torch.int32)  # [S,K]
        topk_weights = torch.empty((num_tokens, topk), device="cuda", dtype=torch.float32)  # [S,K]
        fill_counts = torch.zeros(num_tokens, device="cuda", dtype=torch.long)  # [S]
        for expert_id, route in enumerate(routes):
            positions = fill_counts.index_select(0, route.token_ids)  # [M]
            topk_ids[route.token_ids, positions] = expert_id  # [S,K]
            topk_weights[route.token_ids, positions] = route.weights.float()  # [S,K]
            increments = torch.ones_like(route.token_ids)  # [M]
            fill_counts.index_add_(0, route.token_ids, increments)  # [S]
        if not bool(torch.all(fill_counts == topk).item()):  # []
            raise RuntimeError("Synthetic routes do not assign exactly topk experts to every token")
        return topk_ids, topk_weights  # [S,K], [S,K]

    def __init__(
        self,
        reference: PyTorchMoe,
        routes: list[ExpertRoute],
        num_tokens: int,
        topk: int,
        hidden_sz: int,
        expert_ffn: int,
        method: Precision,
    ) -> None:
        super().__init__()
        if method not in {"bf16", "nvfp4"}:
            raise ValueError(f"FlashInfer CUTLASS does not implement method={method}")
        if method == "nvfp4" and (hidden_sz % 16 != 0 or expert_ffn % 16 != 0):
            raise ValueError("FlashInfer CUTLASS NVFP4 requires hidden_sz and expert_ffn divisible by 16")
        try:
            from flashinfer.fused_moe import (
                BackendOptions,
                CutlassBf16Config,
                CutlassNvfp4Config,
                ExecutionConfig,
                ExpertConfig,
                MoEActivationPack,
                MoELayer,
                MoEWeightPack,
                QuantFormat,
                RoutingConfig,
            )
            from flashinfer.fused_moe import (
                MoEConfig as FlashInferMoEConfig,
            )
            from flashinfer.fused_moe import (
                QuantConfig as FlashInferQuantConfig,
            )
            from flashinfer.fused_moe import (
                SwiGLU as FlashInferSwiGLU,
            )
        except ImportError as error:
            raise RuntimeError(
                "FlashInfer BF16/NVFP4 MoE requires FlashInfer 0.7.0rc3 or newer. Install with "
                "`python -m pip install --no-build-isolation 'flashinfer-python[cu13]==0.7.0rc3'`."
            ) from error

        self.hidden_sz: int = hidden_sz
        self.expert_ffn: int = expert_ffn
        self.num_tokens: int = num_tokens
        self.num_experts: int = len(routes)
        self.topk: int = topk
        self.method: Precision = method
        self.norm: RMSNorm = reference.norm
        self.shared: SwiGLU | None = reference.shared
        self._activation_pack_type: Callable[..., Any] = MoEActivationPack
        gemm1_weights, gemm2_weights = self._pack_bf16_swiglu_expert_weights(reference.experts)  # [E,2I,D], [E,D,I]
        topk_ids, topk_weights = self._routes_to_topk(routes, self.num_tokens, self.topk)  # [S,K], [S,K]
        self.topk_ids: torch.Tensor
        self.topk_weights: torch.Tensor
        self.register_buffer("topk_ids", topk_ids)
        self.register_buffer("topk_weights", topk_weights)

        activation = FlashInferSwiGLU()
        if self.method == "bf16":
            backend_config: Any = CutlassBf16Config()
            quant_config = FlashInferQuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16)
            backend_key = "cutlass_bf16"
        else:
            backend_config = CutlassNvfp4Config()
            quant_config = FlashInferQuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4)
            backend_key = "cutlass_nvfp4"
        flashinfer_config = FlashInferMoEConfig(
            routing=RoutingConfig(num_experts=self.num_experts, top_k=self.topk),
            quant=quant_config,
            experts=ExpertConfig(intermediate_size=self.expert_ffn, local_num_experts=self.num_experts),
            activation=activation,
            backend=BackendOptions(candidates=(backend_config,)),
            execution=ExecutionConfig(tune_max_num_tokens=self.num_tokens),
        )
        weight_view = backend_config.prepare_weights(  # backend-specific prepared expert weights
            gemm1_weights,
            gemm2_weights,
            num_local_experts=self.num_experts,
            hidden_size=self.hidden_sz,
            intermediate_size=self.expert_ffn,
            activation=activation,
        )
        self._moe_layer: Callable[[Any, Any], torch.Tensor | list[torch.Tensor]] = MoELayer(flashinfer_config)
        self._weight_pack: Any = MoEWeightPack()
        self._weight_pack.prepare_for(backend_key, weight_view)
        # Use explicit NVFP4 activation packing when exposed by the backend;
        # otherwise preserve the existing BF16 activation input path.
        self._prepare_activations: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = (
            getattr(backend_config, "prepare_activations", None) if method == "nvfp4" else None
        )

    def routed_forward(self, normalized: torch.Tensor) -> torch.Tensor:  # [S,D] -> [S,D]
        hidden_states = normalized  # [S,D]
        hidden_scales = None
        if self._prepare_activations is not None:
            hidden_states, hidden_scales = self._prepare_activations(normalized)  # [S,D/2], [S,D/16]
        activation_pack = self._activation_pack_type(
            hidden_states_q=hidden_states,
            hidden_states_scale=hidden_scales,
            topk_ids=self.topk_ids,
            topk_weights=self.topk_weights,
        )
        routed_output = self._moe_layer(activation_pack, self._weight_pack)  # [S,D] or [[S,D]]
        if isinstance(routed_output, list):
            if not routed_output:
                raise RuntimeError("FlashInfer CUTLASS MoE returned no outputs")
            routed_output = routed_output[0]  # [S,D]
        return routed_output  # [S,D]

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # [S,D] -> [S,D]
        normalized = self.norm(inputs)  # [S,D]
        routed_output = self.routed_forward(normalized)  # [S,D]
        if self.shared is not None:
            shared_output = self.shared(normalized)  # [S,D]
            routed_output = routed_output + shared_output  # [S,D]
        return inputs + routed_output  # [S,D]

    def close(self) -> None:
        """CUTLASS has no explicit per-adapter workspace handle to release."""


class FlashInferCuteDSLMoE(FlashInferMoE):
    """SM100 BF16 CuTeDSL MegaMoE with the same outer block as CUTLASS.

    Weight conversion and JIT compilation happen once before timing. Each
    routed call includes input/route staging and the separate top-k reduction.
    This uses the pinned private API supported by flashinfer_cutedsl_moe.py.
    """

    _buffer: Any
    _handle: int
    _kernel: Callable[..., torch.Tensor]
    _release: Callable[[int], None]
    w1: torch.Tensor
    w2: torch.Tensor

    def __init__(
        self,
        reference: PyTorchMoe,
        routes: list[ExpertRoute],
        num_tokens: int,
        topk: int,
        hidden_sz: int,
        expert_ffn: int,
        method: Precision,
    ) -> None:
        nn.Module.__init__(self)
        if method != "bf16" or torch.cuda.get_device_capability() != (10, 0):
            raise ValueError("MegaMoE in this harness requires BF16 on SM100 (B200/GB200)")
        if os.environ.setdefault("MEGA_NO_DIST", "1") != "1":
            raise ValueError("This single-GPU benchmark requires MEGA_NO_DIST=1")
        # Optional private imports stay lazy so CUTLASS/Thor usage is unaffected.
        from flashinfer.moe_ep.backends.mega.kernel.sm100.bf16_bf16_bf16_cutedsl.weights import (  # noqa: I001
            preprocess_mega_weights,
        )
        from flashinfer.moe_ep.kernel_src.sm100.cutedsl_megamoe import (
            bf16_mega_moe,
            get_symm_buffer_for_bf16_mega_moe,
        )
        from flashinfer.moe_ep.weights import MoEWeightPack

        from cosmos_framework.tools.moe.flashinfer_cutedsl_moe import (
            flashinfer_cutedsl_moe,
            prepare_flashinfer_cutedsl_moe,
            release_flashinfer_cutedsl_moe,
        )

        self.norm = reference.norm
        self.shared = reference.shared
        ids, scores = self._routes_to_topk(routes, num_tokens, topk)  # [S,K], [S,K]
        self.register_buffer("topk_ids", ids.long())  # [S,K]
        self.register_buffer("topk_weights", scores)  # [S,K]
        # DLPack export requires detached inference weights, including JIT warmup.
        gate = torch.stack([expert.gate_proj.weight.detach() for expert in reference.experts])  # [E,I,D]
        up = torch.stack([expert.up_proj.weight.detach() for expert in reference.experts])  # [E,I,D]
        down = torch.stack([expert.down_proj.weight.detach() for expert in reference.experts])  # [E,D,I]
        # Mega's canonical order is gate/up; CUTLASS's adapter takes up/gate.
        weights = MoEWeightPack(w13=torch.cat((gate, up), dim=1), w2=down)  # [E,2I,D], [E,D,I]
        first, second = preprocess_mega_weights(
            weights, intermediate_size=expert_ffn, hidden_size=hidden_sz
        )  # ([E,D,2I],None), ([E,I,D],None)
        self.register_buffer("w1", first[0])  # [E,D,2I], interleaved
        self.register_buffer("w2", second[0])  # [E,I,D]
        self._buffer = get_symm_buffer_for_bf16_mega_moe(
            len(routes), num_tokens, topk, hidden_sz, expert_ffn, 0, 1, enable_in_kernel_fc2_reduce=False
        )
        self._buffer.x.zero_()  # [S,D]
        self._buffer.topk_idx.copy_(self.topk_ids)  # [S,K]
        self._buffer.topk_weights.copy_(self.topk_weights)  # [S,K]
        output = torch.empty_like(self._buffer.x)  # [S,D]
        bf16_mega_moe(output, first, second, self._buffer, num_tokens=num_tokens, fast_math=False)  # [S,D]
        self._handle = prepare_flashinfer_cutedsl_moe(self._buffer)
        self._kernel = flashinfer_cutedsl_moe
        self._release = release_flashinfer_cutedsl_moe

    def routed_forward(self, normalized: torch.Tensor) -> torch.Tensor:  # [S,D] -> [S,D]
        buffer = self._buffer
        mega = buffer._frontend._mega
        return self._kernel(
            normalized,
            self.topk_ids,
            self.topk_weights,
            self.w1,
            self.w2,
            buffer.x,
            buffer.topk_idx,
            buffer.topk_weights,
            buffer.combine_output,
            mega.local_workspace,
            mega.shared_workspace,
            self._handle,
        )  # [S,D]

    def close(self) -> None:
        """Release resources after all timed GPU work has completed."""
        torch.cuda.synchronize()
        self._release(self._handle)
        self._buffer.destroy()


class PyTorchGroupedMoE(nn.Module):
    """Repository Qwen grouped-MM experts with the same weights/routes/outer block."""

    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    assignments: torch.Tensor

    def __init__(self, reference: PyTorchMoe, config: MoEConfig) -> None:
        super().__init__()
        # Keep model dependencies optional for the original Thor/CUTLASS path.
        from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
            Qwen3VLMoeTextConfig,
        )
        from cosmos_framework.model.reasoner.qwen3_vl_moe.moe import Qwen3VLMoeTextExpertsGroupedMm

        self.num_experts: int = config.num_experts
        self.norm: RMSNorm = reference.norm
        self.shared: SwiGLU | None = reference.shared
        model_config = Qwen3VLMoeTextConfig(
            hidden_size=config.hidden_sz,
            moe_intermediate_size=config.expert_ffn,
            num_experts=config.num_experts,
            num_experts_per_tok=config.topk,
            hidden_act="silu",
        )
        self.experts: nn.Module = (
            Qwen3VLMoeTextExpertsGroupedMm(model_config).to(device="cuda", dtype=torch.bfloat16).eval()
        )
        with torch.no_grad():
            gate = torch.stack([expert.gate_proj.weight for expert in reference.experts])  # [E,I,D]
            up = torch.stack([expert.up_proj.weight for expert in reference.experts])  # [E,I,D]
            down = torch.stack([expert.down_proj.weight for expert in reference.experts])  # [E,D,I]
            self.experts.gate_up_proj.copy_(torch.cat((gate, up), dim=1))  # [E,2I,D], output-first storage
            self.experts.down_proj.copy_(down)  # [E,D,I]
        ids, scores = FlashInferMoE._routes_to_topk(
            list(reference.routes), config.num_tokens, config.topk
        )  # [S,K], [S,K]
        self.register_buffer("topk_ids", ids.long())  # [S,K]
        self.register_buffer("topk_weights", scores.bfloat16())  # [S,K]
        self.register_buffer("assignments", torch.ones(ids.numel(), device=ids.device, dtype=torch.int32))  # [S*K]

    def routed_forward(self, normalized: torch.Tensor) -> torch.Tensor:  # [S,D] -> [S,D]
        # Count construction, permutation, grouped GEMMs, and combine remain timed.
        counts = torch.zeros(self.num_experts, device=normalized.device, dtype=torch.int32)  # [E]
        counts.scatter_add_(0, self.topk_ids.flatten(), self.assignments)  # [E]
        return self.experts(normalized, self.topk_weights, self.topk_ids, counts, token_mask=None)  # [S,D]

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # [S,D] -> [S,D]
        normalized = self.norm(inputs)  # [S,D]
        routed_output = self.routed_forward(normalized)  # [S,D]
        if self.shared is not None:
            routed_output = routed_output + self.shared(normalized)  # [S,D]
        return inputs + routed_output  # [S,D]


@dataclass
class MoEConfig:
    """Configuration for local MoE latency and MLP-parameter benchmarking."""

    hidden_sz: Annotated[int, tyro.conf.arg(help="Token feature dimension D for the router and FFNs.")] = 1536
    dense_ffn: Annotated[
        int, tyro.conf.arg(help="Dense SwiGLU intermediate size; use only when expert_ffn is zero.")
    ] = 0
    """Dense SwiGLU intermediate size. Set this nonzero only when ``expert_ffn=0``."""
    expert_ffn: Annotated[int, tyro.conf.arg(help="SwiGLU intermediate size I for each routed expert.")] = 768
    shared_ffn: Annotated[
        int, tyro.conf.arg(help="SwiGLU intermediate size I for the shared FFN; zero disables it.")
    ] = 1536
    topk: Annotated[
        int, tyro.conf.arg(help="Distinct experts selected per token in the router and synthetic routes.")
    ] = 8
    num_experts: Annotated[int, tyro.conf.arg(help="Number of routed experts resident on this GPU.")] = 64
    num_tokens: Annotated[int, tyro.conf.arg(help="Number of token rows S in each benchmark operation.")] = 3200
    num_layers: Annotated[
        int, tyro.conf.arg(help="Sequential layer count used for all-layer latency extrapolation.")
    ] = 32
    activation: Annotated[Literal["silu"], tyro.conf.arg(help="SwiGLU gate activation; only SiLU is implemented.")] = (
        "silu"
    )
    """SiLU gate in the fixed SwiGLU architecture."""
    norm_type: Annotated[
        Literal["rmsnorm"], tyro.conf.arg(help="Pre-FFN normalization; only RMSNorm is implemented.")
    ] = "rmsnorm"
    router_type: Annotated[
        RouterType, tyro.conf.arg(help="Standalone router microbenchmark: qwen or simplified deepseekv3.")
    ] = "qwen"
    normalize_topk_weights: Annotated[
        bool, tyro.conf.arg(help="Renormalize selected Qwen router weights to sum to one.")
    ] = True
    """Renormalize Qwen top-k router weights to sum to one for each token."""
    num_expert_groups: Annotated[
        int, tyro.conf.arg(help="Reserved DeepSeek group count; simplified deepseekv3 accepts only 1.")
    ] = 1
    """Reserved DeepSeek-V3 group count; only the non-grouped default is implemented."""
    topk_groups: Annotated[
        int, tyro.conf.arg(help="Reserved DeepSeek retained-group count; simplified deepseekv3 accepts only 1.")
    ] = 1
    """Reserved DeepSeek-V3 retained-group count; only the default is implemented."""
    use_score_correction_bias: Annotated[
        bool, tyro.conf.arg(help="Reserved DeepSeek bias option; simplified deepseekv3 accepts only false.")
    ] = False
    """Reserved DeepSeek-V3 correction bias; only ``False`` is implemented."""
    route_scale: Annotated[
        float, tyro.conf.arg(help="Reserved DeepSeek output scale; simplified deepseekv3 accepts only 1.0.")
    ] = 1.0
    """Reserved DeepSeek-V3 output scaling; only a unit scale is implemented."""
    routing_patterns: Annotated[
        list[RoutingPattern], tyro.conf.arg(help="Synthetic expert-load patterns to benchmark: uniform and/or skewed.")
    ] = field(default_factory=lambda: ["uniform", "skewed"])
    methods: Annotated[
        list[Precision], tyro.conf.arg(help="Routed-expert precisions for PyTorch and selected FlashInfer backends.")
    ] = field(default_factory=lambda: ["bf16", "mxfp8", "nvfp4"])
    compile: Annotated[bool, tyro.conf.arg(help="Use static torch.compile for the native-PyTorch MoE operation.")] = (
        False
    )
    warmup_iters: Annotated[
        int, tyro.conf.arg(help="Untimed operation iterations before each measurement or profile capture.")
    ] = 20
    measure_iters: Annotated[int, tyro.conf.arg(help="CUDA-event timing iterations per benchmark result.")] = 100
    nsys_profile: Annotated[
        bool,
        tyro.conf.arg(help="Bracket one selected post-warmup operation with CUDA-profiler APIs for Nsight Systems."),
    ] = False
    """Capture one selected steady-state MoE-compute iteration via CUDA-profiler/NVTX."""
    nsys_profile_method: Annotated[
        Precision, tyro.conf.arg(help="Native-PyTorch precision selected for an Nsight Systems moe_compute capture.")
    ] = "nvfp4"
    nsys_profile_pattern: Annotated[
        RoutingPattern, tyro.conf.arg(help="Synthetic route pattern selected for an Nsight Systems capture.")
    ] = "uniform"
    nsys_profile_operation: Annotated[
        ProfileOperation,
        tyro.conf.arg(help="Operation selected for Nsight Systems capture: native, CUTLASS, or MegaMoE compute."),
    ] = "moe_compute"
    """Operation bracketed by CUDA-profiler APIs for Nsight Systems."""
    nsys_profile_iters: Annotated[
        int, tyro.conf.arg(help="Post-warmup iterations included in the Nsight Systems CUDA-profiler range.")
    ] = 1
    flashinfer_cutlass: Annotated[
        bool, tyro.conf.arg(help="Also benchmark FlashInfer CUTLASS routed-MoE backends selected by --methods.")
    ] = False
    """Benchmark FlashInfer CUTLASS BF16 and NVFP4 backends selected by ``--methods``."""
    flashinfer_check: Annotated[
        bool, tyro.conf.arg(help="Check FlashInfer output against same-weight PyTorchMoe before timing.")
    ] = True
    """Check FlashInfer output against the same-weight PyTorch reference before timing."""
    flashinfer_backends: Annotated[
        list[FlashInferBackend], tyro.conf.arg(help="FlashInfer backends: cutlass (BF16/NVFP4), cutedsl (SM100 BF16).")
    ] = field(default_factory=list)
    native: Annotated[
        bool, tyro.conf.arg(help="Also measure native PyTorch; disable for a FlashInfer-only comparison.")
    ] = True
    native_backend: Annotated[
        Literal["per_expert", "grouped_mm"],
        tyro.conf.arg(help="Native implementation: original per-expert path or Qwen grouped-MM (BF16 MoE only)."),
    ] = "per_expert"
    compile_cutedsl: Annotated[
        bool, tyro.conf.arg(help="Compile the complete CuTeDSL MoE block with fullgraph=True, dynamic=False.")
    ] = False
    cuda_graph: Annotated[
        bool, tyro.conf.arg(help="Time MoE/dense block CUDA-graph replay and validate replayed outputs.")
    ] = False
    wall_iters: Annotated[
        int, tyro.conf.arg(help="Separate synchronized wall-clock block measurements; zero disables them.")
    ] = 0
    repeats: Annotated[int, tyro.conf.arg(help="Independent runs per shape; reverse FlashInfer order on odd runs.")] = 1
    token_counts: Annotated[
        list[int], tyro.conf.arg(help="Optional sequence-length sweep overriding --num-tokens.")
    ] = field(default_factory=list)
    seed: Annotated[int, tyro.conf.arg(help="Shared input and weight seed for reproducible backend comparisons.")] = 0
    csv: Annotated[Path | None, tyro.conf.arg(help="Optional CSV path for benchmark result rows.")] = None
    output: Annotated[Path | None, tyro.conf.arg(help="Optional JSON with environment, arguments and results.")] = None


@dataclass(frozen=True)
class Result:
    pattern: str
    method: str
    compiled: bool
    operation: str
    mean_ms: float
    median_ms: float
    p90_ms: float
    std_ms: float
    mean_latency_for_all_layers_ms: float
    median_latency_for_all_layers_ms: float
    p90_latency_for_all_layers_ms: float
    output_nrmse: float | None
    output_max_abs: float | None
    num_tokens: int = 0
    repeat: int = 0
    native_backend: str = ""
    cuda_graph: bool = False
    wall_mean_ms: float | None = None
    wall_median_ms: float | None = None
    replay_nrmse: float | None = None
    replay_max_abs: float | None = None


@dataclass(frozen=True)
class Timing:
    mean_ms: float
    median_ms: float
    p90_ms: float
    std_ms: float
    wall_mean_ms: float | None = None
    wall_median_ms: float | None = None
    replay_nrmse: float | None = None
    replay_max_abs: float | None = None


def _ffn_params(hidden_sz: int, intermediate_sz: int) -> int:
    """Return parameters for one bias-free SwiGLU FFN."""
    return 3 * hidden_sz * intermediate_sz


def _result_with_all_layers(
    config: MoEConfig,
    pattern: str,
    method: str,
    compiled: bool,
    operation: str,
    mean_ms: float,
    median_ms: float,
    p90_ms: float,
    std_ms: float,
    output_nrmse: float | None = None,
    output_max_abs: float | None = None,
) -> Result:
    """Attach a sequential all-layer extrapolation to one measured per-layer operation."""
    return Result(
        pattern=pattern,
        method=method,
        compiled=compiled,
        operation=operation,
        mean_ms=mean_ms,
        median_ms=median_ms,
        p90_ms=p90_ms,
        std_ms=std_ms,
        mean_latency_for_all_layers_ms=mean_ms * config.num_layers,
        median_latency_for_all_layers_ms=median_ms * config.num_layers,
        p90_latency_for_all_layers_ms=p90_ms * config.num_layers,
        output_nrmse=output_nrmse,
        output_max_abs=output_max_abs,
        num_tokens=config.num_tokens,
        native_backend=config.native_backend if operation == "moe_compute" else "",
    )


def _parameter_summary(config: MoEConfig) -> dict[str, int]:
    """Return approximate MLP-block parameter accounting, excluding attention and embeddings."""
    if config.expert_ffn == 0:
        stored_per_layer = _ffn_params(config.hidden_sz, config.dense_ffn)
        active_per_layer = stored_per_layer
        router_per_layer = 0
    else:
        stored_per_layer = config.num_experts * _ffn_params(config.hidden_sz, config.expert_ffn) + _ffn_params(
            config.hidden_sz, config.shared_ffn
        )
        active_per_layer = config.topk * _ffn_params(config.hidden_sz, config.expert_ffn) + _ffn_params(
            config.hidden_sz, config.shared_ffn
        )
        router_per_layer = config.hidden_sz * config.num_experts
    return {
        "approx_mlp_params_stored": stored_per_layer * config.num_layers,
        "approx_mlp_params_active_per_token": active_per_layer * config.num_layers,
        "approx_mlp_params_stored_per_layer": stored_per_layer,
        "approx_mlp_params_active_per_token_per_layer": active_per_layer,
        "router_params": router_per_layer * config.num_layers,
    }


def _make_routes(config: MoEConfig, pattern: RoutingPattern) -> list[ExpertRoute]:
    """Create deterministic fixed dispatch routes for the MoE benchmarking.

    ``uniform`` assigns expert IDs round-robin across token assignments.

    ``skewed`` selects each assignment from the first 20% of experts (the hot experts) with
    80% probability, and from the remaining cold experts with 20% probability.
    Each token receives distinct selected experts; the fixed random seed makes
    the resulting skew reproducible across backend comparisons.

    Returns:
        ``list[ExpertRoute]`` with one entry for each expert:

        - ``routes[expert_id].token_ids`` [M_e] lists token rows assigned to
          that expert.
        - ``routes[expert_id].weights`` [M_e] contains the routing scalar for
          each corresponding token-expert assignment. It scales that expert's
          output before it is added back to the token row.
        - Each token appears in ``topk`` route entries overall. This synthetic
          benchmark assigns every selected expert the same scalar, ``1 / topk``.
    """
    assignments: list[list[int]] = [[] for _ in range(config.num_experts)]
    rng = random.Random(0)
    hot_experts = max(1, math.ceil(0.2 * config.num_experts))
    for token_id in range(config.num_tokens):
        chosen: set[int] = set()
        while len(chosen) < config.topk:
            if pattern == "uniform":
                candidate = (token_id * config.topk + len(chosen)) % config.num_experts
            else:
                is_hot = rng.random() < 0.8
                upper = hot_experts if is_hot else config.num_experts
                candidate = rng.randrange(upper)
                if not is_hot:
                    candidate = max(hot_experts, candidate)
            chosen.add(candidate)
        for expert_id in chosen:
            assignments[expert_id].append(token_id)

    routes: list[ExpertRoute] = []
    for token_ids in assignments:
        ids = torch.tensor(token_ids, device="cuda", dtype=torch.long)  # [M]
        weights = torch.full((len(token_ids),), 1.0 / config.topk, device="cuda", dtype=torch.bfloat16)  # [M]
        routes.append(ExpertRoute(ids, weights))
    return routes


def _time(
    operation: Callable[[torch.Tensor], object],
    inputs: torch.Tensor,
    warmup: int,
    iterations: int,
    nsys_range_name: str | None = None,
    nsys_profile_iters: int = 1,
    cuda_graph: bool = False,
    wall_iters: int = 0,
) -> Timing:  # inputs: [S,D]
    """Return CUDA-event mean, median, p90, and standard deviation in milliseconds."""
    with torch.inference_mode():
        for _ in range(warmup):
            operation(inputs)
    torch.cuda.synchronize()

    graph: torch.cuda.CUDAGraph | None = None
    replay_nrmse: float | None = None
    replay_max_abs: float | None = None
    if cuda_graph:
        with torch.inference_mode():
            expected = operation(inputs)  # [S,D]
            if not isinstance(expected, torch.Tensor):
                raise TypeError("CUDA-graph block timing requires a tensor output")
            expected = expected.clone()  # [S,D]; preserve pre-capture output
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured_output = operation(inputs)  # [S,D]
            if not isinstance(captured_output, torch.Tensor):
                raise TypeError("CUDA-graph block timing requires a tensor output")
            # Validate the output written by replay, outside the measured CUDA-event region.
            # Poison the buffer so an unwritten capture-time output cannot pass the check.
            captured_output.fill_(float("nan"))  # [S,D]
            graph.replay()
            torch.cuda.synchronize()
            replay_nrmse, replay_max_abs = _check_block_output(captured_output, expected, "CUDA graph replay")

    if nsys_range_name is not None:
        # Nsight Systems begins collection at ``profiler.start()``.
        # The range is deliberately after warmup, so compilation is excluded.
        print(f"Profiler capture: {nsys_range_name}, iterations={nsys_profile_iters}", flush=True)
        torch.cuda.profiler.start()
        torch.cuda.nvtx.range_push(nsys_range_name)
        try:
            with torch.inference_mode():
                for _ in range(nsys_profile_iters):
                    operation(inputs)
            torch.cuda.synchronize()
        finally:
            torch.cuda.nvtx.range_pop()
            torch.cuda.profiler.stop()

    samples: list[float] = []
    with torch.inference_mode():
        for _ in range(iterations):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            if graph is None:
                operation(inputs)
            else:
                graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
    ordered = sorted(samples)
    wall_samples: list[float] = []
    with torch.inference_mode():
        for _ in range(wall_iters):
            torch.cuda.synchronize()
            start_wall = time.perf_counter()
            if graph is None:
                operation(inputs)
            else:
                graph.replay()
            torch.cuda.synchronize()
            wall_samples.append((time.perf_counter() - start_wall) * 1000)
    return Timing(
        mean_ms=statistics.mean(samples),
        median_ms=statistics.median(samples),
        p90_ms=ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
        std_ms=statistics.stdev(samples) if len(samples) > 1 else 0.0,
        wall_mean_ms=statistics.mean(wall_samples) if wall_samples else None,
        wall_median_ms=statistics.median(wall_samples) if wall_samples else None,
        replay_nrmse=replay_nrmse,
        replay_max_abs=replay_max_abs,
    )


def _maybe_compile(operation: nn.Module, enabled: bool) -> Callable[[torch.Tensor], object]:
    """Statically compile an operation when requested, matching server block compilation."""
    return torch.compile(operation, fullgraph=True, dynamic=False) if enabled else operation


def _build_router(config: MoEConfig) -> tuple[nn.Module, str]:
    """Construct the requested BF16 router independently of routed-expert precision."""
    if config.router_type == "qwen":
        return (
            QwenRouter(config.hidden_sz, config.num_experts, config.topk, config.normalize_topk_weights),
            "Qwen",
        )
    return (
        DeepSeekV3Router(config.hidden_sz, config.num_experts, config.topk),
        "simplified DeepSeek",
    )


def _validate(config: MoEConfig) -> None:
    """Validate the supported local benchmark configuration."""
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA")
    if (
        min(
            config.num_tokens,
            config.hidden_sz,
            config.num_layers,
            config.warmup_iters,
            config.measure_iters,
            config.repeats,
        )
        <= 0
    ):
        raise ValueError("Dimensions, warmup/measurement iterations and repeats must be positive")
    if config.wall_iters < 0 or any(tokens <= 0 for tokens in config.token_counts):
        raise ValueError("wall_iters must be nonnegative and token_counts must be positive")
    if config.nsys_profile and (config.cuda_graph or config.repeats != 1 or len(config.token_counts) > 1):
        raise ValueError("Profile one sequence length/repeat without CUDA graph replay")
    if (
        config.native
        and config.native_backend == "grouped_mm"
        and (config.expert_ffn <= 0 or config.methods != ["bf16"])
    ):
        raise ValueError("The grouped-MM native baseline supports only BF16 MoE")
    if config.compile_cutedsl and "cutedsl" not in config.flashinfer_backends:
        raise ValueError("--compile-cutedsl requires --flashinfer-backends cutedsl")
    if config.expert_ffn == 0 and config.dense_ffn <= 0:
        raise ValueError("Set dense_ffn for dense mode, or set expert_ffn for MoE mode")
    if config.expert_ffn > 0 and config.dense_ffn > 0:
        raise ValueError("dense_ffn and expert_ffn are mutually exclusive")
    if not 0 < config.topk <= config.num_experts:
        raise ValueError("topk must be in [1, num_experts]")
    if config.router_type == "deepseekv3":
        if config.num_expert_groups != 1:
            raise ValueError("current simplified deepseekv3 implementation only supports num_expert_groups=1")
        if config.topk_groups != 1:
            raise ValueError("current simplified deepseekv3 implementation only supports topk_groups=1")
        if config.use_score_correction_bias:
            raise ValueError(
                "current simplified deepseekv3 implementation only supports use_score_correction_bias=False"
            )
        if config.route_scale != 1.0:
            raise ValueError("current simplified deepseekv3 implementation only supports route_scale=1.0")
    if config.nsys_profile and config.nsys_profile_method not in config.methods:
        raise ValueError("nsys_profile_method must be included in --methods")
    if config.nsys_profile and config.nsys_profile_pattern not in config.routing_patterns:
        raise ValueError("nsys_profile_pattern must be included in --routing-patterns")
    if config.nsys_profile_iters <= 0:
        raise ValueError("nsys_profile_iters must be positive")
    if config.flashinfer_cutlass and "cutlass" not in config.flashinfer_backends:
        config.flashinfer_backends.append("cutlass")
    if len(set(config.flashinfer_backends)) != len(config.flashinfer_backends):
        raise ValueError("Duplicate FlashInfer backends")
    if "cutedsl" in config.flashinfer_backends and "bf16" not in config.methods:
        raise ValueError("MegaMoE requires bf16 in --methods")
    if config.flashinfer_backends and config.expert_ffn == 0:
        raise ValueError("FlashInfer backends require expert_ffn > 0")
    if not config.native and not config.flashinfer_backends:
        raise ValueError("Select a FlashInfer backend when disabling native timing")
    if config.nsys_profile and config.nsys_profile_operation == "moe_compute" and not config.native:
        raise ValueError("Native profiling requires native timing")
    if config.nsys_profile_operation == "flashinfer_cutlass_moe" and "cutlass" not in config.flashinfer_backends:
        raise ValueError("--nsys-profile-operation flashinfer_cutlass_moe requires --flashinfer-cutlass")
    if config.nsys_profile_operation == "flashinfer_cutedsl_moe":
        if "cutedsl" not in config.flashinfer_backends or config.nsys_profile_method != "bf16":
            raise ValueError("MegaMoE profiling requires --flashinfer-backends cutedsl and --nsys-profile-method bf16")
    if (
        config.nsys_profile
        and config.nsys_profile_operation == "flashinfer_cutlass_moe"
        and config.nsys_profile_method not in {"bf16", "nvfp4"}
    ):
        raise ValueError("FlashInfer Nsight capture supports only nsys_profile_method=bf16 or nvfp4")


def _release_gpu_memory() -> None:
    """Release temporary Python objects and cached GPU allocations between variants."""
    gc.collect()
    torch.cuda.empty_cache()


def _profile_range_name(
    config: MoEConfig,
    operation_name: str,
    method: str,
    pattern: RoutingPattern,
) -> str | None:
    """Return the optional post-warmup profiler range for one benchmark operation."""
    if not config.nsys_profile or pattern != config.nsys_profile_pattern:
        return None
    if operation_name == "moe_compute":
        if method != config.nsys_profile_method or config.nsys_profile_operation != "moe_compute":
            return None
        return f"nsys::moe_compute::{method}::{pattern}"
    if (
        operation_name in {"flashinfer_cutlass_moe", "flashinfer_cutedsl_moe"}
        and method == config.nsys_profile_method
        and config.nsys_profile_operation == operation_name
    ):
        return f"nsys::{operation_name}::{method}::{pattern}"
    return None


def _time_operation(
    config: MoEConfig,
    operation: Callable[[torch.Tensor], object],
    inputs: torch.Tensor,
    pattern: RoutingPattern,
    method: str,
    compiled: bool,
    operation_name: str,
    output_nrmse: float | None = None,
    output_max_abs: float | None = None,
) -> Result:  # inputs: [S,D]
    """Time one prepared operation and attach its sequential all-layer estimate."""
    timing = _time(
        operation,
        inputs,
        config.warmup_iters,
        config.measure_iters,
        _profile_range_name(config, operation_name, method, pattern),
        config.nsys_profile_iters,
        config.cuda_graph,
        config.wall_iters,
    )
    result = _result_with_all_layers(
        config,
        pattern,
        method,
        compiled,
        operation_name,
        timing.mean_ms,
        timing.median_ms,
        timing.p90_ms,
        timing.std_ms,
        output_nrmse,
        output_max_abs,
    )
    return replace(
        result,
        cuda_graph=config.cuda_graph,
        wall_mean_ms=timing.wall_mean_ms,
        wall_median_ms=timing.wall_median_ms,
        replay_nrmse=timing.replay_nrmse,
        replay_max_abs=timing.replay_max_abs,
    )


def _append_router_result(
    results: list[Result],
    config: MoEConfig,
    pattern: RoutingPattern,
    method: Precision,
    router_timing: Timing | None,
) -> None:
    """Repeat the shared router timing beside each routed-expert variant."""
    if router_timing is None:
        return
    results.append(
        _result_with_all_layers(
            config,
            pattern,
            method,
            False,
            f"{config.router_type}_router_bf16",
            router_timing.mean_ms,
            router_timing.median_ms,
            router_timing.p90_ms,
            router_timing.std_ms,
        )
    )


def _build_pytorch_moe(config: MoEConfig, pattern: RoutingPattern, method: Precision) -> nn.Module:
    """Build one native-PyTorch dense or fixed-route MoE variant."""
    torch.manual_seed(config.seed)
    if config.expert_ffn == 0:
        compute: nn.Module = (
            nn.Sequential(RMSNorm(config.hidden_sz), SwiGLU(config.hidden_sz, config.dense_ffn)).cuda().eval()
        )
    else:
        routes = _make_routes(config, pattern)
        compute = PyTorchMoe(config.hidden_sz, config.expert_ffn, config.shared_ffn, routes).cuda().eval()
    if method != "bf16":
        apply_quantization_inplace(compute, QuantizationConfig(method=method))
    return compute


def _build_flashinfer_moe(
    config: MoEConfig,
    pattern: RoutingPattern,
    method: Precision,
    backend: FlashInferBackend = "cutlass",
) -> tuple[PyTorchMoe, FlashInferMoE]:
    """Build same-weight PyTorch and FlashInfer variants for one fixed route pattern."""
    torch.manual_seed(config.seed)
    routes = _make_routes(config, pattern)
    reference = PyTorchMoe(config.hidden_sz, config.expert_ffn, config.shared_ffn, routes).cuda().eval()
    adapter = FlashInferMoE if backend == "cutlass" else FlashInferCuteDSLMoE
    flashinfer_compute = (
        adapter(
            reference,
            routes,
            config.num_tokens,
            config.topk,
            config.hidden_sz,
            config.expert_ffn,
            method,
        )
        .cuda()
        .eval()
    )
    return reference, flashinfer_compute


def _print_output_error(label: str, candidate: torch.Tensor, reference: torch.Tensor) -> tuple[float, float]:
    """Print and return normalized RMS and maximum absolute error for same-shape outputs."""
    difference = candidate.float() - reference.float()  # [S,D]
    rms_error = difference.square().mean().sqrt()  # []
    reference_rms = reference.float().square().mean().sqrt()  # []
    normalized_rms_error = rms_error / reference_rms.clamp_min(1e-12)  # []
    maximum_absolute_error = difference.abs().max()  # []
    output_nrmse = normalized_rms_error.item()  # []
    output_max_abs = maximum_absolute_error.item()  # []
    print(f"Output check {label}: NRMSE={output_nrmse:.4%}, max_abs={output_max_abs:.6f}", flush=True)
    return output_nrmse, output_max_abs


def _check_block_output(
    actual: torch.Tensor, reference: torch.Tensor, label: str
) -> tuple[float, float]:  # [S,D], [S,D] -> scalar metrics
    """Check the actual eager, compiled or replayed block result outside timing."""
    metrics = _print_output_error(label, actual, reference)
    if not math.isfinite(metrics[0]) or metrics[0] > 0.02:
        raise RuntimeError(f"{label} exceeds 0.02 NRMSE")
    # Block outputs include the residual: use elementwise relative + absolute tolerance.
    torch.testing.assert_close(actual, reference, rtol=2e-2, atol=2e-2)
    return metrics


def _benchmark(config: MoEConfig) -> list[Result]:
    """Run one shared BF16 router and native-PyTorch or FlashInfer MoE compute variants."""
    torch.manual_seed(config.seed)
    inputs = torch.randn((config.num_tokens, config.hidden_sz), device="cuda", dtype=torch.bfloat16)  # [S,D]
    results: list[Result] = []
    patterns: list[RoutingPattern] = ["uniform"] if config.expert_ffn == 0 else config.routing_patterns
    router_timing: Timing | None = None
    if config.expert_ffn > 0 and config.native:
        # Keep one BF16 router across every expert-FFN precision. This mirrors
        # practical MoE inference: router top-k decisions are quality-sensitive,
        # while quantizing this small projection has negligible latency benefit.
        router, router_name = _build_router(config)
        router = router.cuda().eval()
        print(f"Benchmarking shared BF16 {router_name} router", flush=True)
        router_timing = _time(router, inputs, config.warmup_iters, config.measure_iters)

    for method in config.methods if config.native else []:
        for pattern in patterns:
            _release_gpu_memory()
            reference = _build_pytorch_moe(config, pattern, method)
            if config.native_backend == "grouped_mm":
                assert isinstance(reference, PyTorchMoe)
                compute = PyTorchGroupedMoE(reference, config)
            else:
                compute = reference
            status = "Compiling" if config.compile else "Benchmarking eager"
            print(f"{status} PyTorch MoE compute: method={method}, pattern={pattern}", flush=True)
            timed_compute = _maybe_compile(compute, config.compile)
            with torch.inference_mode():
                expected = reference(inputs)  # [S,D]
                actual = timed_compute(inputs)  # [S,D]
                assert isinstance(actual, torch.Tensor)
                output_nrmse, output_max_abs = _check_block_output(actual, expected, "native block")
                if isinstance(compute, PyTorchGroupedMoE) and isinstance(reference, PyTorchMoe):
                    normalized = reference.norm(inputs)  # [S,D]
                    routed_nrmse, _ = _print_output_error(
                        "grouped-MM routed", compute.routed_forward(normalized), reference.routed_forward(normalized)
                    )
                    if not math.isfinite(routed_nrmse) or routed_nrmse > 0.02:
                        raise RuntimeError("Grouped-MM routed output exceeds 0.02 NRMSE")
            results.append(
                _time_operation(
                    config,
                    timed_compute,
                    inputs,
                    pattern,
                    method,
                    config.compile,
                    "moe_compute",
                    output_nrmse,
                    output_max_abs,
                )
            )
            _append_router_result(results, config, pattern, method, router_timing)
            del timed_compute
            del compute
            del reference

    for backend in config.flashinfer_backends:
        flashinfer_methods: tuple[Precision, Precision] = ("bf16", "nvfp4")
        for pattern in patterns:
            for method in flashinfer_methods:
                if method not in config.methods or (backend == "cutedsl" and method != "bf16"):
                    continue
                _release_gpu_memory()
                print(f"Preparing FlashInfer {backend} MoE: method={method}, pattern={pattern}", flush=True)
                reference, flashinfer_compute = _build_flashinfer_moe(config, pattern, method, backend)
                compiled = backend == "cutedsl" and config.compile_cutedsl
                timed_flashinfer = _maybe_compile(flashinfer_compute, compiled)
                try:
                    output_nrmse: float | None = None
                    output_max_abs: float | None = None
                    if config.flashinfer_check:
                        print("Checking FlashInfer output; its first call may JIT compile or autotune.", flush=True)
                        with torch.inference_mode():
                            reference_output = reference(inputs)  # [S,D]
                            flashinfer_output = timed_flashinfer(inputs)  # [S,D]
                            assert isinstance(flashinfer_output, torch.Tensor)
                            normalized = reference.norm(inputs)  # [S,D]
                            expected_routed = reference.routed_forward(normalized)  # [S,D]
                            actual_routed = flashinfer_compute.routed_forward(normalized)  # [S,D]
                            routed_nrmse, _ = _print_output_error(
                                f"{backend}_{method}_routed", actual_routed, expected_routed
                            )
                            if method == "bf16" and (not math.isfinite(routed_nrmse) or routed_nrmse > 0.02):
                                raise RuntimeError(f"{backend} routed BF16 output exceeds 0.02 NRMSE")
                        if method == "bf16":
                            _check_block_output(flashinfer_output, reference_output, f"{backend} block")
                        elif not bool(torch.isfinite(flashinfer_output).all().item()):
                            raise RuntimeError("FlashInfer CUTLASS NVFP4 produced a non-finite output")
                        output_nrmse, output_max_abs = _print_output_error(
                            f"flashinfer_{backend}_{method}_vs_bf16", flashinfer_output, reference_output
                        )
                    print(f"Benchmarking FlashInfer {backend} MoE: method={method}, pattern={pattern}", flush=True)
                    results.append(
                        _time_operation(
                            config,
                            timed_flashinfer,
                            inputs,
                            pattern,
                            method,
                            compiled,
                            "flashinfer_cutlass_moe" if backend == "cutlass" else "flashinfer_cutedsl_moe",
                            output_nrmse,
                            output_max_abs,
                        )
                    )
                finally:
                    flashinfer_compute.close()
                del timed_flashinfer
                del flashinfer_compute
                del reference
    if router_timing is not None:
        del router
    return results


def _metadata(config: MoEConfig) -> dict[str, object]:
    """Record runtime and source provenance without requiring FlashInfer for native runs."""
    try:
        flashinfer_version = version("flashinfer-python")
    except PackageNotFoundError:
        flashinfer_version = "not installed"
    source = Path(__file__).resolve()
    root = source.parents[3]  # RW-13 N: the repository root, one level nearer since the rename
    files = [source, source.with_name("flashinfer_cutedsl_moe.py")]
    if config.native_backend == "grouped_mm":
        files.extend(
            (root / "cosmos_framework/model/reasoner/qwen3_vl_moe" / name)
            for name in ("moe.py", "moe_kernels.py")
        )
        files.extend(
            (root / "cosmos_framework/model/reasoner/qwen3_vl_moe/routed_experts" / name)
            for name in ("native.py", "native_kernels.py")
        )
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(),
        "cc": torch.cuda.get_device_capability(),
        "python": platform.python_version(),
        "hostname": platform.node(),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "source_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
        "i4_commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "flashinfer_version": flashinfer_version,
        "flashinfer_commit": os.environ.get("FLASHINFER_BENCH_COMMIT", "unrecorded"),
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()},
        "notes": "Single-GPU synthetic block inference; no checkpoint, attention, token masks, TP/EP or FSDP. "
        "MoE blocks include RMSNorm, routed and optional shared experts, and residual. Router timings are separate. "
        "Layer totals are extrapolations. CUDA events measure GPU-stream time, not model E2E latency. "
        "Wall timings include host submission and final synchronization. Fullgraph uses dynamic=False. "
        "CuTeDSL includes staging and separate top-k reduction. Replay output is checked against pre-capture output. "
        "Synthetic routing and the native baseline follow this shared harness; historical standalone results "
        "used different distributions and should not be compared directly.",
    }


def main(config: MoEConfig) -> None:
    """Print local approximate MLP parameters and execute the requested benchmark."""
    _validate(config)
    print("Approximate MLP parameters only (attention, embeddings, norms, and heads excluded):")
    for name, value in _parameter_summary(config).items():
        print(f"  {name}: {value:,} ({value / 1e9:.3f}B)")
    metadata = _metadata(config) if config.output is not None else None
    results: list[Result] = []
    for tokens in config.token_counts or [config.num_tokens]:
        for repeat in range(config.repeats):
            torch.compiler.reset()
            backends = list(config.flashinfer_backends)
            if repeat % 2:
                backends.reverse()
            case = replace(config, num_tokens=tokens, flashinfer_backends=backends)
            print(f"Sequence length={tokens}, repeat={repeat}", flush=True)
            results.extend(replace(result, repeat=repeat) for result in _benchmark(case))
            if config.output is not None:
                config.output.parent.mkdir(parents=True, exist_ok=True)
                config.output.write_text(
                    json.dumps({"metadata": metadata, "results": [asdict(result) for result in results]}, indent=2)
                    + "\n"
                )
    print(
        f"{'tokens':>6} {'run':>3} {'pattern':<8} {'method':<7} {'compile':<7} {'graph':<5} {'operation':<27} "
        f"{'mean_ms':>8} {'median':>8} {'p90':>8} {'all_layers':>11} {'wall_ms':>8} {'nrmse':>8} {'max_abs':>8}"
    )
    for result in results:
        output_nrmse = "-" if result.output_nrmse is None else f"{result.output_nrmse:.2%}"
        output_max_abs = "-" if result.output_max_abs is None else f"{result.output_max_abs:.4f}"
        wall_ms = "-" if result.wall_mean_ms is None else f"{result.wall_mean_ms:.3f}"
        print(
            f"{result.num_tokens:6} {result.repeat:3} {result.pattern:<8} {result.method:<7} "
            f"{str(result.compiled):<7} {str(result.cuda_graph):<5} {result.operation:<27} "
            f"{result.mean_ms:8.3f} {result.median_ms:8.3f} {result.p90_ms:8.3f} "
            f"{result.mean_latency_for_all_layers_ms:11.3f} {wall_ms:>8} {output_nrmse:>8} {output_max_abs:>8}"
        )
    if config.csv is not None:
        config.csv.parent.mkdir(parents=True, exist_ok=True)
        with config.csv.open("w", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=list(Result.__dataclass_fields__))
            writer.writeheader()
            writer.writerows(
                {
                    # Keep correctness metrics round-trippable: small nonzero errors must
                    # remain distinguishable from zero in CSV comparisons.
                    field_name: (
                        value
                        if field_name in {"output_nrmse", "output_max_abs", "replay_nrmse", "replay_max_abs"}
                        else f"{value:.3f}"
                        if isinstance(value, float)
                        else value
                    )
                    for field_name, value in asdict(result).items()
                }
                for result in results
            )
        print(f"Wrote CSV: {config.csv}")


if __name__ == "__main__":
    main(tyro.cli(MoEConfig))

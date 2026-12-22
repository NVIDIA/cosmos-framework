# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Online FP8 rollout weights for the served GRPO engines (vLLM 0.30.0).

The trainer keeps publishing BF16 checkpoint tensors. vLLM's native IPC receiver wraps the whole model in its
layerwise reload (``initialize_layerwise_reload`` / ``finalize_layerwise_reload``): each quantized layer gets its BF16
checkpoint-shaped parameters back, loads the update, re-runs ``process_weights_after_loading`` (new FP8 weights and
per-output-channel scales), and copies the result into the original kernel storage, so CUDA graphs stay valid. No
vLLM patch is involved.

This module owns what posttrain adds around that: the engine arguments, the names of parameters that quantization
derives instead of loading (they are outside the stream's coverage check), and the packed-QKV witness's FP8
expectation. vLLM-bound wrappers import vLLM lazily; the cores take plain tensors and callables.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch

from cosmos_framework.posttrain.config.rl import ROLLOUT_QUANTIZATIONS

# `rollout.quantization` names vLLM 0.30.0's online schemes for a BF16 checkpoint (`vllm/config/quantization.py`):
# - ``fp8_per_channel``: per-output-channel FP8 weight scales, dynamic per-token activations (llmcompressor's
#   FP8_DYNAMIC layout). Its MoE path rejects the FlashInfer kernels; on SM100 it runs Triton/CUTLASS experts.
# - ``mxfp8``: 1x32 microscaled FP8 E4M3 with E8M0 scales, Blackwell's native format (FlashInfer TRT-LLM / DeepGEMM).
# vLLM's plain ``fp8`` is not offered: it has no ignore list for a BF16 checkpoint and would quantize the MoE router.
# Nor is ``fp8_per_block``: on GB300 it runs only with DeepGEMM disabled (its JIT panics), and even then MXFP8 was
# faster at TP1 and TP2 and its TP1 prefill was slower than BF16.
# Scale parameters online quantization derives: ``*_scale`` (per-channel, MXFP8).
_DERIVED_SUFFIXES = ("_scale",)
# Layers left in BF16, as fnmatch patterns on vLLM layer prefixes: the MoE routers (so top-k routing does not drift
# with the experts' FP8 error), the vision tower and the LM head (vLLM already keeps embeddings and the LM head
# unquantized; the pattern states it).
FP8_IGNORE: tuple[str, ...] = ("*.mlp.gate", "*.shared_expert_gate", "*visual.*", "*lm_head")


def engine_arguments(quantization: str) -> list[str]:
    """``vllm serve`` arguments for ``rollout.quantization``; none for ``none``."""
    if quantization not in ROLLOUT_QUANTIZATIONS:
        raise ValueError(f"rollout.quantization must be one of {ROLLOUT_QUANTIZATIONS}, got {quantization!r}")
    if quantization == "none":
        return []
    return ["--quantization", quantization, "--quantization-config", json.dumps({"ignore": list(FP8_IGNORE)})]


def derived_names(
    modules: Iterable[tuple[str, torch.nn.Module]],
    checkpoint_names: Callable[[torch.nn.Module], Mapping[str, Any] | None],
) -> set[str]:
    """Qualified names of parameters an online-quantized layer computes rather than loads.

    A layer is online-quantized when its ``quant_method.uses_meta_device`` is set. ``checkpoint_names`` returns the
    layer's own checkpoint parameter names (vLLM records them before quantization) or None when none were recorded,
    which is refused: every other live parameter would otherwise pass as derived. Only scales are expected.
    """
    derived: set[str] = set()
    for prefix, module in modules:
        if not is_online_quantized(module):
            continue
        recorded = checkpoint_names(module)
        if not recorded:
            raise RuntimeError(f"online-quantized layer {prefix!r} has no recorded checkpoint parameters")
        names = {name for name, _ in module.named_parameters(recurse=False)} - set(recorded)
        unexpected = sorted(name for name in names if not name.endswith(_DERIVED_SUFFIXES))
        if unexpected:
            raise RuntimeError(f"online-quantized layer {prefix!r} derives unexpected parameters {unexpected}")
        derived.update(f"{prefix}.{name}" if prefix else name for name in names)
    return derived


def vllm_derived_parameter_names(model: torch.nn.Module) -> set[str]:
    """``derived_names`` for a live vLLM model, read from vLLM's layerwise-reload records."""
    online = [(prefix, module) for prefix, module in model.named_modules() if is_online_quantized(module)]
    if not online:
        return set()
    from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO

    def recorded(module: torch.nn.Module) -> Mapping[str, Any] | None:
        info = LAYERWISE_INFO.get(module)
        return None if info is None else info.restore_metadata[0]

    return derived_names(online, recorded)


def fp8_q_witness(
    source_q: torch.Tensor,  # [Q_local,H] checkpoint dtype
    layer: torch.nn.Module,
    quantize: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:  # ([N_bytes] expected, [N_bytes] live)
    """Expected and live bytes of the packed-QKV q rows of an FP8 per-channel layer, weights then scales.

    q rows are output channels of a column-parallel layer, and a per-output-channel scale reduces only over the
    unsharded input dimension, so this rank's q shard alone determines its FP8 rows and scales. vLLM stores the
    weight transposed, ``[K, N]``, possibly padded to 16 in both dimensions, and the scale as ``[N, 1]``.
    """
    rows, width = source_q.shape
    expected_q, expected_scale = quantize(source_q)  # [Q_local,H] fp8, [Q_local,1] fp32
    live_q = layer.weight.t()[:rows, :width]  # [Q_local,H] fp8
    live_scale = layer.weight_scale[:rows]  # [Q_local,1] fp32
    if live_q.dtype != expected_q.dtype or live_scale.dtype != expected_scale.dtype:
        raise ValueError(f"live FP8 q dtypes {live_q.dtype}/{live_scale.dtype} differ from the expectation")
    if tuple(live_q.shape) != tuple(expected_q.shape) or tuple(live_scale.shape) != tuple(expected_scale.shape):
        raise ValueError(f"live FP8 q shapes {tuple(live_q.shape)}/{tuple(live_scale.shape)} cannot hold the shard")

    def as_bytes(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:  # [N_bytes]
        parts = (weight.contiguous().view(torch.uint8).reshape(-1), scale.contiguous().view(torch.uint8).reshape(-1))
        return torch.cat([part.to(source_q.device) for part in parts])

    return as_bytes(expected_q, expected_scale), as_bytes(live_q, live_scale)


# Functional witness bound: relative L2 error of the live q projection on a fixed ±1 probe against the projection
# that this publication's own MXFP8 weights predict. The probe passes the kernel's activation quantization unchanged
# and its products are exact in FP32, so a correct shard differs only by accumulation order and the BF16 rounding of
# the output (at most 2**-8 relative). A stale, misplaced or unloaded shard differs wherever its FP8 weights do.
FUNCTIONAL_WITNESS_BOUND = 2.0**-7


def has_per_channel_scales(layer: torch.nn.Module) -> bool:
    """Whether the layer stores one FP32 scale per output channel (``[N, 1]``), the layout ``fp8_q_witness`` reads."""
    scale = getattr(layer, "weight_scale", None)
    return scale is not None and scale.dtype == torch.float32 and scale.dim() == 2 and scale.shape[1] == 1


def functional_q_witness(
    source_q: torch.Tensor,  # [Q_local,H] checkpoint dtype
    project: Callable[[torch.Tensor], torch.Tensor],  # [B,H] -> [B,>=Q_local], the live layer's own kernels
    dequantize: Callable[[torch.Tensor], torch.Tensor],  # [Q_local,H] -> [Q_local,H] fp32, the engine's round trip
) -> dict[str, Any]:
    """The MXFP8 witness, whose kernels re-lay weights and scales: run the live q projection.

    The expectation is this publication's q shard as the engine quantizes it, not the BF16 shard, so FP8 noise does
    not hide a live shard that still holds another version's weights. Every 1x32 block of the ±1 probe has amax 1,
    which a power-of-two E8M0 scale represents exactly. The witness resolves what moves the output beyond BF16
    rounding: a stale copy whose FP8 weights equal the publication's serves the same values.
    """
    rows, width = source_q.shape
    generator = torch.Generator(device=source_q.device).manual_seed(0)
    signs = torch.randint(0, 2, (16, width), device=source_q.device, generator=generator)  # [B,H]
    probe = (2 * signs - 1).to(source_q.dtype)  # [B,H] ±1
    live = project(probe)[:, :rows].float()  # [B,Q_local]
    expected = probe.float() @ dequantize(source_q).float().t()  # [B,Q_local]
    error = float((live - expected).norm() / expected.norm())
    return {"kind": "functional", "relative_error": error, "bound": FUNCTIONAL_WITNESS_BOUND}


def witness_holds(proof: Mapping[str, Any] | None) -> bool:
    """Whether a worker's packed-QKV witness proof passes: exact digests, or a functional error within its bound."""
    import math

    from cosmos_framework.posttrain.comm.weight_digest import tensor_digests_equal

    if proof is None:
        return False
    if proof.get("kind") == "functional":
        error = proof["relative_error"]
        return isinstance(error, float) and math.isfinite(error) and error <= float(proof["bound"])
    return tensor_digests_equal(proof["actual"], proof["expected"])


def vllm_fp8_per_channel_quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """vLLM 0.30.0's own online per-channel quantization of a ``[N, K]`` weight (``Fp8PtpcOnlineLinearMethod``)."""
    from vllm.model_executor.layers.quantization.online import fp8 as online_fp8

    scale = online_fp8._fp8_channel_scale(online_fp8.weight_amax(weight, dim=-1, keepdim=True))  # [N,1]
    return online_fp8._fp8_quant_per_channel(weight, scale), scale


def vllm_mxfp8_dequantize(weight: torch.Tensor) -> torch.Tensor:  # [N,K] -> [N,K] fp32
    """vLLM 0.30.0's own MXFP8 quantization of a ``[N, K]`` weight (``Mxfp8OnlineLinearMethod``), dequantized.

    It is the call ``process_weights_after_loading`` makes, so it takes the same FlashInfer or torch path. Each row
    has its own 1x32 scales, so a row shard quantizes as it does inside the packed weight; FP32 holds the values exactly.
    """
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import MXFP8_BLOCK_SIZE, mxfp8_e4m3_quantize

    values, scales = mxfp8_e4m3_quantize(weight.contiguous())  # [N,K] fp8, [N,K/32] uint8 E8M0 exponents
    blocks = values.float().view(*values.shape[:-1], -1, MXFP8_BLOCK_SIZE)  # [N,K/32,32]
    return (blocks * torch.exp2(scales.float() - 127.0).unsqueeze(-1)).view(values.shape)  # [N,K]


def _monolithic_experts(module: torch.nn.Module) -> Any:
    """The fused-experts object of an MoE runner's kernel (``_quant_method.moe_kernel.impl.fused_experts``), or None."""
    kernel = getattr(getattr(module, "_quant_method", None), "moe_kernel", None)
    return getattr(getattr(kernel, "impl", None), "fused_experts", None)


def replay_buffers(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Each MoE kernel's routing-replay output buffer, by module name (monolithic kernels own one when capturing)."""
    buffers = {}
    for name, module in model.named_modules():
        buffer = getattr(_monolithic_experts(module), "_routing_replay_buffer", None)
        if isinstance(buffer, torch.Tensor):
            buffers[name] = buffer
    return buffers


def restore_replay_buffers(model: torch.nn.Module, kept: Mapping[str, torch.Tensor]) -> int:
    """Give rebuilt kernels back the buffers kept before a reload: CUDA graphs replay writes to those addresses."""
    restored = 0
    for name, module in model.named_modules():
        experts = _monolithic_experts(module)
        current = getattr(experts, "_routing_replay_buffer", None)
        old = kept.get(name)
        if old is None or not isinstance(current, torch.Tensor) or current is old:
            continue
        if current.shape != old.shape or current.dtype != old.dtype or current.device != old.device:
            raise RuntimeError(f"routing-replay buffer of {name!r} changed shape across a reload")
        experts._routing_replay_buffer = old
        restored += 1
    return restored


def is_online_quantized(module: torch.nn.Module) -> bool:
    return bool(getattr(getattr(module, "quant_method", None), "uses_meta_device", False))


def is_fp8_parameter(parameter: torch.Tensor) -> bool:
    return parameter.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)


def has_fp8_weight(model: torch.nn.Module, parameter_name: str) -> bool:
    """Whether a served weight is FP8, decided by its layer's quantization method when it is online-quantized.

    A staged (NIXL) stream installs its witness after the update starts, when layerwise reload has already
    replaced the live parameter with a transient full-precision buffer; the layer's method stays in place.
    """
    if is_online_quantized(model.get_submodule(parameter_name.rpartition(".")[0])):
        return True
    return is_fp8_parameter(model.get_parameter(parameter_name))

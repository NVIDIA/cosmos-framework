# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Measure full-depth Cosmos 3.5 denoising forwards with persistent MoE buffers.

Random BF16 weights; production Cosmos3VFMNetwork, router, attention, shared
experts, text-KV cache, and input/output projections. Text prefill, initialization,
weight preparation, tokenizer/VAE, CFG, and the diffusion sampler are not timed.
Choose enough GPUs to hold the model and all prepared experts: Super fits one
B200; Ultra uses eight. Consecutive layers execute serially across GPUs. This
placement is a benchmark utility, not tensor/expert parallelism. Transfers and
Python launch overhead are included in synchronized wall-clock measurements.
Inactive understanding MLPs remain on CPU after a real native text prefill.
All generation weights and prepared buffers stay on GPU throughout timing.
"""

import argparse
import gc
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from dataclasses import fields, is_dataclass, replace
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import torch
from torch import nn

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import (
    PackedSequence,
    build_sequence_plans_from_data_batch,
    pack_input_sequence,
)
from cosmos_framework.model.mot.inference_text_kv_memory import (
    InferenceTextKVMemoryState,
    install_inference_memory_attention_dispatch,
    make_inference_text_kv_cache,
)
from cosmos_framework.model.mot.network import Cosmos3VFMNetwork, Cosmos3VFMNetworkConfig
from cosmos_framework.model.mot.qwen3_vl_moe import Qwen3VLMoeTextForCausalLM
from cosmos_framework.model.mot.unified_mot import Qwen3VLMoeMoTConfig
from cosmos_framework.model.reasoner.qwen3_vl_moe.moe import Qwen3VLMoeTextExpertsGroupedMm
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import (
    AuxLossFreeLoadBalancingConfig,
    CosineRouterConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import (
    MoEBackendConfig,
    MoEExperts,
    configure_moe,
)

BACKENDS = ("native", "deep_gemm", "flash_infer_cutedsl", "flash_infer_cutlass")
# 33-frame video, 4x16x16 VAE compression, 2x2 latent patches. The 720 grid
# includes spatial padding (46 latent rows for a nominal 720-pixel height).
SHAPES = {540: (12, 20), 3510: (30, 52), 8280: (46, 80)}


def emit(event: str, **values: Any) -> None:
    print(json.dumps({"event": event, **values}), flush=True)


def move_tree(value: Any, device: torch.device) -> Any:
    """Move tensor leaves while retaining named tuples and memory dataclasses."""
    if isinstance(value, torch.Tensor):
        return value.to(device=device, non_blocking=True)  # [...], same shape
    if isinstance(value, dict):
        return {key: move_tree(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        items = tuple(move_tree(item, device) for item in value)
        return type(value)(*items) if hasattr(value, "_fields") else items
    if isinstance(value, list):
        return [move_tree(item, device) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{field.name: move_tree(getattr(value, field.name), device) for field in fields(value)})
    return value


class LayerPlacement:
    """Place activation tensors at layer boundaries; collect router stats on GPU 0."""

    device: torch.device
    last: bool

    def __init__(self, device: torch.device, last: bool) -> None:
        self.device = device
        self.last = last

    def before(self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, Any]:
        del module
        torch.cuda.set_device(self.device)
        return move_tree(args, self.device), move_tree(kwargs, self.device)

    def after(self, module: nn.Module, args: tuple[Any, ...], output: Any) -> Any:
        del module, args
        hidden, metadata, kv = output
        primary = torch.device("cuda:0")
        metadata = move_tree(metadata, primary)
        if self.last:
            hidden = move_tree(hidden, primary)
            torch.cuda.set_device(primary)
        return hidden, metadata, kv


def make_model(variant: str) -> Cosmos3VFMNetwork:
    filename = "Qwen3-VL-30B-A3B-Instruct.json" if variant == "super" else "Qwen3-VL-235B-A22B-Instruct.json"
    config_dict = json.loads((Path(__file__).parents[2] / "model/reasoner/qwen3_vl_moe/configs" / filename).read_text())
    mot_config = Qwen3VLMoeMoTConfig(
        config_dict=config_dict,
        include_visual=True,
        gen_moe_shared_expert=True,
        gen_moe_top_k=8,
        gen_cosine_router_config=CosineRouterConfig(
            use_cosine_similarity=False, activation="sigmoid", input_centering="none"
        ),
        gen_aux_loss_free_load_balancing_config=AuxLossFreeLoadBalancingConfig(
            enabled=True, update_speed=0.0002, max_bias=0.05
        ),
    )
    with torch.device("meta"):
        language_model = Qwen3VLMoeTextForCausalLM(mot_config)
        model = Cosmos3VFMNetwork(
            language_model,
            Cosmos3VFMNetworkConfig(
                vlm_config=mot_config,
                latent_channel_size=48,
                latent_patch_size=2,
                latent_downsample_factor=16,
                max_latent_h=256,
                max_latent_w=256,
                max_latent_t=32,
                enable_input_bias=False,
                vision_gen=True,
                joint_attn_implementation="two_way",
                timestep_range=1000.0,
            ),
        ).to(dtype=torch.bfloat16)  # all parameters: BF16, original shapes
    return model


@torch.no_grad()
def initialize(model: Cosmos3VFMNetwork, devices: int) -> list[int]:
    layers = model.language_model.model.layers
    assignments = [min(index * devices // len(layers), devices - 1) for index in range(len(layers))]
    # Initialize the small outer modules once, then each independently weighted
    # decoder on its destination GPU without materializing the full model on GPU 0.
    model.language_model.model.layers = nn.ModuleList()
    model.to_empty(device="cuda:0")  # outer parameters/buffers, same shapes
    model.init_weights(buffer_device=torch.device("cuda:0"))
    model.language_model.model.layers = layers
    for index, layer in enumerate(layers):
        device = torch.device("cuda", assignments[index])
        with torch.cuda.device(device):
            layer.to_empty(device=device)  # all layer parameters/buffers, same shapes
            layer.apply(partial(model.language_model._init_weights, buffer_device=device))
        if devices > 1:
            placement = LayerPlacement(device, last=index == len(layers) - 1)
            layer.register_forward_pre_hook(placement.before, with_kwargs=True)
            layer.register_forward_hook(placement.after)
        emit("layer_initialized", layer=index, device=assignments[index])
    model.eval()
    install_inference_memory_attention_dispatch(model)
    return assignments


def make_input(tokens: int) -> PackedSequence:
    height, width = SHAPES[tokens]
    videos = [torch.zeros(3, 33, height * 16, width * 16, dtype=torch.uint8)]  # 1x[3,33,H,W]
    plans = build_sequence_plans_from_data_batch({"video": videos}, "video", "images")
    data = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        raw_state_vision=videos,
        x0_tokens_vision=[torch.randn(1, 48, 9, height, width, dtype=torch.bfloat16)],  # 1x[1,48,9,h,w]
    )
    packed = pack_input_sequence(
        sequence_plans=plans,
        input_text_indexes=[list(range(100, 164))],
        gen_data_clean=data,
        input_timesteps=torch.tensor([500.0]),  # [1]
        special_tokens={"eos_token_id": 151645, "start_of_generation": 151652, "end_of_generation": 151653},
        latent_patch_size=2,
        unified_3d_mrope_temporal_modality_margin=15000,
    )
    packed.to_cuda()
    return packed


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:  # both [...]
    difference = actual.float() - expected.float()  # [...]
    return (difference.norm() / expected.float().norm().clamp_min(1e-12)).item()  # scalar


class ExpertAudit:
    calls: int
    max_error: float
    backend: str
    token_counts: set[int]

    def __init__(self, backend: str) -> None:
        self.calls = 0
        self.max_error = 0.0
        self.backend = backend
        self.token_counts = set()

    def __call__(
        self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: torch.Tensor
    ) -> None:  # output: [T,D], args contain inputs/routes/counts/mask
        assert isinstance(module, MoEExperts)
        assert module.selected_backend == self.backend, module.selected_backend
        self.token_counts.add(output.shape[0])
        expected = Qwen3VLMoeTextExpertsGroupedMm.forward(module, *args, **kwargs)  # [T,D]
        error = relative_error(output, expected)
        assert torch.isfinite(output).all(), self.calls
        assert error < 0.02, (self.calls, error)
        self.calls += 1
        self.max_error = max(self.max_error, error)


def synchronize(devices: int) -> None:
    for device in range(devices):
        torch.cuda.synchronize(device)


def runtime_info() -> dict[str, Any]:
    """Record dependencies without requiring accelerated backends for a native run."""
    packages: dict[str, str | None] = {}
    for name in ("flashinfer-python", "deep-gemm", "natten", "transformers"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    module_paths: dict[str, str | None] = {}
    for name in ("deep_gemm", "flashinfer", "natten"):
        spec = find_spec(name)
        module_paths[name] = spec.origin if spec is not None else None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "packages": packages,
        "module_paths": module_paths,
        "gpus": [
            {
                "name": torch.cuda.get_device_name(index),
                "total_memory": torch.cuda.get_device_properties(index).total_memory,
                "capability": torch.cuda.get_device_capability(index),
            }
            for index in range(torch.cuda.device_count())
        ],
        "attention_backends": os.environ.get("COSMOS_ATTN_BACKENDS", "automatic"),
        "source_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                Path(__file__),
                *(Path(__file__).parents[2] / "model/reasoner/qwen3_vl_moe/routed_experts").glob("*.py"),
            ]
        },
    }


def memory_usage(devices: int) -> dict[str, list[float]]:
    """PyTorch allocated/reserved bytes and their peaks, per GPU, in GiB."""
    return {
        name: [getter(device) / 2**30 for device in range(devices)]
        for name, getter in (
            ("allocated", torch.cuda.memory_allocated),
            ("reserved", torch.cuda.memory_reserved),
            ("peak_allocated", torch.cuda.max_memory_allocated),
            ("peak_reserved", torch.cuda.max_memory_reserved),
        )
    }


def reset_memory_peaks(devices: int) -> None:
    synchronize(devices)
    for device in range(devices):
        torch.cuda.reset_peak_memory_stats(device)


@torch.no_grad()
def run(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    torch.cuda.set_device(0)
    torch.set_num_threads(8)
    assert 1 <= args.devices <= torch.cuda.device_count()
    model = make_model(args.model)
    layers = model.language_model.model.layers
    expected_layers = 48 if args.model == "super" else 94
    assert len(layers) == expected_layers
    experts = [layer.mlp_moe_gen.experts for layer in layers]
    assert all(isinstance(expert, MoEExperts) for expert in experts)
    report: dict[str, Any] = {
        "model": args.model,
        "layers": len(layers),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "devices": args.devices,
        "scope": "full Cosmos3VFMNetwork cached-text denoising forward, batch 1, BF16 eager",
        "command": sys.argv,
        "backends": args.backends,
        "memory_scope": (
            "Per-GPU PyTorch allocated/reserved GiB with all active layers prepared. "
            "Preparation peaks exclude numerical auditing; warm-forward peaks exclude preparation. "
            "Device-used memory is a snapshot after warmup, including non-PyTorch allocations, not a peak. "
            "Inactive understanding MLPs are on CPU after native text prefill."
        ),
        "seed": args.seed,
        "warmup": args.warmup,
        "iterations": args.iters,
        "repeats": args.repeats,
        "deterministic_cache_preflight": True,
        "deterministic_timing": False,
        "runtime": runtime_info(),
        "results": [],
    }
    emit("architecture", **{key: value for key, value in report.items() if key != "runtime"})
    report["layer_devices"] = initialize(model, args.devices)
    # BF16 scatter-add order can change top-k choices in later layers. Isolate
    # cache correctness from that ordinary native variation, then restore the
    # default reduction mode before preparation and latency measurements.
    torch.use_deterministic_algorithms(True)
    memory = InferenceTextKVMemoryState(make_inference_text_kv_cache(len(layers)))
    prefill_input = make_input(540)
    prefill_output = model(packed_seq=prefill_input, memory=memory)["preds_vision"][0]  # [48,9,h,w]
    assert memory.is_gen_only()
    # These modules are inactive on subsequent cached-text diffusion forwards.
    # Ordinary .to() preserves canonical parameters and invalidates adapter caches.
    for layer in layers:
        layer.mlp.to(device="cpu")  # understanding MLP parameters/buffers, same shapes
    gc.collect()
    torch.cuda.empty_cache()
    cached_output = model(packed_seq=prefill_input, memory=memory)["preds_vision"][0]  # [48,9,h,w]
    report["prefill_cached_prediction_relative_l2"] = relative_error(cached_output, prefill_output)
    emit("cache_preflight", relative_l2=report["prefill_cached_prediction_relative_l2"])
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    assert report["prefill_cached_prediction_relative_l2"] < 0.01, report["prefill_cached_prediction_relative_l2"]
    del prefill_output, cached_output, prefill_input
    torch.use_deterministic_algorithms(False)
    emit("prefill_complete", relative_l2=report["prefill_cached_prediction_relative_l2"])

    for tokens in args.tokens:
        packed = make_input(tokens)
        reference: torch.Tensor | None = None
        prepared_tokens: int | None = None
        for backend in args.backends:
            configure_moe(model, MoEBackendConfig(backend))
            gc.collect()
            torch.cuda.empty_cache()
            reset_memory_peaks(args.devices)
            before_prepare = memory_usage(args.devices)
            # The production packer pads the generation stream. Learn its
            # materialized length from the native pass rather than assuming
            # the number of visual tokens is the kernel's allocation size.
            if prepared_tokens is not None:
                for expert in experts:
                    expert.prepare(prepared_tokens)
            synchronize(args.devices)
            prepared_memory = memory_usage(args.devices)
            audit = ExpertAudit(backend)
            handles = [expert.register_forward_hook(audit, with_kwargs=True) for expert in experts]
            try:
                output = model(packed_seq=packed, memory=memory)["preds_vision"][0]  # [48,9,h,w]
            finally:
                for handle in handles:
                    handle.remove()
            assert audit.calls == len(layers), audit.calls
            assert len(audit.token_counts) == 1, audit.token_counts
            actual_tokens = next(iter(audit.token_counts))
            if prepared_tokens is None:
                prepared_tokens = actual_tokens
            assert actual_tokens == prepared_tokens, (actual_tokens, prepared_tokens)
            assert torch.isfinite(output).all()
            if backend != "native":
                assert all(expert._prepared_tokens == prepared_tokens for expert in experts)
                assert all(expert._packed is not None for expert in experts)
            if reference is None:
                reference = output.detach().clone()  # [48,9,h,w]
            prediction_error = relative_error(output, reference)
            prepared_ids = [id(expert._prepared) for expert in experts]
            packed_ids = [id(expert._packed) for expert in experts]
            # Auditing allocates reference activations; discard its cached blocks
            # before warming the inference-only allocation pattern.
            gc.collect()
            torch.cuda.empty_cache()
            for _ in range(args.warmup):
                output = model(packed_seq=packed, memory=memory)["preds_vision"][0]  # [48,9,h,w]
            synchronize(args.devices)
            device_used = [
                (total - free) / 2**30
                for free, total in (torch.cuda.mem_get_info(device) for device in range(args.devices))
            ]
            reset_memory_peaks(args.devices)
            samples: list[list[float]] = []
            for _ in range(args.repeats):
                repetition: list[float] = []
                for _ in range(args.iters):
                    synchronize(args.devices)
                    start = time.perf_counter()
                    output = model(packed_seq=packed, memory=memory)["preds_vision"][0]  # [48,9,h,w]
                    synchronize(args.devices)
                    repetition.append((time.perf_counter() - start) * 1000)
                samples.append(repetition)
            assert prepared_ids == [id(expert._prepared) for expert in experts]
            assert packed_ids == [id(expert._packed) for expert in experts]
            assert all(expert.selected_backend == backend for expert in experts)
            assert torch.isfinite(output).all()
            flat = [sample for repetition in samples for sample in repetition]
            warm_memory = memory_usage(args.devices)
            result = {
                "backend": backend,
                "visual_tokens": tokens,
                "padded_expert_rows": prepared_tokens,
                "expert_calls_verified": audit.calls,
                "expert_max_relative_l2": audit.max_error,
                "prediction_relative_l2": prediction_error,
                "median_ms": statistics.median(flat),
                "mean_ms": statistics.mean(flat),
                "min_ms": min(flat),
                "max_ms": max(flat),
                "repeat_median_ms": [statistics.median(repetition) for repetition in samples],
                "samples_ms": samples,
                "before_prepare_allocated_gib": before_prepare["allocated"],
                "prepared_allocated_gib": prepared_memory["allocated"],
                "prepared_reserved_gib": prepared_memory["reserved"],
                "preparation_peak_allocated_gib": prepared_memory["peak_allocated"],
                "preparation_peak_reserved_gib": prepared_memory["peak_reserved"],
                "peak_allocated_gib": warm_memory["peak_allocated"],
                "peak_reserved_gib": warm_memory["peak_reserved"],
                "device_used_after_warmup_gib": device_used,
            }
            report["results"].append(result)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            emit("measurement", **{key: value for key, value in result.items() if key != "samples_ms"})
            for expert in experts:
                expert.close()
            gc.collect()
            torch.cuda.empty_cache()
    emit("complete", output=str(args.output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("super", "ultra"), required=True)
    parser.add_argument("--devices", type=int, required=True)
    parser.add_argument(
        "--backends",
        choices=BACKENDS,
        nargs="+",
        default=list(BACKENDS),
        help="Backends to measure; native is always included first as the numerical and latency baseline.",
    )
    parser.add_argument("--tokens", type=int, choices=tuple(SHAPES), nargs="+", default=list(SHAPES))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.devices, args.iters, args.repeats, args.warmup) < 1:
        parser.error("devices, iters, repeats, and warmup must be positive")
    args.backends = list(dict.fromkeys(["native", *args.backends]))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()

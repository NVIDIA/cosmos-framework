# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU checks that each quantizing transform marks the network it quantized, and only after it succeeded."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import nn

from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import (
    MoEBackendConfig,
    MoEExperts,
)
from cosmos_framework.runtime.profiling.flops.omni_mot_inference import applied_quantization
from cosmos_framework.runtime.transforms import nvfp4
from cosmos_framework.runtime.transforms.applied_quantization import (
    applied_quantization_labels,
    mark_applied_quantization,
)
from cosmos_framework.runtime.transforms.quantization import apply_quantization_inplace

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _pipeline_with_linear() -> nn.Module:
    """A pipeline-shaped holder: ``pipeline.net`` is the network the transforms receive."""
    pipeline = nn.Module()
    pipeline.net = nn.Module()
    pipeline.net.selected = nn.Linear(4, 4, bias=False)
    return pipeline


def _fake_torchao(monkeypatch: pytest.MonkeyPatch, quantize: Callable[..., None]) -> None:
    """Replace only the torchao entry points and the CUDA memory probes, for this test; the transform code is the real one."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (1, 1))

    class _Config:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

    quantization = types.ModuleType("torchao.quantization")
    for name in ("Float8DynamicActivationFloat8WeightConfig", "PerRow", "PerTensor"):
        setattr(quantization, name, _Config)
    setattr(quantization, "quantize_", quantize)
    mx_formats = types.ModuleType("torchao.prototype.mx_formats")
    for name in ("MXDynamicActivationMXWeightConfig", "NVFP4DynamicActivationNVFP4WeightConfig"):
        setattr(mx_formats, name, _Config)
    for name, module in {
        "torchao": types.ModuleType("torchao"),
        "torchao.prototype": types.ModuleType("torchao.prototype"),
        "torchao.prototype.mx_formats": mx_formats,
        "torchao.quantization": quantization,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.mark.parametrize("method", ["fp8", "mxfp8", "nvfp4"])
def test_runtime_ptq_marks_the_network_it_quantized(method: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_torchao(monkeypatch, lambda *args, **kwargs: None)
    pipeline = _pipeline_with_linear()
    assert applied_quantization(pipeline) == ()
    apply_quantization_inplace(pipeline.net, QuantizationConfig(method=method))
    assert applied_quantization(pipeline) == (method,)


def test_a_failed_runtime_ptq_leaves_no_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("kernel unavailable")

    _fake_torchao(monkeypatch, failing)
    pipeline = _pipeline_with_linear()
    with pytest.raises(RuntimeError):
        apply_quantization_inplace(pipeline.net, QuantizationConfig(method="fp8"))
    assert applied_quantization(pipeline) == ()


def test_runtime_ptq_without_a_method_leaves_no_marker() -> None:
    pipeline = _pipeline_with_linear()
    apply_quantization_inplace(pipeline.net, QuantizationConfig(method=None))
    assert applied_quantization(pipeline) == ()


@pytest.mark.parametrize("mode", ["w4a4", "w4a16"])
def test_interactive_nvfp4_conversion_marks_the_converted_model(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nvfp4, "_convert_decoder_linears_w4a4", lambda model: None)
    monkeypatch.setattr(nvfp4, "_apply_w4a16_torchao", lambda model: None)
    model = _pipeline_with_linear()
    nvfp4.convert_decoder_linears_to_nvfp4(model, mode)
    assert applied_quantization(model) == (f"nvfp4_{mode}",)


def test_a_rejected_nvfp4_conversion_leaves_no_marker() -> None:
    model = _pipeline_with_linear()
    with pytest.raises(ValueError):
        nvfp4.convert_decoder_linears_to_nvfp4(model, "bogus")
    assert applied_quantization(model) == ()


def _experts(precision: str) -> MoEExperts:
    backend = "flash_infer_cutlass" if precision == "nvfp4" else "native"
    return MoEExperts(
        hidden_size=8,
        intermediate_size=8,
        num_experts=2,
        top_k=1,
        backend_config=MoEBackendConfig(backend=backend, precision=precision),
    )


def test_nvfp4_moe_experts_inside_the_network_are_found() -> None:
    pipeline = nn.Module()
    pipeline.net = nn.Module()
    pipeline.net.layers = nn.ModuleList([nn.Linear(4, 4), nn.Module()])
    pipeline.net.layers[1].experts = _experts("nvfp4")
    assert applied_quantization(pipeline) == ("nvfp4_moe",)


def test_bf16_moe_experts_are_not_quantized() -> None:
    pipeline = nn.Module()
    pipeline.net = _experts("bf16")
    assert applied_quantization(pipeline) == ()


def test_nvfp4_experts_without_the_explicit_backend_are_rejected_not_marked() -> None:
    with pytest.raises(ValueError, match="flash_infer_cutlass"):
        MoEBackendConfig(backend="native", precision="nvfp4")


def test_labels_combine_and_stay_sorted() -> None:
    pipeline = _pipeline_with_linear()
    mark_applied_quantization(pipeline.net, "nvfp4_moe")
    mark_applied_quantization(pipeline.net.selected, "modelopt_fp8")
    mark_applied_quantization(pipeline.net, "nvfp4_moe")
    assert applied_quantization_labels(pipeline) == ("modelopt_fp8", "nvfp4_moe")

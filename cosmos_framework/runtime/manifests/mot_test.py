# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Focused tests for MoT Reasoner runtime binding."""

from types import MethodType
from typing import Any

import pytest
import torch

import cosmos_framework.runtime.manifests.mot as mot_manifest
from cosmos_framework.inference.pipelines.reasoner import (
    generate_nemotron_reasoner_text,
    generate_qwen3_vl_moe_reasoner_text,
    generate_qwen3_vl_reasoner_text,
)
from cosmos_framework.model.mot.nemotron import Nemotron3DenseVLTextForCausalLM
from cosmos_framework.model.mot.qwen3_vl import Qwen3VLTextForCausalLM
from cosmos_framework.model.mot.qwen3_vl_moe import Qwen3VLMoeTextForCausalLM
from cosmos_framework.runtime.manifests.mot import (
    bind_reasoner_generation,
    ensure_nemotron_vision_tower,
)


def _bare_exact_model(model_type: type[torch.nn.Module]) -> torch.nn.Module:
    model = model_type.__new__(model_type)
    torch.nn.Module.__init__(model)
    return model


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("model_type", "generation_function", "ensure_function"),
    [
        (Qwen3VLTextForCausalLM, generate_qwen3_vl_reasoner_text, None),
        (Qwen3VLMoeTextForCausalLM, generate_qwen3_vl_moe_reasoner_text, None),
        (Nemotron3DenseVLTextForCausalLM, generate_nemotron_reasoner_text, ensure_nemotron_vision_tower),
    ],
)
def test_bind_reasoner_generation_uses_exact_class_and_preserves_state(
    model_type: type[torch.nn.Module],
    generation_function: Any,
    ensure_function: Any,
) -> None:
    model = _bare_exact_model(model_type)
    parameter_ids_before = [id(parameter) for parameter in model.parameters()]
    state_keys_before = list(model.state_dict())

    result = bind_reasoner_generation(model)

    assert result is model
    assert model.generate_reasoner_text.__self__ is model
    assert model.generate_reasoner_text.__func__ is generation_function
    if ensure_function is None:
        assert "_ensure_vision_tower" not in model.__dict__
    else:
        assert model._ensure_vision_tower.__self__ is model
        assert model._ensure_vision_tower.__func__ is ensure_function
    assert [id(parameter) for parameter in model.parameters()] == parameter_ids_before
    assert list(model.state_dict()) == state_keys_before

    rebound = bind_reasoner_generation(model)
    assert rebound is model
    assert model.generate_reasoner_text.__func__ is generation_function


class _InjectedLanguageModel(torch.nn.Module):
    def generate_reasoner_text(self, value: str) -> str:
        return f"injected:{value}"


class _DenseSubclass(Qwen3VLTextForCausalLM):
    pass


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("model", [_InjectedLanguageModel(), _bare_exact_model(_DenseSubclass)])
def test_bind_reasoner_generation_is_noop_for_other_objects_and_subclasses(model: torch.nn.Module) -> None:
    if not hasattr(model, "generate_reasoner_text"):
        model.generate_reasoner_text = MethodType(lambda self, value: f"subclass:{value}", model)
    method_before = model.generate_reasoner_text
    parameter_ids_before = [id(parameter) for parameter in model.parameters()]
    state_keys_before = list(model.state_dict())

    result = bind_reasoner_generation(model)

    assert result is model
    assert model.generate_reasoner_text == method_before
    assert [id(parameter) for parameter in model.parameters()] == parameter_ids_before
    assert list(model.state_dict()) == state_keys_before


class _VFMHost(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.language_model = _InjectedLanguageModel()


@pytest.mark.L0
@pytest.mark.CPU
def test_parallelize_model_binds_inner_before_outer_and_family_parallelization(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _VFMHost()
    events: list[str] = []

    def configure() -> None:
        events.append("configure")

    def bind(inner: torch.nn.Module) -> torch.nn.Module:
        assert inner is model.language_model
        events.append("bind-inner")
        return inner

    def parallelize(installed_model: torch.nn.Module, **kwargs: Any) -> torch.nn.Module:
        assert installed_model is model
        assert installed_model.generate_reasoner_text.__func__ is mot_manifest.generate_reasoner_text
        events.append("parallelize")
        return installed_model

    monkeypatch.setattr(mot_manifest, "configure_torch_compiler", configure)
    monkeypatch.setattr(mot_manifest, "bind_reasoner_generation", bind)
    monkeypatch.setattr(mot_manifest, "parallelize_cosmos3_vfm_network", parallelize)

    result = mot_manifest.parallelize_model(
        model,
        parallel_dims=None,
        compile_config=object(),
        ac_config=object(),
    )

    assert result is model
    assert events == ["configure", "bind-inner", "parallelize"]
    assert model.language_model.generate_reasoner_text("value") == "injected:value"

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Native-model loss bindings, effective defaults and projection ownership."""

from copy import deepcopy
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from cosmos_framework.configs.base.defaults.reasoner_policy import PolicyConfig
from cosmos_framework.model.reasoner.fused_ce import FusedWeightedCEModelSpec, FusedWeightedCEOutput
from cosmos_framework.model.reasoner.hf_model import HFModel
from cosmos_framework.model.reasoner.qwen35_caption import losses as ce
from cosmos_framework.runtime.manifests.reasoner import (
    _patch_tied_output_embedding_forward,
    build_hf_model,
)
from cosmos_framework.runtime.manifests.reasoner_fused_ce import configure_fused_weighted_ce
from cosmos_framework.trainer.pipelines.reasoner import losses as trainer_losses

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Backbone(nn.Module):
    embedding: nn.Embedding
    media_scale: nn.Parameter
    last_kwargs: dict[str, Any]

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(29, 7)
        self.media_scale = nn.Parameter(torch.randn(7))
        self.last_kwargs = {}

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
        self.last_kwargs = kwargs
        hidden = self.embedding(input_ids)
        pixels = kwargs.get("pixel_values")
        if pixels is not None:
            hidden = hidden + pixels.mean() * self.media_scale
        return SimpleNamespace(last_hidden_state=hidden)


class _NativeRoot(nn.Module):
    config: SimpleNamespace
    model: _Backbone
    lm_head: nn.Linear

    def __init__(self, model_type: str) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type=model_type,
            vision_config=SimpleNamespace(),
            auto_map={"AutoModel": "native.Model"},
        )
        self.model = _Backbone()
        self.lm_head = nn.Linear(7, 29, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        del labels
        hidden = self.model(input_ids, position_ids=position_ids, pixel_values=pixel_values, **kwargs).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(hidden.to(self.lm_head.weight.dtype)).float())


def _wrapper(model: _NativeRoot) -> HFModel:
    wrapper = HFModel.__new__(HFModel)
    nn.Module.__init__(wrapper)
    wrapper.model = model
    wrapper.hf_config = model.config
    return wrapper


def _batch(packed: bool) -> tuple[dict[str, Any], torch.Tensor]:
    ids = torch.arange(11).reshape(1, 11)
    labels = ids.clone()
    labels[:, :2] = -100
    labels[:, 4] = -100
    positions = ids.unsqueeze(0).expand(3, -1, -1)
    kwargs: dict[str, Any] = dict(
        input_ids=ids,
        position_ids=positions,
        pixel_values=torch.tensor([[0.25, 0.75]]),
    )
    if packed:
        boundaries = torch.tensor([0, 4, 11], dtype=torch.int32)
        kwargs.update(cu_seq_lens_q=boundaries, cu_seq_lens_k=boundaries, max_length_q=7, max_length_k=7)
    return kwargs, labels


@pytest.mark.parametrize(
    ("model_type", "packed"),
    [
        ("qwen3_vl", False),
        ("qwen3_vl", True),
        ("qwen3_vl_moe", False),
        ("qwen3_vl_moe", True),
        ("nemotron_siglip2", False),
        ("nemotron_siglip2", True),
    ],
)
def test_shared_binding_preserves_objective_gradients_and_native_inputs(model_type: str, packed: bool) -> None:
    torch.manual_seed(723)
    model = _NativeRoot(model_type)
    reference = deepcopy(model)
    original_keys = tuple(model.state_dict())
    wrapper = _wrapper(model)
    configure_fused_weighted_ce(model, wrapper.fused_weighted_ce_spec(), exponent=0.5, chunk_size=3)
    kwargs, labels = _batch(packed)
    actual = model(**kwargs, labels=labels)
    assert isinstance(actual, FusedWeightedCEOutput)
    hidden = reference.model(**kwargs).last_hidden_state
    reference_result = trainer_losses.weighted_cross_entropy_loss(
        F.linear(hidden, reference.lm_head.weight),
        labels,
        exponent=0.5,
        cu_seq_lens=kwargs.get("cu_seq_lens_q"),
        return_stats=True,
    )
    assert isinstance(reference_result, tuple)
    expected, expected_stats = reference_result
    torch.testing.assert_close(actual.loss, expected, rtol=1e-5, atol=1e-6)
    actual_gradients = torch.autograd.grad(actual.loss * 0.137, tuple(model.parameters()))
    expected_gradients = torch.autograd.grad(expected * 0.137, tuple(reference.parameters()))
    for actual_grad, expected_grad in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-6)
    for key in expected_stats.__dataclass_fields__:
        torch.testing.assert_close(
            getattr(actual.stats, key).float(), getattr(expected_stats, key).float(), rtol=1e-5, atol=1e-5
        )
    assert tuple(model.state_dict()) == original_keys
    received = model.model.last_kwargs
    assert received["position_ids"] is kwargs["position_ids"]
    assert received["pixel_values"] is kwargs["pixel_values"]
    if model_type == "nemotron_siglip2" and packed:
        assert received["packing_args"]["cu_seqlens"] is kwargs["cu_seq_lens_q"]
        assert received["packing_args"]["max_seqlen_in_batch"] == 7
        assert "cu_seq_lens_q" not in received
    elif packed:
        assert received["cu_seq_lens_q"] is kwargs["cu_seq_lens_q"]


@pytest.mark.parametrize("model_type", ["qwen3_vl", "qwen3_vl_moe", "nemotron_siglip2"])
@pytest.mark.parametrize("backend", ["segmented", "chunked"])
def test_shared_binding_preserves_detached_tied_output_gradients(
    model_type: str, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def scalar(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, ignore_index: int) -> torch.Tensor:
        return F.cross_entropy(F.linear(hidden, weight), targets, ignore_index=ignore_index, reduction="sum")

    monkeypatch.setattr(ce, "_fused_linear_ce_sum", scalar)
    torch.manual_seed(724)
    model = _NativeRoot(model_type)
    model.lm_head.weight = model.model.embedding.weight
    _patch_tied_output_embedding_forward(model)
    reference = deepcopy(model)
    configure_fused_weighted_ce(model, _wrapper(model).fused_weighted_ce_spec(), exponent=0.5, backend=backend)
    kwargs, labels = _batch(False)
    actual = model(**kwargs, labels=labels)
    expected = trainer_losses.weighted_cross_entropy_loss(reference(**kwargs).logits, labels, exponent=0.5)
    assert isinstance(expected, torch.Tensor)
    torch.testing.assert_close(actual.loss, expected, rtol=1e-5, atol=1e-6)
    actual.loss.backward()
    expected.backward()
    actual_gradient = model.model.embedding.weight.grad
    reference_gradient = reference.model.embedding.weight.grad
    assert actual_gradient is not None and reference_gradient is not None
    torch.testing.assert_close(actual_gradient, reference_gradient, rtol=1e-5, atol=1e-6)
    # Unused input rows must not receive a gradient through the tied output projection.
    assert torch.count_nonzero(actual_gradient[11:]) == 0


def test_explicit_binding_needs_no_model_name_and_reads_the_current_head() -> None:
    model = _NativeRoot("opaque_architecture")
    old_head = model.lm_head

    def hidden(*args: Any, **kwargs: Any) -> torch.Tensor:
        return model.model(*args, **kwargs).last_hidden_state

    def weight() -> torch.Tensor:
        return model.lm_head.weight

    original_keys = tuple(model.state_dict())
    configure_fused_weighted_ce(model, FusedWeightedCEModelSpec(hidden, weight), exponent=0.5)
    model.lm_head = nn.Linear(7, 29, bias=False)
    kwargs, labels = _batch(False)
    output = model(**kwargs, labels=labels)
    output.loss.backward()
    assert old_head.weight.grad is None
    assert model.lm_head.weight.grad is not None
    assert tuple(model.state_dict()) == original_keys


@pytest.mark.parametrize("enabled", [False, True])
def test_hf_default_backend_keeps_unfused_models_and_enables_shared_fused_loss(
    enabled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = _NativeRoot("nemotron_siglip2")
    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.reasoner.AutoConfig.from_pretrained",
        MagicMock(return_value=native.config),
    )
    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.reasoner.AutoModel.from_config",
        MagicMock(return_value=native),
    )
    monkeypatch.setenv("COSMOS_FRAMEWORK_VALIDATION_VIDEO_FEATURE_CACHE_SIZE", "0")
    policy = PolicyConfig(use_weighted_ce=True, enable_fused_weighted_ce=enabled)
    wrapper = build_hf_model(
        "unused",
        dtype=torch.float32,
        attn_implementation="eager",
        enable_fused_weighted_ce=policy.enable_fused_weighted_ce,
        fused_weighted_ce_backend=policy.fused_weighted_ce_backend,
        fused_weighted_ce_chunk_size=policy.fused_weighted_ce_chunk_size,
    )
    kwargs, labels = _batch(False)
    actual = wrapper(**kwargs, labels=labels)
    if enabled:
        assert isinstance(actual, FusedWeightedCEOutput)
        actual.loss.backward()
        assert native.lm_head.weight.grad is not None
    else:
        assert isinstance(actual, torch.Tensor)
        assert actual.shape == (1, 11, 29)


def test_direct_loss_call_preserves_segmented_arithmetic(monkeypatch: pytest.MonkeyPatch) -> None:
    def scalar(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, ignore_index: int) -> torch.Tensor:
        return F.cross_entropy(F.linear(hidden, weight).float(), targets, ignore_index=ignore_index, reduction="sum")

    def unexpected_chunked(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise AssertionError("Direct callers must retain their existing scalar CE implementation")

    monkeypatch.setattr(ce, "_fused_linear_ce_sum", scalar)
    monkeypatch.setattr(ce, "chunked_conversation_ce", unexpected_chunked)
    torch.manual_seed(720)
    hidden = torch.randn(2, 11, 7, requires_grad=True)
    weight = torch.randn(29, 7, requires_grad=True)
    labels = torch.arange(22).reshape(2, 11)
    labels[:, :3] = -100
    actual, actual_stats = ce.fused_weighted_cross_entropy_loss(hidden, labels, weight, exponent=0.5)
    reference_result = trainer_losses.weighted_cross_entropy_loss(
        F.linear(hidden, weight), labels, exponent=0.5, return_stats=True
    )
    assert isinstance(reference_result, tuple)
    expected, expected_stats = reference_result
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(
        torch.autograd.grad(actual, (hidden, weight)),
        torch.autograd.grad(expected, (hidden, weight)),
        strict=True,
    ):
        torch.testing.assert_close(actual_grad, expected_grad)
    for name in expected_stats.__dataclass_fields__:
        torch.testing.assert_close(getattr(actual_stats, name), getattr(expected_stats, name))


def test_explicit_segmented_override_retains_the_native_path(monkeypatch: pytest.MonkeyPatch) -> None:
    def scalar(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, ignore_index: int) -> torch.Tensor:
        return F.cross_entropy(F.linear(hidden, weight).float(), targets, ignore_index=ignore_index, reduction="sum")

    monkeypatch.setattr(ce, "_fused_linear_ce_sum", scalar)
    model = _NativeRoot("nemotron_siglip2")
    reference = deepcopy(model)
    configure_fused_weighted_ce(model, _wrapper(model).fused_weighted_ce_spec(), exponent=0.5, backend="segmented")
    kwargs, labels = _batch(False)
    actual = model(**kwargs, labels=labels)
    expected = trainer_losses.weighted_cross_entropy_loss(reference(**kwargs).logits, labels, 0.5)
    assert isinstance(expected, torch.Tensor)
    # The explicit legacy choice retains the same objective and parameter gradients.
    torch.testing.assert_close(actual.loss, expected, rtol=1e-5, atol=1e-6)
    for actual_grad, expected_grad in zip(
        torch.autograd.grad(actual.loss, tuple(model.parameters())),
        torch.autograd.grad(expected, tuple(reference.parameters())),
        strict=True,
    ):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("invalid", ["incomplete", "different_k"])
def test_native_packed_metadata_cannot_be_dropped_silently(invalid: str) -> None:
    model = _NativeRoot("nemotron_siglip2")
    configure_fused_weighted_ce(model, _wrapper(model).fused_weighted_ce_spec(), exponent=0.5)
    kwargs, labels = _batch(True)
    if invalid == "incomplete":
        kwargs.pop("cu_seq_lens_q")
    else:
        kwargs["cu_seq_lens_k"] = kwargs["cu_seq_lens_k"].clone()
    with pytest.raises(ValueError, match="packed|packing"):
        model(**kwargs, labels=labels)
    assert not model.model.last_kwargs


def test_signemo_preserves_native_projection_input_precision() -> None:
    model = _NativeRoot("nemotron_siglip2").bfloat16()
    model.lm_head.float()
    reference = deepcopy(model)
    configure_fused_weighted_ce(model, _wrapper(model).fused_weighted_ce_spec(), exponent=0.5)
    kwargs, labels = _batch(False)
    kwargs["pixel_values"] = kwargs["pixel_values"].bfloat16()
    actual = model(**kwargs, labels=labels)
    expected = trainer_losses.weighted_cross_entropy_loss(reference(**kwargs).logits, labels, exponent=0.5)
    assert isinstance(expected, torch.Tensor)
    torch.testing.assert_close(actual.loss, expected, atol=0.02, rtol=0.01)
    actual.loss.backward()
    expected.backward()
    assert model.lm_head.weight.grad is not None and reference.lm_head.weight.grad is not None
    assert model.lm_head.weight.grad.dtype == torch.float32
    torch.testing.assert_close(model.lm_head.weight.grad, reference.lm_head.weight.grad, atol=0.005, rtol=0.05)

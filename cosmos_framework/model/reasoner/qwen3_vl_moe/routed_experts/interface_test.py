# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Portable contract tests; GPU/model coverage lives in the adapter benchmark."""

import copy
import sys

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import interface, native
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import (
    BackendUnavailable,
    MoEBackendConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import (
    MoEExperts,
    configure_moe,
    configure_moe_grouped_gemm,
    prepare_moe,
)

pytestmark = pytest.mark.L0


def _experts(config: MoEBackendConfig | None = None) -> MoEExperts:
    module = MoEExperts(16, 8, 4, 2, backend_config=config)
    module.init_weights(torch.device("cpu"))
    return module


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.randn(5, 16, requires_grad=True)  # [T,D]
    scores = torch.rand(5, 2, requires_grad=True)  # [T,K]
    ids = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 2], [1, 3]])  # [T,K]
    counts = torch.bincount(ids.flatten(), minlength=4).int()  # [E]
    return x, scores, ids, counts


def test_default_native_and_canonical_state() -> None:
    module = _experts()
    assert module.backend_config == MoEBackendConfig()
    assert set(module.state_dict()) == {"gate_up_proj", "down_proj"}
    # Output-first storage: [E,2I,D] / [E,D,I].
    assert module.gate_up_proj.shape == (4, 16, 16)
    assert module.down_proj.shape == (4, 16, 8)


@pytest.mark.parametrize("backend", ["auto", "deep_gemm", "flash_infer_cutedsl", "flash_infer_cutlass"])
@pytest.mark.parametrize("training", [True, False])
def test_gradients_use_native_even_in_eval(backend: str, training: bool) -> None:
    module = _experts(MoEBackendConfig(backend=backend)).train(training)
    reference = copy.deepcopy(module)
    configure_moe(reference, MoEBackendConfig())
    x, scores, ids, counts = _inputs()  # [T,D], 2x[T,K], [E]
    output = module(x, scores, ids, counts)  # [T,D]
    expected = reference(x, scores, ids, counts)  # [T,D]
    targets = (x, scores, module.gate_up_proj, module.down_proj)
    actual_grads = torch.autograd.grad(output.sum(), targets)  # input, score, and expert gradients
    expected_grads = torch.autograd.grad(expected.sum(), (x, scores, reference.gate_up_proj, reference.down_proj))
    torch.testing.assert_close(output, expected)
    for actual, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected_grad)
    assert module.selected_backend == "native"


def test_auto_cpu_falls_back_without_importing_optional_packages() -> None:
    before = {name for name in sys.modules if name.startswith(("deep_gemm", "flashinfer"))}
    module = _experts(MoEBackendConfig(backend="auto")).eval()
    assert prepare_moe(module, 5) == {"": "native"}
    assert "CUDA BF16" in (module.fallback_reason or "")
    with torch.no_grad():
        module(*_inputs())  # [T,D]
    assert {name for name in sys.modules if name.startswith(("deep_gemm", "flashinfer"))} == before


def test_explicit_unsupported_backend_and_invalid_config() -> None:
    with pytest.raises(BackendUnavailable, match="CUDA BF16"):
        _experts(MoEBackendConfig(backend="deep_gemm")).eval().prepare(5)
    with pytest.raises(ValueError, match="Unsupported MoE backend"):
        MoEBackendConfig(backend="unknown")
    with pytest.raises(ValueError, match="explicit"):
        MoEBackendConfig(backend="auto", precision="nvfp4")
    with pytest.raises(ValueError, match="Unsupported MoE grouped GEMM"):
        MoEBackendConfig(grouped_gemm="cutlass")


def test_configure_moe_grouped_gemm_changes_only_the_given_models_grouped_gemm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only ``grouped_gemm`` changes, only in the given model; the inference backend and precision stay."""
    checks = []
    monkeypatch.setattr(interface, "_quack_unavailable", lambda: checks.append(True))  # CPU test: quack can run
    inference = MoEBackendConfig(backend="deep_gemm")
    quack_model = torch.nn.ModuleList(_experts(inference) for _ in range(3))
    torch_model = torch.nn.ModuleList(_experts(inference) for _ in range(3))
    assert configure_moe_grouped_gemm(quack_model, "quack_dynamic") == 3
    assert [experts.backend_config for experts in quack_model] == [
        MoEBackendConfig(backend="deep_gemm", grouped_gemm="quack_dynamic")
    ] * 3
    assert [experts.backend_config for experts in torch_model] == [inference] * 3
    assert len(checks) == 1
    assert configure_moe_grouped_gemm(quack_model, "torch") == 3
    assert [experts.backend_config for experts in quack_model] == [inference] * 3
    assert len(checks) == 1  # "torch" needs no availability check


def test_configure_moe_grouped_gemm_rejects_bad_choices_before_changing_anything(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(interface, "_quack_unavailable", lambda: None)
    model = torch.nn.ModuleList([_experts()])
    with pytest.raises(ValueError, match="Unsupported MoE grouped GEMM"):
        configure_moe_grouped_gemm(model, "cutlass")
    assert model[0].backend_config == MoEBackendConfig()
    with pytest.raises(ValueError, match="needs a model with routed MoE experts"):
        configure_moe_grouped_gemm(torch.nn.Linear(2, 2), "quack_dynamic")
    assert configure_moe_grouped_gemm(torch.nn.Linear(2, 2), "torch") == 0


def test_configure_moe_grouped_gemm_falls_back_to_torch_where_quack_cannot_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where quack cannot run, the experts keep torch._grouped_mm and their other fields, with a warning."""
    reason = "quack_grouped_mm needs an SM100 GPU; this one is SM90"
    monkeypatch.setattr(interface, "_quack_unavailable", lambda: reason)
    inference = MoEBackendConfig(backend="flash_infer_cutlass", precision="nvfp4")
    model = torch.nn.ModuleList([_experts(inference)])
    assert configure_moe_grouped_gemm(model, "quack_dynamic") == 1
    assert model[0].backend_config == inference  # grouped_gemm stays "torch"; backend and precision are untouched


def test_quack_unavailable_names_the_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert "CUDA" in interface._quack_unavailable()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    assert "SM90" in interface._quack_unavailable()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 3))
    monkeypatch.setattr(interface.importlib.util, "find_spec", lambda name: None)
    assert "quack-kernels" in interface._quack_unavailable()


def test_padding_with_nonfinite_values_is_inert_in_forward_and_backward() -> None:
    module = _experts()
    x, scores, ids, _ = _inputs()  # [T,D], 2x[T,K], [E]
    mask = torch.tensor([True, True, True, False, False])  # [T]
    with torch.no_grad():
        x[3:].fill_(float("nan"))  # [2,D]
        scores[3:].fill_(float("nan"))  # [2,K]
        ids[3:].fill_(-1)  # [2,K]
    counts = torch.bincount(ids[:3].flatten(), minlength=4).int()  # [E]
    actual = module(x, scores, ids, counts, mask)  # [T,D]
    expected = module(x[:3], scores[:3], ids[:3], counts)  # [3,D]
    torch.testing.assert_close(actual[:3], expected)
    assert torch.count_nonzero(actual[3:]) == 0
    actual.sum().backward()
    for tensor in (x, scores, module.gate_up_proj, module.down_proj):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
    assert torch.count_nonzero(x.grad[3:]) == 0
    assert torch.count_nonzero(scores.grad[3:]) == 0


@pytest.mark.parametrize("reentrant", [False, True])
def test_optimizer_checkpointing_and_state_round_trip(reentrant: bool) -> None:
    module = _experts(MoEBackendConfig(backend="auto"))
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.01)
    x, scores, ids, counts = _inputs()  # [T,D], 2x[T,K], [E]
    before = module.gate_up_proj.detach().clone()  # [E,2I,D]
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        output = checkpoint(module, x, scores, ids, counts, use_reentrant=reentrant)  # [T,D]
        output.square().sum().backward()
        optimizer.step()
    assert not torch.equal(before, module.gate_up_proj)
    restored = _experts()
    restored.load_state_dict(module.state_dict(), strict=True)
    torch.testing.assert_close(restored(x, scores, ids, counts), module(x, scores, ids, counts))


def test_scores_must_be_fp32() -> None:
    """The routers produce fp32 scores and the experts weight with them unrounded: other dtypes are rejected."""
    x, scores, ids, counts = _inputs()  # [T,D], 2x[T,K], [E]
    plain = native.NativeMoEExperts(16, 8, 4, 2)
    plain.init_weights()
    for module in (_experts(), plain):
        for dtype in (torch.bfloat16, torch.float64):
            with pytest.raises(ValueError, match="must be fp32"):
                module(x, scores.detach().to(dtype), ids, counts)


def test_empty_tokens_and_all_masked() -> None:
    module = _experts()
    x, scores, ids, counts = _inputs()  # [T,D], 2x[T,K], [E]
    counts = torch.zeros_like(counts)  # [E]
    empty = module(x[:0], scores[:0], ids[:0], counts)  # [0,D]
    assert empty.shape == (0, 16)
    empty.sum().backward()
    assert module.gate_up_proj.grad is not None
    masked = module(x, scores, ids, counts, torch.zeros(5, dtype=torch.bool))  # [T,D]
    assert torch.count_nonzero(masked) == 0


def test_native_fullgraph() -> None:
    module = _experts()
    inputs = _inputs()  # [T,D], 2x[T,K], [E]
    compiled = torch.compile(module, backend="aot_eager", fullgraph=True)
    torch.testing.assert_close(compiled(*inputs), module(*inputs))


def test_package_exports_the_defining_classes() -> None:
    from cosmos_framework.model.reasoner.qwen3_vl_moe import routed_experts

    assert routed_experts.__all__ == ["MoEBackendConfig", "MoEExperts"]
    assert routed_experts.MoEExperts is MoEExperts
    assert routed_experts.MoEBackendConfig is MoEBackendConfig

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Portable contract tests; GPU/model coverage lives in the adapter benchmark."""

import copy
import sys

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import (
    BackendUnavailable,
    MoEBackendConfig,
    MoEExperts,
    configure_moe,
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
    before = module.gate_up_proj.detach().clone()  # [E,D,2I]
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        output = checkpoint(module, x, scores, ids, counts, use_reentrant=reentrant)  # [T,D]
        output.square().sum().backward()
        optimizer.step()
    assert not torch.equal(before, module.gate_up_proj)
    restored = _experts()
    restored.load_state_dict(module.state_dict(), strict=True)
    torch.testing.assert_close(restored(x, scores, ids, counts), module(x, scores, ids, counts))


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

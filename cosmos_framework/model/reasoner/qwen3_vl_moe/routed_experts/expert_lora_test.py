# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Per-expert LoRA adapters of the routed experts (``NativeMoEExperts.add_expert_lora``).

The adapted forward must equal the plain forward on the merged weights, on the portable path the CPU takes and on
the grouped-GEMM path training takes on a GPU; zero-initialized adapters must leave the module's output unchanged.
"""

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import native
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import (
    MoEBackendConfig,
    MoEExperts,
)

pytestmark = pytest.mark.L0

HIDDEN: int = 16
INTERMEDIATE: int = 8
EXPERTS: int = 4
TOP_K: int = 2
RANK: int = 8
ALPHA: float = 16.0
FACTORS: tuple[str, ...] = ("lora_A_gate_up", "lora_B_gate_up", "lora_A_down", "lora_B_down")


def _experts(config: MoEBackendConfig | None = None) -> MoEExperts:
    module = MoEExperts(HIDDEN, INTERMEDIATE, EXPERTS, TOP_K, backend_config=config)
    module.init_weights(torch.device("cpu"))
    return module


def _adapted(config: MoEBackendConfig | None = None, *, random_b: bool = True) -> MoEExperts:
    module = _experts(config)
    module.add_expert_lora(RANK, ALPHA)
    module.init_expert_lora_weights()
    if random_b:
        with torch.no_grad():
            module.lora_B_gate_up.normal_(std=0.05)  # [E,r,2I]
            module.lora_B_down.normal_(std=0.05)  # [E,r,D]
    return module


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.randn(5, HIDDEN, requires_grad=True)  # [T,D]
    scores = torch.rand(5, TOP_K, requires_grad=True)  # [T,K]
    ids = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 2], [1, 3]])  # [T,K]
    counts = torch.bincount(ids.flatten(), minlength=EXPERTS).int()  # [E]
    return x, scores, ids, counts


@pytest.mark.CPU
def test_attached_factors_have_the_documented_names_shapes_and_scale() -> None:
    module = _experts()
    module.add_expert_lora(RANK, ALPHA)
    assert set(module.state_dict()) == {"gate_up_proj", "down_proj", *FACTORS}
    assert module.lora_A_gate_up.shape == (EXPERTS, HIDDEN, RANK)
    assert module.lora_B_gate_up.shape == (EXPERTS, RANK, 2 * INTERMEDIATE)
    assert module.lora_A_down.shape == (EXPERTS, INTERMEDIATE, RANK)
    assert module.lora_B_down.shape == (EXPERTS, RANK, HIDDEN)
    assert (module.lora_rank, module.lora_alpha, module.lora_scale) == (RANK, ALPHA, ALPHA / RANK)
    adapter_parameters = sum(getattr(module, name).numel() for name in FACTORS)
    assert adapter_parameters == EXPERTS * RANK * (2 * HIDDEN + 3 * INTERMEDIATE)
    # The expert weights are recognized by name elsewhere; the factors must not look like them.
    assert all("gate_up_proj" not in name and "down_proj" not in name and "lora_" in name for name in FACTORS)


@pytest.mark.CPU
def test_zero_initialized_adapters_leave_the_output_unchanged() -> None:
    torch.manual_seed(11)
    plain = _experts()
    adapted = copy.deepcopy(plain)
    adapted.add_expert_lora(RANK, ALPHA)
    adapted.init_expert_lora_weights()
    assert float(adapted.lora_B_gate_up.abs().max()) == 0.0 and float(adapted.lora_B_down.abs().max()) == 0.0
    assert float(adapted.lora_A_gate_up.abs().max()) > 0.0 and float(adapted.lora_A_down.abs().max()) > 0.0
    x, scores, ids, counts = _inputs()  # [T,D], 2x[T,K], [E]
    torch.testing.assert_close(adapted(x, scores, ids, counts), plain(x, scores, ids, counts), rtol=0.0, atol=0.0)


@pytest.mark.CPU
def test_adapted_forward_equals_the_forward_on_merged_weights() -> None:
    torch.manual_seed(12)
    adapted = _adapted()
    merged = copy.deepcopy(adapted)
    merged.merge_expert_lora_(strip=True)
    assert merged.lora_rank == 0 and set(merged.state_dict()) == {"gate_up_proj", "down_proj"}
    assert not torch.equal(merged.gate_up_proj, adapted.gate_up_proj)
    x, scores, ids, counts = _inputs()  # [T,D], 2x[T,K], [E]
    output = adapted(x, scores, ids, counts)  # [T,D]
    expected = merged(x, scores, ids, counts)  # [T,D]
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)
    # The adapters change the output: the comparison above is not between two unadapted modules.
    plain = _experts()
    plain.load_state_dict({name: adapted.state_dict()[name] for name in ("gate_up_proj", "down_proj")})
    assert float((output - plain(x, scores, ids, counts)).abs().max()) > 1e-4


@pytest.mark.CPU
def test_merge_without_strip_keeps_the_factors_attached() -> None:
    torch.manual_seed(13)
    adapted = _adapted()
    before = adapted.gate_up_proj.detach().clone()  # [E,2I,D]
    adapted.merge_expert_lora_()
    assert adapted.lora_rank == RANK and set(adapted.state_dict()) == {"gate_up_proj", "down_proj", *FACTORS}
    delta = torch.bmm(adapted.lora_A_gate_up, adapted.lora_B_gate_up).mT  # [E,2I,D]
    torch.testing.assert_close(adapted.gate_up_proj, before + adapted.lora_scale * delta, rtol=1e-5, atol=1e-6)


@pytest.mark.CPU
def test_gradients_reach_all_four_factors_and_match_the_merged_weight_gradients() -> None:
    torch.manual_seed(14)
    adapted = _adapted()
    x, scores, ids, counts = _inputs()  # [T,D], 2x[T,K], [E]
    factors = [getattr(adapted, name) for name in FACTORS]
    grads = torch.autograd.grad(adapted(x, scores, ids, counts).square().sum(), [x, *factors])
    assert all(float(grad.abs().max()) > 0.0 for grad in grads)
    # The input gradient is that of the module with the merged weights.
    merged = copy.deepcopy(adapted)
    merged.merge_expert_lora_(strip=True)
    (expected,) = torch.autograd.grad(merged(x, scores, ids, counts).square().sum(), [x])
    torch.testing.assert_close(grads[0], expected, rtol=1e-4, atol=1e-5)


@pytest.mark.CPU
def test_invalid_settings_and_double_attachment_are_refused() -> None:
    for rank in (0, -8, 4, 12):
        with pytest.raises(ValueError, match="multiple of 8"):
            _experts().add_expert_lora(rank, ALPHA)
    with pytest.raises(ValueError, match="alpha must be positive"):
        _experts().add_expert_lora(RANK, 0.0)
    module = _experts()
    module.add_expert_lora(RANK, ALPHA)
    with pytest.raises(ValueError, match="already attached"):
        module.add_expert_lora(RANK, ALPHA)
    with pytest.raises(ValueError, match="No per-expert LoRA"):
        _experts().init_expert_lora_weights()
    with pytest.raises(ValueError, match="No per-expert LoRA"):
        _experts().merge_expert_lora_()


@pytest.mark.CPU
@pytest.mark.parametrize("backend", ["auto", "deep_gemm", "flash_infer_cutedsl", "flash_infer_cutlass"])
def test_a_module_with_adapters_stays_on_the_native_path_in_inference(backend: str) -> None:
    torch.manual_seed(15)
    adapted = _adapted(MoEBackendConfig(backend=backend)).eval()
    reference = copy.deepcopy(adapted)
    reference.backend_config = MoEBackendConfig()
    x, scores, ids, counts = _inputs()  # [T,D], 2x[T,K], [E]
    with torch.no_grad():
        output = adapted(x, scores, ids, counts)  # [T,D]
        expected = reference(x, scores, ids, counts)  # [T,D]
    torch.testing.assert_close(output, expected, rtol=0.0, atol=0.0)
    assert adapted.selected_backend == "native"


@pytest.mark.CPU
def test_hopper_mega_moe_leaves_a_module_with_adapters_in_canonical_rows() -> None:
    torch.manual_seed(16)
    adapted = _adapted().eval()
    x, scores, ids, counts = _inputs()  # [T,D], 2x[T,K], [E]
    with torch.no_grad():
        expected = adapted(x, scores, ids, counts)  # [T,D]
    rows = adapted.gate_up_proj.detach().clone()  # [E,2I,D]
    assert adapted.reconfigure_moe_backend(MoEBackendConfig(backend="flash_infer_hopper_mega_moe")) is False
    assert adapted._hopper is None and torch.equal(adapted.gate_up_proj, rows)
    with torch.no_grad():
        torch.testing.assert_close(adapted(x, scores, ids, counts), expected, rtol=0.0, atol=0.0)
    assert adapted.selected_backend == "native"
    # Adapters that reach rows a kernel ordered are refused: the native path would read them as canonical.
    adapted._hopper = SimpleNamespace(name="flash_infer_hopper_mega_moe", close=lambda: None)
    with torch.no_grad(), pytest.raises(RuntimeError, match="cannot run LoRA adapters"):
        adapted(x, scores, ids, counts)


@pytest.mark.CPU
def test_expert_lora_factors_reads_modules_without_the_attribute() -> None:
    assert native.expert_lora_factors(torch.nn.Linear(2, 2)) is None
    assert native.expert_lora_factors(_experts()) is None
    factors = native.expert_lora_factors(_adapted())
    assert factors is not None and factors[4] == ALPHA / RANK and len(factors) == 5


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for the grouped-GEMM experts")
def test_grouped_gemm_with_adapters_tracks_the_portable_reference() -> None:
    """The training path (grouped GEMMs in bf16) against the per-expert loop in fp32, with and without adapters."""
    torch.manual_seed(16)
    hidden, intermediate, experts, top_k, rank, tokens = 64, 32, 8, 2, 8, 384
    gate_up = torch.randn(experts, 2 * intermediate, hidden, device="cuda") * 0.05  # [E,2I,D]
    down = torch.randn(experts, hidden, intermediate, device="cuda") * 0.05  # [E,D,I]
    lora = (
        torch.randn(experts, hidden, rank, device="cuda") * 0.1,  # [E,D,r]
        torch.randn(experts, rank, 2 * intermediate, device="cuda") * 0.1,  # [E,r,2I]
        torch.randn(experts, intermediate, rank, device="cuda") * 0.1,  # [E,I,r]
        torch.randn(experts, rank, hidden, device="cuda") * 0.1,  # [E,r,D]
        2.0,
    )
    x = torch.randn(tokens, hidden, device="cuda")  # [T,D]
    scores = torch.rand(tokens, top_k, device="cuda")  # [T,K]
    ids = torch.stack([torch.randperm(experts, device="cuda")[:top_k] for _ in range(tokens)])  # [T,K]
    counts = torch.bincount(ids.flatten(), minlength=experts).int()  # [E]

    def bf16(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(torch.bfloat16)

    lora_bf16 = (bf16(lora[0]), bf16(lora[1]), bf16(lora[2]), bf16(lora[3]), lora[4])
    outputs: dict[bool, torch.Tensor] = {}
    references: dict[bool, torch.Tensor] = {}
    for with_adapters in (False, True):
        outputs[with_adapters] = native.grouped_mm(
            bf16(gate_up),
            bf16(down),
            bf16(x),
            scores,  # fp32, as the routers produce them
            ids,
            counts,
            None,
            lora=lora_bf16 if with_adapters else None,
        ).float()  # [T,D]
        references[with_adapters] = native.naive(
            gate_up, down, F.silu, x, scores, ids, None, lora if with_adapters else None
        )  # [T,D]
    scale = float(references[True].abs().mean())
    for with_adapters in (False, True):
        error = float((outputs[with_adapters] - references[with_adapters]).abs().mean())
        assert error < 0.03 * scale, (with_adapters, error, scale)
    # The adapters' own contribution, not only the base output, is reproduced by the grouped path.
    adapter_reference = references[True] - references[False]  # [T,D]
    adapter_output = outputs[True] - outputs[False]  # [T,D]
    adapter_scale = float(adapter_reference.abs().mean())
    assert adapter_scale > 0.05 * scale
    assert float((adapter_output - adapter_reference).abs().mean()) < 0.06 * adapter_scale

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Loss, gradient, and numerical regression checks for tiled weighted CE."""

import math
from collections.abc import Iterator
from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F

from cosmos_framework.model.reasoner.qwen35_caption.losses import fused_weighted_cross_entropy_loss
from cosmos_framework.trainer.pipelines.reasoner.losses import weighted_cross_entropy_loss

pytestmark = pytest.mark.L0


@pytest.mark.parametrize("exponent", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("all_ignored", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 7, 4096])
@pytest.mark.CPU
def test_chunked_matches_independent_formula(
    exponent: float,
    packed: bool,
    all_ignored: bool,
    chunk_size: int,
) -> None:
    torch.manual_seed(631)
    hidden = torch.randn(1 if packed else 3, 31, 11, requires_grad=True)
    weight = torch.randn(23, 11, requires_grad=True)
    labels = torch.randint(0, 23, hidden.shape[:2])
    labels[:, :4] = -100
    labels[:, 15:19] = -100
    boundaries = torch.tensor([0, 5, 13, 31]) if packed else None
    if packed:
        labels[:, boundaries[:-1]] = -100
    if all_ignored:
        labels.fill_(-100)
    actual, stats = fused_weighted_cross_entropy_loss(
        hidden,
        labels,
        weight,
        exponent=exponent,
        cu_seq_lens=boundaries,
        backend="chunked",
        chunk_size=chunk_size,
    )
    expected, reference_stats = weighted_cross_entropy_loss(
        F.linear(hidden, weight),
        labels,
        exponent,
        cu_seq_lens=boundaries,
        return_stats=True,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    # A non-unit upstream multiplier checks that backward applies conversation
    # weights as well as arbitrary outer loss/gradient-scaler factors.
    actual_grads = torch.autograd.grad(actual * 0.137, (hidden, weight), retain_graph=True)
    reference_grads = torch.autograd.grad(expected * 0.137, (hidden, weight))
    for actual_grad, reference_grad in zip(actual_grads, reference_grads, strict=True):
        torch.testing.assert_close(actual_grad, reference_grad, rtol=1e-5, atol=1e-6)
    for key in stats.__dataclass_fields__:
        torch.testing.assert_close(
            getattr(stats, key).float(), getattr(reference_stats, key).float(), rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize("backend", ["bad", "chunked"])
@pytest.mark.CPU
def test_invalid_configuration(backend: str) -> None:
    message = "Unknown fused weighted CE backend" if backend == "bad" else "chunk_size must be positive"
    with pytest.raises(ValueError, match=message):
        fused_weighted_cross_entropy_loss(
            torch.zeros(1, 4, 3),
            torch.zeros(1, 4, dtype=torch.long),
            torch.zeros(5, 3),
            exponent=0.5,
            backend=backend,
            chunk_size=0 if backend == "chunked" else 1,
        )


@pytest.fixture
def strict_fp32_matmul() -> Iterator[None]:
    # The container defaults to TF32 ("high"), whose rounding depends on GEMM
    # geometry. Use full FP32 when checking the strict FP32 reference tolerance.
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.usefixtures("strict_fp32_matmul")
@pytest.mark.parametrize("chunk_size", [7, 1024, 4096])
@pytest.mark.parametrize("precision", ["float32", "float16", "bfloat16", "autocast_float16", "autocast_bfloat16"])
@pytest.mark.GPU
def test_cuda_gradients(chunk_size: int, precision: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    pytest.importorskip("liger_kernel")
    torch.manual_seed(633)
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(precision, torch.float32)
    hidden = torch.randn(1, 97, 64, dtype=dtype, device="cuda", requires_grad=True)
    weight = torch.randn(257, 64, dtype=dtype, device="cuda", requires_grad=True)
    labels = torch.randint(0, 257, (1, 97), device="cuda")
    labels[:, :12] = -100
    labels[:, 31] = -100
    boundaries = torch.tensor([0, 31, 60, 97])
    autocast_dtype = torch.float16 if precision == "autocast_float16" else torch.bfloat16
    context = torch.autocast("cuda", dtype=autocast_dtype) if precision.startswith("autocast_") else nullcontext()
    with context:
        actual, stats = fused_weighted_cross_entropy_loss(
            hidden,
            labels,
            weight,
            exponent=0.5,
            cu_seq_lens=boundaries,
            backend="chunked",
            chunk_size=chunk_size,
        )
        expected, reference_stats = weighted_cross_entropy_loss(
            F.linear(hidden, weight),
            labels,
            0.5,
            cu_seq_lens=boundaries,
            return_stats=True,
        )
    torch.testing.assert_close(
        actual, expected, atol=1e-5 if precision == "float32" else 0.02, rtol=1e-5 if precision == "float32" else 0.01
    )
    for actual_grad, reference_grad in zip(
        torch.autograd.grad(actual, (hidden, weight), retain_graph=True),
        torch.autograd.grad(expected, (hidden, weight)),
        strict=True,
    ):
        torch.testing.assert_close(
            actual_grad,
            reference_grad,
            atol=1e-6 if precision == "float32" else 0.005,
            rtol=1e-5 if precision == "float32" else 0.05,
        )
    for key in stats.__dataclass_fields__:
        torch.testing.assert_close(
            getattr(stats, key).float(), getattr(reference_stats, key).float(), atol=0.03, rtol=0.01
        )


@pytest.mark.parametrize("train_hidden", [False, True])
@pytest.mark.CPU
def test_accumulation_with_unequal_supervision(train_hidden: bool) -> None:
    torch.manual_seed(777)
    weight = torch.randn(19, 7, requires_grad=True)
    hidden = [torch.randn(2, 11, 7, requires_grad=train_hidden) for _ in range(2)]
    labels = [torch.randint(0, 19, (2, 11)) for _ in range(2)]
    labels[0][:, :9] = -100
    labels[1][0, :] = -100
    outputs = [
        fused_weighted_cross_entropy_loss(h, y, weight, exponent=0.5, backend="chunked", chunk_size=3)
        for h, y in zip(hidden, labels, strict=True)
    ]
    references = [
        weighted_cross_entropy_loss(F.linear(h, weight), y, 0.5, return_stats=True)
        for h, y in zip(hidden, labels, strict=True)
    ]
    denominator = sum(stats.global_objective_denominator for _, stats in outputs)
    actual = sum(loss * stats.global_objective_denominator for loss, stats in outputs) / denominator
    expected = sum(loss * stats.global_objective_denominator for loss, stats in references) / denominator
    parameters = (weight, *hidden) if train_hidden else (weight,)
    for actual_grad, reference_grad in zip(
        torch.autograd.grad(actual, parameters, retain_graph=True),
        torch.autograd.grad(expected, parameters),
        strict=True,
    ):
        torch.testing.assert_close(actual_grad, reference_grad, atol=1e-6, rtol=1e-5)


# The FP16 case runs a 1025 x 65536 head on the CPU: 5 s on an idle 4-CPU node, past 60 s on a shared CI runner.
@pytest.mark.timeout(240)
@pytest.mark.parametrize(
    "device",
    [pytest.param("cpu", marks=pytest.mark.CPU), pytest.param("cuda", marks=pytest.mark.GPU)],
)
@pytest.mark.parametrize("upstream_scale", [1.0, 0.137])
@pytest.mark.parametrize(
    ("dtype", "sequence_length", "vocabulary", "chunk_size"),
    [(torch.bfloat16, 9, 256, 4), (torch.float16, 1025, 65536, 128)],
)
def test_identical_head_rows_have_zero_hidden_gradient(
    device: str,
    upstream_scale: float,
    dtype: torch.dtype,
    sequence_length: int,
    vocabulary: int,
    chunk_size: int,
) -> None:
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA is required")
        pytest.importorskip("liger_kernel")
    # Identical head rows make every logit share the same hidden-dependent shift.
    # CE is constant in that shift, including with a non-unit outer loss scale.
    torch.manual_seed(641)
    # With 1024 supervised tokens and 65536 identical head rows, scaling the
    # FP16 vocabulary derivative first erases the non-target probabilities.
    hidden = torch.randn(1, sequence_length, 64, device=device, dtype=dtype, requires_grad=True)
    weight = torch.ones(vocabulary, 64, device=device, dtype=dtype, requires_grad=True)
    labels = torch.zeros(1, sequence_length, device=device, dtype=torch.long)
    labels[:, 0] = -100
    loss, _ = fused_weighted_cross_entropy_loss(
        hidden, labels, weight, exponent=0.5, backend="chunked", chunk_size=chunk_size
    )
    torch.testing.assert_close(loss, torch.tensor(math.log(vocabulary), device=device), rtol=1e-5, atol=1e-5)
    gradient = torch.autograd.grad(loss * upstream_scale, hidden)[0]
    torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=0)


@pytest.mark.usefixtures("strict_fp32_matmul")
@pytest.mark.parametrize(
    "device",
    [pytest.param("cpu", marks=pytest.mark.CPU), pytest.param("cuda", marks=pytest.mark.GPU)],
)
def test_fp32_head_retains_accumulator_precision(device: str) -> None:
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA is required")
        pytest.importorskip("liger_kernel")
    torch.manual_seed(647)
    hidden = torch.randn(1, 97, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    weight = (torch.randn(257, 64, device=device) * 0.1).requires_grad_(True)
    labels = torch.randint(0, 257, (1, 97), device=device)
    labels[:, ::4] = -100
    labels[:, [0, 31, 60]] = -100
    boundaries = torch.tensor([0, 31, 60, 97])
    actual, stats = fused_weighted_cross_entropy_loss(
        hidden, labels, weight, exponent=0.5, cu_seq_lens=boundaries, backend="chunked", chunk_size=7
    )
    # The forward uses a BF16 compute copy of the FP32 master weight. The
    # independent oracle differentiates that quantized value in FP32.
    reference_weight = weight.detach().bfloat16().float().requires_grad_(True)
    expected, reference_stats = weighted_cross_entropy_loss(
        F.linear(hidden.detach().float(), reference_weight),
        labels,
        0.5,
        cu_seq_lens=boundaries,
        return_stats=True,
    )
    actual_gradient = torch.autograd.grad(actual * 0.137, weight)[0]
    reference_gradient = torch.autograd.grad(expected * 0.137, reference_weight)[0]
    assert actual_gradient.dtype == torch.float32
    # A BF16 compute cast must not quantize the accumulated FP32 master
    # gradient. This catches a lost FP32 fan-in even within BF16 tolerances.
    assert torch.any(actual_gradient != actual_gradient.bfloat16().float())
    torch.testing.assert_close(actual_gradient, reference_gradient, atol=0.005, rtol=0.05)
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.01)
    for key in stats.__dataclass_fields__:
        torch.testing.assert_close(
            getattr(stats, key).float(), getattr(reference_stats, key).float(), atol=0.03, rtol=0.01
        )


@pytest.mark.usefixtures("strict_fp32_matmul")
@pytest.mark.GPU
def test_autocast_head_gradient_depends_on_quantized_inputs() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    pytest.importorskip("liger_kernel")
    torch.manual_seed(653)
    original = torch.randn(1, 97, 64, device="cuda", dtype=torch.bfloat16).float()
    perturbed = original * (1 + 2**-11)
    torch.testing.assert_close(original.bfloat16(), perturbed.bfloat16(), rtol=0, atol=0)
    weight = (torch.randn(257, 64, device="cuda") * 0.1).requires_grad_(True)
    labels = torch.randint(0, 257, (1, 97), device="cuda")
    labels[:, ::4] = -100
    labels[:, [0, 31, 60]] = -100
    boundaries = torch.tensor([0, 31, 60, 97])
    losses, gradients = [], []
    for values in [original, perturbed]:
        hidden = values.detach().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = fused_weighted_cross_entropy_loss(
                hidden, labels, weight, exponent=0.5, cu_seq_lens=boundaries, backend="chunked", chunk_size=7
            )
        losses.append(loss.detach())
        gradients.append(torch.autograd.grad(loss * 0.137, weight)[0])
    # The projection saw exactly the same BF16 values, so changes within
    # those rounding bins must not alter either loss or the head gradient.
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)


@pytest.mark.parametrize("precision", ["highest", "high"])
@pytest.mark.GPU
def test_bf16_head_accuracy_vs_segmented(precision: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    pytest.importorskip("liger_kernel")
    torch.manual_seed(661)
    lengths = [2, 4, 8, 16, 32, 64, 128, 258] * 4
    boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
    hidden = torch.randn(1, boundaries[-1], 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = (torch.randn(4096, 128, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    labels = torch.randint(0, 4096, (1, boundaries[-1]), device="cuda")
    labels[:, ::7] = -100
    labels[:, boundaries[:-1]] = -100
    cu_seq_lens = torch.tensor(boundaries, dtype=torch.int32)
    reference_hidden = hidden.detach().double().requires_grad_(True)
    reference_weight = weight.detach().double().requires_grad_(True)
    # CP1's public API shifts for next-token prediction. Packed ownership
    # follows the target position, including ignored conversation starts.
    targets = labels[:, 1:]
    target_boundaries = [max(value - 1, 0) for value in boundaries]
    losses = F.cross_entropy(
        F.linear(reference_hidden[:, :-1], reference_weight).flatten(0, 1), targets.flatten(), reduction="none"
    )
    counts = torch.stack(
        [
            (targets[0, start:stop] != -100).sum()
            for start, stop in zip(target_boundaries[:-1], target_boundaries[1:], strict=True)
        ]
    ).double()
    sums = torch.stack(
        [losses[start:stop].sum() for start, stop in zip(target_boundaries[:-1], target_boundaries[1:], strict=True)]
    )
    reference_loss = (sums / counts.clamp_min(1).sqrt()).sum() / counts.sqrt().sum()
    reference_gradients = torch.autograd.grad(reference_loss * 0.137, (reference_hidden, reference_weight))
    errors: dict[str, float] = {}
    previous_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision(precision)
        for backend in ["segmented", "chunked"]:
            loss, _ = fused_weighted_cross_entropy_loss(
                hidden,
                labels,
                weight,
                exponent=0.5,
                cu_seq_lens=cu_seq_lens,
                backend=backend,
                chunk_size=64,
                recompute=True,
                accumulate_head_grad_fp32=True,
            )
            gradients = torch.autograd.grad(loss * 0.137, (hidden, weight))
            torch.testing.assert_close(loss.double(), reference_loss, atol=0.02, rtol=0.01)
            hidden_error = (gradients[0].double() - reference_gradients[0]).norm() / reference_gradients[0].norm()
            assert hidden_error < 0.05, (backend, precision, float(hidden_error))
            errors[backend] = float(
                (gradients[1].double() - reference_gradients[1]).norm() / reference_gradients[1].norm()
            )
    finally:
        torch.set_float32_matmul_precision(previous_precision)
    # The incoming BF16 head models FSDP's gathered compute parameter; its
    # persistent master can still be FP32. Compare both implementations to
    # independent FP64 arithmetic on exactly those BF16-rounded operands.
    assert errors["chunked"] <= errors["segmented"], f"Local head accumulation lost accuracy: {errors}"

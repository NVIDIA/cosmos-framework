# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Dense-reference comparisons for policy projection statistics and both matrix gradients."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from cosmos_framework.posttrain.algorithm.opd import topk_slice_divergence
from cosmos_framework.posttrain.algorithm.primitives.policy_forward import (
    completion_projection_request,
    completion_token_logprobs,
    project_policy,
)
from cosmos_framework.posttrain.model.tiled_projection import ProjectionBackend, ProjectionRequest, tiled_projection


def _compare(
    device: torch.device,
    dtype: torch.dtype,
    native_temperature: bool,
    beta: float,
    backend: ProjectionBackend = "tiled",
    *,
    vocabulary: int = 19,
    vocab_tile: int = 6,
) -> None:
    rng = torch.Generator(device=device).manual_seed(298)
    hidden = torch.randn(11, 7, device=device, generator=rng, dtype=dtype).requires_grad_()
    weight = (torch.randn(vocabulary, 7, device=device, generator=rng, dtype=dtype) / 3).requires_grad_()
    # The action can coincide with support. Only the support is excluded from the complement.
    reference = torch.randn(11, vocabulary, device=device, generator=rng)
    teacher_logits, ids = reference.topk(4, dim=-1)
    targets = torch.where(torch.arange(11, device=device) % 2 == 0, ids[:, 0], (ids[:, 0] + 1) % vocabulary)
    support = torch.cat((targets[:, None], ids), dim=-1)
    teacher_outside = torch.ones_like(reference, dtype=torch.bool).scatter_(1, ids, False)
    teacher_other = reference.masked_fill(~teacher_outside, -torch.inf).logsumexp(-1)
    teacher = torch.cat((teacher_logits, teacher_other[:, None]), dim=-1) - reference.logsumexp(-1, keepdim=True)

    temperature = 0.67
    request = ProjectionRequest(
        torch.empty((11, 2), dtype=torch.long, device=device),
        support,
        temperature=temperature,
        entropy=True,
        other_start=1,
        native_temperature=native_temperature,
        token_tile=4,
        vocab_tile=vocab_tile,
    )
    retained: list[tuple[int, ...]] = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        retained.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        result = tiled_projection(hidden, weight, request, backend=backend)
    assert (hidden.shape[0], weight.shape[0]) not in retained
    assert not any(len(shape) == 2 and shape[1] in (vocab_tile, weight.shape[0]) for shape in retained)
    logits = F.linear(hidden, weight)
    tempered = (logits / temperature).float() if native_temperature else logits.float() / temperature
    logprobs = tempered.log_softmax(-1)
    expected_selected = logprobs.gather(1, support)
    expected_entropy = -(logprobs.exp() * logprobs).sum(-1)
    expected_other = logprobs.masked_fill(~teacher_outside, -torch.inf).logsumexp(-1)
    candidate = torch.cat((result.selected[:, 1:], result.other[:, None]), dim=-1)
    expected = torch.cat((expected_selected[:, 1:], expected_other[:, None]), dim=-1)
    jsd = topk_slice_divergence(candidate, teacher, beta=beta)
    jsd_ref = topk_slice_divergence(expected, teacher, beta=beta)
    coefficients = torch.linspace(-0.3, 0.7, hidden.shape[0], device=device)
    loss = (coefficients * (jsd + 0.22 * result.entropy - result.selected[:, 0])).sum()
    dense_loss = (coefficients * (jsd_ref + 0.22 * expected_entropy - expected_selected[:, 0])).sum()
    gradients = torch.autograd.grad(loss, (hidden, weight))
    dense_gradients = torch.autograd.grad(dense_loss, (hidden, weight))
    tolerance = {"rtol": 3e-5, "atol": 4e-6} if dtype == torch.float32 else {"rtol": 0.04, "atol": 0.015}
    for actual, wanted in [
        (result.selected, expected_selected),
        (result.entropy, expected_entropy),
        (result.other, expected_other),
        (jsd, jsd_ref),
        *zip(gradients, dense_gradients, strict=True),
    ]:
        torch.testing.assert_close(actual, wanted, **tolerance)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("native_temperature", [True, False])
@pytest.mark.parametrize("beta", [0.0, 0.37, 1.0])
def test_tiled_projection_cpu(native_temperature: bool, beta: float) -> None:
    _compare(torch.device("cpu"), torch.float32, native_temperature, beta)


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("native_temperature", [True, False])
def test_tiled_projection_cuda(dtype: torch.dtype, native_temperature: bool) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for Triton")
    _compare(torch.device("cuda"), dtype, native_temperature, 0.37)


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("native_temperature", [True, False])
def test_fused_projection_cuda(dtype: torch.dtype, native_temperature: bool) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("SM100 or SM103 is required for the fused projection")
    _compare(torch.device("cuda"), dtype, native_temperature, 0.37, backend="fused")


@pytest.mark.L1
@pytest.mark.GPU
def test_fp32_policy_projection_rejects_forced_tf32(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("SM100 or SM103 is required for the fused projection")
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")
    hidden = torch.ones((1, 2), device="cuda", dtype=torch.float32)
    weight = torch.ones((4, 2), device="cuda", dtype=torch.float32)
    request = ProjectionRequest(torch.zeros((1, 2), device="cuda", dtype=torch.long), hidden[:, :1].long())
    for backend in ("tiled", "fused"):
        with pytest.raises(NotImplementedError, match="requires IEEE CUDA matmul"):
            tiled_projection(hidden, weight, request, backend=backend)


def _check_native_bf16_log_softmax_gradient(device: str, backend: ProjectionBackend) -> None:
    # Equal logits cancel the hidden gradient in exact arithmetic. Native BF16
    # log-softmax backward instead exponentiates its rounded saved output.
    hidden = torch.ones((3, 16), device=device, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.full((1111, 16), 0.25, device=device, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.tensor([[0], [512], [1110]], device=device)
    request = ProjectionRequest(
        torch.zeros((3, 2), device=device, dtype=torch.long),
        ids,
        temperature=0.83,
        native_output=True,
        token_tile=2,
        vocab_tile=127,
    )
    logits = F.linear(hidden, weight)
    reference = (logits / request.temperature).log_softmax(-1).gather(1, ids)
    actual = tiled_projection(hidden, weight, request, backend=backend).selected
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    # Isolate the saved-output adjoint from cancellation differences between
    # a dense BF16 GEMM and the provider's FP32 accumulation over tiles.
    (d_logits,) = torch.autograd.grad(reference.sum(), logits)
    expected_grads = (d_logits.float() @ weight.float(), d_logits.float().T @ hidden.float())
    actual_grads = torch.autograd.grad(actual.sum(), (hidden, weight))
    assert expected_grads[0].abs().max() > 0.002
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad.bfloat16(), atol=2e-5, rtol=0.01)


@pytest.mark.L0
@pytest.mark.CPU
def test_native_bf16_log_softmax_gradient_cpu() -> None:
    _check_native_bf16_log_softmax_gradient("cpu", "tiled")


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.parametrize("backend", ["tiled", "fused"])
def test_native_bf16_log_softmax_gradient_cuda(backend: ProjectionBackend) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("SM100 or SM103 is required for the fused projection")
    _check_native_bf16_log_softmax_gradient("cuda", backend)


@pytest.mark.L0
@pytest.mark.CPU
def test_empty_full_and_extreme_complements() -> None:
    hidden = torch.ones((2, 1), requires_grad=True)
    weight = torch.tensor([[100.0], [98.0], [-80.0]], requires_grad=True)
    ids = torch.tensor([[0, 1, 2], [0, 1, -1]])
    request = ProjectionRequest(torch.zeros(2, 2, dtype=torch.long), ids, other_start=0, vocab_tile=2)
    result = tiled_projection(hidden, weight, request)
    reference = F.linear(hidden, weight).log_softmax(-1)
    assert result.other[0].isneginf()
    torch.testing.assert_close(result.other[1], reference[1, 2])
    actual_grad = torch.autograd.grad(result.other[1], (hidden, weight))
    expected_grad = torch.autograd.grad(reference[1, 2], (hidden, weight))
    for actual, expected in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(actual, expected)
    empty = ProjectionRequest(torch.empty(0, 2, dtype=torch.long), ids[:0], other_start=0, vocab_tile=2)
    result = tiled_projection(hidden[:0], weight, empty)
    result.selected.sum().backward()
    assert hidden.grad is not None and not bool(hidden.grad.any())
    assert weight.grad is not None and not bool(weight.grad.any())


def _check_hf_policy_media_mask_and_tied_gradients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: ProjectionBackend
) -> None:
    pytest.importorskip("transformers", minversion="5.8.1")
    from transformers import AutoModelForImageTextToText

    from cosmos_framework.posttrain.model.hf import HFModel
    from cosmos_framework.posttrain.tests.helpers.qwen3_5_sft import IMAGE_TOKENS, image_media, tiny_qwen3_5_config

    if backend == "tiled":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    source = AutoModelForImageTextToText.from_config(tiny_qwen3_5_config(tied=True), attn_implementation="eager")
    source.save_pretrained(tmp_path)
    policy = HFModel(str(tmp_path), dtype=torch.float32, attn_implementation="eager")
    policy.setup(None)

    ids = torch.tensor([[3, *IMAGE_TOKENS, 5, 6], [4, 7, 8, 9, 0, 0]])
    attention = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]], dtype=torch.bool)
    mask = torch.tensor([[0, 0, 0, 1, 1], [0, 1, 0, 0, 0]], dtype=torch.bool)
    batch = policy.prepare_policy_batch({"input_ids": ids, "attention_mask": attention, **image_media(seed=18)})

    ids = batch["input_ids"]
    mask = mask.to(ids.device)
    logits = policy.forward_policy_batch(batch).logits
    dense = completion_token_logprobs(logits, ids, mask, dtype=torch.float32, temperature=0.83)
    dense.square().mean().backward()
    reference = {name: value.grad.clone() for name, value in policy.net.named_parameters() if value.grad is not None}
    policy.net.zero_grad(set_to_none=True)
    monkeypatch.setenv("POSTTRAIN_POLICY_PROJECTION", backend)
    request = completion_projection_request(ids, mask, temperature=0.83)
    (scores,) = project_policy(policy, batch, request)
    actual = scores.selected[:, 0]
    actual.square().mean().backward()
    torch.testing.assert_close(actual, dense, atol=2e-6, rtol=2e-6)
    assert policy.net.get_input_embeddings().weight is policy.net.get_output_embeddings().weight
    actual_gradients = {name: value.grad for name, value in policy.net.named_parameters() if value.grad is not None}
    assert actual_gradients.keys() == reference.keys()
    for name, expected in reference.items():
        torch.testing.assert_close(actual_gradients[name], expected, atol=5e-6, rtol=3e-4, msg=name)


@pytest.mark.L0
@pytest.mark.CPU
def test_hf_policy_media_mask_and_tied_gradients(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _check_hf_policy_media_mask_and_tied_gradients(tmp_path, monkeypatch, "tiled")


@pytest.mark.L1
@pytest.mark.GPU
def test_fused_hf_policy_media_mask_and_tied_gradients(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("SM100 or SM103 is required for the fused projection")
    _check_hf_policy_media_mask_and_tied_gradients(tmp_path, monkeypatch, "fused")


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("objective_name", ["grpo", "clipped_grpo", "opd"])
def test_tiled_hf_training_objective_gradients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, objective_name: str
) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    from cosmos_framework.posttrain.algorithm.grpo import make_clipped_objective, make_objective
    from cosmos_framework.posttrain.algorithm.opd import make_direct_objective
    from cosmos_framework.posttrain.config.rl import GRPOConfig
    from cosmos_framework.posttrain.data.packer.decoder_only_llm import DecoderOnlyLLMDataPacker
    from cosmos_framework.posttrain.model.hf import HFModel
    from cosmos_framework.posttrain.schema import ObsBundle, Status, TeacherSignal, Trajectory, Transition

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = Qwen3Config(
        vocab_size=31,
        hidden_size=24,
        intermediate_size=32,
        num_attention_heads=3,
        num_key_value_heads=1,
        num_hidden_layers=2,
        head_dim=8,
        tie_word_embeddings=True,
    )
    Qwen3ForCausalLM(config).save_pretrained(tmp_path)
    model = HFModel(str(tmp_path), dtype=torch.float32, attn_implementation="eager")
    model.setup(None)
    trajectories = []
    teachers = []
    rng = torch.Generator().manual_seed(181)
    for row, actions in enumerate(([8, 3, 7], [5])):
        support = torch.randn(len(actions), config.vocab_size, generator=rng).log_softmax(-1).topk(3, dim=-1)
        teacher = support.values.requires_grad_()
        teachers.append(teacher)
        trajectories.append(
            Trajectory(
                transitions=[
                    Transition(
                        obs=ObsBundle(representations={"prompt": "a"}, id=f"a{row}"),
                        action=torch.tensor(actions),
                        policy_info={
                            "prompt_ids": torch.tensor([1, 4, 7]),
                            "completion_text": "b",
                            "rollout_logprobs": [-3.0] * len(actions),
                        },
                        advantage=0.7,
                        targets=TeacherSignal(topk_ids=support.indices, topk_logprobs=teacher),
                        done=True,
                    )
                ],
                id=f"sample{row}",
                group_id="group",
                status=Status.COMPLETED,
            )
        )
    if objective_name == "grpo":
        objective = make_objective(temperature=0.71)
    else:
        packer = DecoderOnlyLLMDataPacker()
        packer.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"<pad>": 0, "<unk>": 1}, unk_token="<unk>")), pad_token="<pad>"
        )
        if objective_name == "clipped_grpo":
            objective = make_clipped_objective(packer, GRPOConfig(temperature=0.71))
        else:
            objective = make_direct_objective(packer, temperature=0.71, jsd_beta=0.37)
    monkeypatch.delenv("POSTTRAIN_POLICY_PROJECTION", raising=False)
    dense, dense_metrics = objective(model, trajectories)
    dense.backward()
    reference = {name: p.grad.clone() for name, p in model.net.named_parameters() if p.grad is not None}
    model.net.zero_grad(set_to_none=True)
    teacher_reference = [t.grad.clone() if t.grad is not None else None for t in teachers]
    for teacher in teachers:
        teacher.grad = None
    monkeypatch.setenv("POSTTRAIN_POLICY_PROJECTION", "tiled")
    assert model.tiled_policy_vocab_size() == config.vocab_size
    tiled, tiled_metrics = objective(model, trajectories)
    tiled.backward()
    torch.testing.assert_close(tiled, dense, atol=2e-6, rtol=2e-6)
    count_key = "opd_valid_tokens" if objective_name == "opd" else "grpo_valid_tokens"
    assert tiled_metrics[count_key] == dense_metrics[count_key] == 4
    for teacher, expected in zip(teachers, teacher_reference, strict=True):
        if expected is None:
            assert teacher.grad is None
        else:
            torch.testing.assert_close(teacher.grad, expected, atol=4e-6, rtol=1e-4)
    assert model.net.get_input_embeddings().weight is model.net.get_output_embeddings().weight
    gradients = {name: p.grad for name, p in model.net.named_parameters() if p.grad is not None}
    assert gradients.keys() == reference.keys()
    for name, expected in reference.items():
        torch.testing.assert_close(gradients[name], expected, atol=4e-6, rtol=1e-4, msg=name)


@pytest.mark.L0
@pytest.mark.CPU
def test_temperature_diagnostic_reuses_each_tile_and_owns_no_gradient() -> None:
    from unittest.mock import patch

    rng = torch.Generator().manual_seed(159)
    hidden = torch.randn(11, 7, generator=rng, requires_grad=True)
    weight = torch.randn(19, 7, generator=rng, requires_grad=True)
    ids = torch.randint(19, (11, 1), generator=rng)
    request = ProjectionRequest(
        torch.zeros(11, 2, dtype=torch.long),
        ids,
        temperature=0.73,
        token_tile=5,
        vocab_tile=8,
        unit_temperature_diagnostic=True,
    )
    with patch.object(F, "linear", wraps=F.linear) as tile:
        result = tiled_projection(hidden, weight, request)
    assert tile.call_count == 3 * 3
    raw = F.linear(hidden, weight)
    unit = raw.log_softmax(-1).gather(1, ids).squeeze(1)
    trained = (raw / request.temperature).log_softmax(-1).gather(1, ids)
    assert not result.unit_selected.requires_grad
    torch.testing.assert_close(result.unit_selected, unit)
    for actual, expected in zip(
        torch.autograd.grad(result.selected.sum() + result.unit_selected.sum(), (hidden, weight)),
        torch.autograd.grad(trained.sum(), (hidden, weight)),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected)


@pytest.mark.L0
@pytest.mark.GPU
def test_fused_bf16_temperature_diagnostic_and_adjoint() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("fused policy projection needs Blackwell CUDA")
    rng = torch.Generator(device="cuda").manual_seed(391)
    hidden = (torch.randn(67, 96, device="cuda", dtype=torch.bfloat16, generator=rng) / 4).requires_grad_()
    weight = (torch.randn(213, 96, device="cuda", dtype=torch.bfloat16, generator=rng) / 4).requires_grad_()
    ids = torch.randint(213, (67, 1), generator=rng, device="cuda")
    request = ProjectionRequest(
        torch.zeros(67, 2, device="cuda", dtype=torch.long),
        ids,
        temperature=0.9,
        token_tile=37,
        vocab_tile=91,
        unit_temperature_diagnostic=True,
    )
    actual = tiled_projection(hidden, weight, request, backend="fused")
    raw = F.linear(hidden, weight)
    expected = (raw / request.temperature).float().log_softmax(-1).gather(1, ids)
    torch.testing.assert_close(actual.unit_selected, raw.float().log_softmax(-1).gather(1, ids).squeeze(1))
    torch.testing.assert_close(actual.selected, expected)
    for grad, want in zip(
        torch.autograd.grad(actual.selected.sum(), (hidden, weight)),
        torch.autograd.grad(expected.sum(), (hidden, weight)),
        strict=True,
    ):
        assert (grad.float() - want.float()).norm() / want.float().norm() < 0.02


@pytest.mark.L1
@pytest.mark.GPU
def test_fused_projection_multiblock_entropy_and_complement() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("SM100 or SM103 is required for the fused projection")
    # Each outer tile mixes multiple inner blocks, including a partial block and token tile.
    for dtype in (torch.float32, torch.bfloat16):
        _compare(torch.device("cuda"), dtype, True, 0.37, "fused", vocabulary=257, vocab_tile=145)



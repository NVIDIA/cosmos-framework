# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest
import torch

from cosmos_framework.contracts.offline_kd import OfflineKDConfig
from cosmos_framework.model.reasoner.offline_kd import _row_log_normalizers, fused_offline_kd_loss
from cosmos_framework.model.reasoner.offline_kd_test import (
    BUCKET_IDS,
    _bf16_and_exact_gradients,
    _one_row,
    bucket_normalizers,
    bucket_normalizers_fp64,
    shijie_backward_row,
)

pytestmark = [
    pytest.mark.L0,
    pytest.mark.GPU,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


@pytest.mark.parametrize("rows", [256, 37, 1])
@pytest.mark.parametrize("temperature", [1.0, 2.0])
def test_the_row_kernel_matches_the_torch_fallback_and_fp64(rows: int, temperature: float) -> None:
    """The bucket tail's Triton row max / log-normalizers equal the CPU fallback's math and FP64 on bf16 tiles."""
    torch.manual_seed(rows)
    logits = (torch.randn(rows, 151936, device="cuda") * 3).to(torch.bfloat16)
    logits[::2, 0] += 40.0  # concentrated rows: tail ~1e-6 relative to the max
    m, log_d, log_dt = _row_log_normalizers(logits, temperature)  # CUDA: the Triton kernel (imported on first use)
    cpu = _row_log_normalizers(logits.cpu(), temperature)
    x = logits.double() - logits.double().amax(-1, keepdim=True)
    torch.testing.assert_close(m, logits.amax(-1).float(), rtol=0, atol=0)
    for got, fallback, t in ((log_d, cpu[1], 1.0), (log_dt, cpu[2], temperature)):
        exact = (x / t).exp().sum(-1).log()
        torch.testing.assert_close(got.double(), exact, rtol=0, atol=2e-6)  # FP32 sum of ~1: a few ulp(1)
        torch.testing.assert_close(got.cpu(), fallback, rtol=0, atol=2e-6)


@pytest.mark.parametrize(
    ("tail", "temperature", "exact_y"),
    [("bucket", 1.0, False), ("bucket", 2.0, False), ("bucket", 1.0, True), ("sampled", 1.0, False)],
)
def test_the_fused_loss_on_cuda_matches_cpu(tail: str, temperature: float, exact_y: bool) -> None:
    """Fused KD loss and gradients on CUDA (Triton row pass / Liger CE) agree with the CPU path, chunks 7 + a partial."""
    torch.manual_seed(0)
    length, hidden_size, vocab, k = 40, 64, 2048, 64
    hidden = torch.randn(1, length, hidden_size)
    weight = torch.randn(vocab, hidden_size) * 0.3
    targets = torch.randint(vocab, (1, length))
    targets[0, 5] = -100
    p = torch.softmax(torch.randn(length, vocab) * 2, -1)
    top = p.topk(k, dim=-1)
    teacher = {
        "teacher_topk_ids": top.indices[None],
        "teacher_topk_logp": top.values.log()[None],
        "teacher_tail_logp": (1 - top.values.sum(-1)).clamp(min=1e-30).log()[None],
        "teacher_sample_ids": torch.randint(vocab, (1, length, 4)),
        "teacher_sample_logp": torch.full((1, length, 4), -9.0),
        "teacher_next_logp": torch.full((1, length), -3.0),
        "teacher_next_token": targets.clamp(min=0),
        "teacher_has": torch.rand(1, length) > 0.2,
    }
    # Some rows lack a teacher row, so the coverage stop is off.
    config = OfflineKDConfig(tail=tail, temperature=temperature, exact_y=exact_y, min_coverage=0.0, off_recipe="test")
    out = {}
    for device in ("cpu", "cuda"):
        h = hidden.detach().to(device).requires_grad_()
        w = weight.detach().to(device).requires_grad_()
        t = {key: value.to(device) for key, value in teacher.items()}
        loss, _ = fused_offline_kd_loss(h, targets.to(device), w, t, config, chunk_size=7)
        loss.backward()
        out[device] = (loss.detach().cpu(), h.grad.cpu(), w.grad.cpu())
    for got, ref in zip(out["cuda"], out["cpu"], strict=True):
        # CUDA and CPU sum in different orders (weight gradient up to ~3e-5 apart, the sampled tail as much as bucket).
        torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("temperature", [1.0, 2.0])
def test_the_bucket_tail_on_cuda_matches_fp64(temperature: float) -> None:
    """The bucket row normalizers on CUDA (bf16 scatter, Triton pass on the masked tile): a repeated id, -1 slots, a top k
    listing the whole vocabulary (8 columns), and 151936-column rows with the top 64 masked."""
    for vocab, ids in ((8, torch.tensor(BUCKET_IDS)), (151936, torch.randperm(151936)[:256].view(4, 64))):
        logits = (torch.randn(4, vocab, generator=torch.Generator().manual_seed(vocab)) * 3).bfloat16()
        logits[:, ids[0, :32].clamp(min=0)] += 20.0  # peaks: tails near the floor
        got = bucket_normalizers(logits.cuda(), ids.cuda(), temperature)
        m, log_d, lse, q = bucket_normalizers_fp64(logits, ids, temperature)
        torch.testing.assert_close(got[0].double().cpu(), m, rtol=0, atol=0)
        torch.testing.assert_close(got[1].double().cpu(), log_d, rtol=0, atol=2e-6)
        torch.testing.assert_close(got[2].double().cpu(), lse, rtol=0, atol=2e-6)
        torch.testing.assert_close(got[3].exp().double().cpu(), q, rtol=1e-5, atol=0)


def test_the_bucket_tail_at_the_floor_on_cuda() -> None:
    """Shijie's tracked change row (FP64 tail 1.16e-6, under the floor in FP32 as 1 - (top-k mass)) through the CUDA loss."""
    g = torch.Generator().manual_seed(324)
    top = torch.randperm(151936, generator=g)[:64]
    z = torch.zeros(151936, dtype=torch.bfloat16)
    z[top[:32]] = (torch.randn(32, generator=g) * 0.45 + 21.96).bfloat16()
    y = top[0].item()
    teacher = _one_row(y, top.tolist(), [0.9 / 64] * 64, 0.1, [-1] * 4, 0.0)
    config = OfflineKDConfig(alpha=0.8, tail="bucket", off_recipe="test")
    _, _, exact, _ = _bf16_and_exact_gradients(z, y, teacher, config, torch.zeros_like(z))
    w = torch.stack((z, torch.zeros_like(z)), 1).cuda().requires_grad_()
    h = torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16, device="cuda", requires_grad=True)
    cuda_teacher = {key: value.cuda() for key, value in teacher.items()}
    loss, _ = fused_offline_kd_loss(h[None], torch.tensor([[y]], device="cuda"), w, cuda_teacher, config, chunk_size=1)
    loss.backward()
    dz = w.grad[:, 0].double().cpu()
    tail = torch.ones(151936, dtype=torch.bool)
    tail[top] = False
    torch.testing.assert_close(dz[tail].sum(), exact[tail].sum(), rtol=1e-2, atol=0)
    assert (dz - exact).abs().sum() < 3e-2 * exact.abs().sum()
    torch.testing.assert_close(dz[top], exact[top], rtol=2.0**-7, atol=1e-3 * exact.abs().max().item())


@pytest.mark.parametrize("temperature", [1.0, 2.0])
def test_a_masked_id_takes_its_tail_gradient_whole_on_cuda(temperature: float) -> None:
    """Shijie's tracked change backward row (offline_kd_test.test_a_masked_id_takes_its_tail_gradient_whole) through the CUDA
    loss: each gathered entry matches FP64 (dL/dz_0 -0.00778 against +0.01666 at T 1 on c8efdca9f08, CPU)."""
    z, y, teacher = shijie_backward_row()
    config = OfflineKDConfig(tail="bucket", temperature=temperature, off_recipe="test")
    _, _, exact, _ = _bf16_and_exact_gradients(z, y, teacher, config, torch.zeros_like(z))
    w = torch.stack((z, torch.zeros_like(z)), 1).cuda().requires_grad_()
    h = torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16, device="cuda", requires_grad=True)
    cuda_teacher = {key: value.cuda() for key, value in teacher.items()}
    loss, _ = fused_offline_kd_loss(h[None], torch.tensor([[y]], device="cuda"), w, cuda_teacher, config, chunk_size=1)
    loss.backward()
    dz = w.grad[:, 0].double().cpu()
    gathered = torch.cat((torch.tensor([y]), teacher["teacher_topk_ids"][0, 0], teacher["teacher_sample_ids"][0, 0]))
    torch.testing.assert_close(dz[gathered], exact[gathered], rtol=2.0**-7, atol=1e-3 * exact.abs().max().item())
    assert (dz - exact).abs().sum() < 1e-2 * exact.abs().sum()

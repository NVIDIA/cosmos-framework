# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import math
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.multiprocessing.spawn import spawn

from cosmos_framework.configs.base.defaults.reasoner_policy import PolicyConfig
from cosmos_framework.contracts.offline_kd import (
    DROPPED_NEXT,
    OfflineKDConfig,
    offline_kd_config,
    reduce_metric_sums,
)
from cosmos_framework.contracts.training import IGNORE_INDEX
from cosmos_framework.data.sequence_packing.reasoner.true_packing import TRUE_PACKING_CPU_PREPARED_KEY
from cosmos_framework.datasets.reasoner.pack_plan_teacher import _pack_teacher_batch
from cosmos_framework.model.attention import flash_attn
from cosmos_framework.model.reasoner import offline_kd
from cosmos_framework.model.reasoner.hf_model import HFModel
from cosmos_framework.model.reasoner.offline_kd import (
    DataDrawCalibration,
    TeacherRows,
    _kd_terms,
    check_teacher_batch,
    configure_offline_kd,
    fused_offline_kd_loss,
)
from cosmos_framework.model.reasoner.qwen35_caption.chunked_weighted_ce import chunked_conversation_ce
from cosmos_framework.runtime.manifests import reasoner as reasoner_manifest
from cosmos_framework.runtime.manifests.reasoner_fused_ce import configure_fused_weighted_ce
from cosmos_framework.trainer.pipelines.reasoner.config import (
    ReasonerExecutorConfig,
    ReasonerExecutorPolicyConfig,
    ReasonerPipelineConfig,
)
from cosmos_framework.trainer.pipelines.reasoner.executor import ReasonerExecutor
from cosmos_framework.trainer.pipelines.reasoner.pipeline import ReasonerPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
CHUNKED = {"backend": "chunked", "exponent": 0.0}  # The fused CE settings KD needs.
ROW_KEYS = (
    "teacher_topk_ids",
    "teacher_topk_logp",
    "teacher_tail_logp",
    "teacher_sample_ids",
    "teacher_sample_logp",
    "teacher_next_logp",
    "teacher_has",
)  # TeacherRows order


def _teacher(targets: torch.Tensor, p: torch.Tensor, *, has: torch.Tensor, draws: torch.Tensor | None = None) -> dict:
    """Teacher rows [1,T,...] listing the 64 most likely tokens of ``p`` [T,V] (``draws`` [T,4] tail ids, -1 = none)."""
    length = targets.numel()
    top = p.topk(64, dim=-1)
    tail = (1.0 - top.values.sum(-1)).clamp(min=1e-30).log()
    draws = torch.full((length, 4), -1) if draws is None else draws
    draw_logp = p.log().gather(1, draws.clamp(min=0)).masked_fill(draws < 0, float("-inf"))
    return {
        "teacher_topk_ids": top.indices[None],
        "teacher_topk_logp": top.values.log().float()[None],
        "teacher_tail_logp": torch.where(top.values.sum(-1) >= 1.0 - 1e-6, float("-inf"), tail).float()[None],
        "teacher_sample_ids": draws[None],
        "teacher_sample_logp": draw_logp.float()[None],
        "teacher_next_logp": p.log().gather(1, targets.clamp(min=0)[:, None])[:, 0].float()[None],
        "teacher_next_token": torch.where(has, targets, -1)[None],
        "teacher_has": has[None],
    }


def _case(vocab: int, length: int = 10, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    hidden = torch.randn(length, 16, generator=gen)
    weight = torch.randn(vocab, 16, generator=gen) / 4
    targets = torch.randint(vocab, (length,), generator=gen)
    targets[3 % length] = IGNORE_INDEX if length > 3 else targets[0]
    p = torch.softmax(torch.randn(length, vocab, generator=gen, dtype=torch.float64) * 2, -1)
    return hidden, weight, targets, p


@pytest.mark.parametrize("alpha", [0.8, 1.0])
def test_a_teacher_listing_every_token_gives_the_exact_kl_and_its_gradient(alpha: float) -> None:
    # 64 tokens: the top-64 rows hold the whole distribution, so KL(p || q) is exact (as the scaling ladder's CPU test).
    hidden, weight, targets, p = _case(vocab=64)
    has = torch.ones_like(targets, dtype=torch.bool)
    has[5] = False  # A row the loader's token check dropped trains on CE alone, as in the scaling ladder.
    teacher = _teacher(targets, p, has=has)
    teacher["teacher_next_token"][0, 5] = DROPPED_NEXT
    h, w = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    loss, stats = fused_offline_kd_loss(
        h[None], targets[None], w, teacher, OfflineKDConfig(alpha=alpha, tail="bucket"), chunk_size=3
    )
    loss.backward()

    # FP64 reference; the loss keeps FP32 token losses like the CE path.
    rh, rw = hidden.double().requires_grad_(), weight.double().requires_grad_()
    logq = torch.log_softmax(rh @ rw.t(), -1)
    on = targets != IGNORE_INDEX
    ce = -logq.gather(1, targets.clamp(min=0)[:, None]).squeeze(1)
    kl = (p * (p.log() - logq)).sum(-1)
    objective = torch.where(has, (1 - alpha) * ce + alpha * kl, ce)[on].sum() / on.sum()
    objective.backward()
    torch.testing.assert_close(loss.double(), objective)
    torch.testing.assert_close(h.grad.double(), rh.grad, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(w.grad.double(), rw.grad, rtol=1e-4, atol=1e-6)
    metrics = reduce_metric_sums(stats.metric_sums, variant=False)
    torch.testing.assert_close(metrics["lm loss"], (ce[on].sum() / on.sum()).item())
    torch.testing.assert_close(metrics["kd loss"], (kl[on & has].sum() / (on & has).sum()).item())
    assert metrics["kd coverage"] == (on & has).sum().item() / on.sum().item()
    assert metrics["teacher tail mass"] == 0.0


def test_the_sampled_tail_weights_the_mean_draw_term_by_the_tail_mass() -> None:
    hidden, weight, targets, p = _case(vocab=70, length=1)
    targets[0] = 0
    order = p[0].argsort(descending=True)
    draws = torch.tensor([[order[64].item(), order[66].item(), order[66].item(), -1]])  # repeated draw, empty slot
    teacher = _teacher(targets, p, has=torch.ones(1, dtype=torch.bool), draws=draws)
    _, stats = fused_offline_kd_loss(hidden[None], targets[None], weight, teacher, OfflineKDConfig(), chunk_size=4)
    logq = torch.log_softmax(hidden.double() @ weight.double().t(), -1)[0]
    top = order[:64]
    exact = (p[0, top] * (p[0, top].log() - logq[top])).sum()
    p_tail = 1 - p[0, top].sum()
    tail_term = p_tail * sum(p[0, j].log() - logq[j] for j in draws[0, :3]) / 3
    metrics = reduce_metric_sums(stats.metric_sums, variant=True)
    torch.testing.assert_close(metrics["kd loss"], (exact + tail_term).item())
    torch.testing.assert_close(metrics["kd tail term"], tail_term.item())
    torch.testing.assert_close(metrics["teacher tail mass"], p_tail.item())
    assert metrics["kd y outside topk"] == float(0 not in top.tolist())


@pytest.mark.parametrize("case", ["drop", "data_draw", "data_draw_calibrated", "exact_y", "exact_y_sampled"])
def test_each_tail_mode_matches_its_closed_form(case: str) -> None:
    """The scaling ladder's tail treatments, written out for one position whose label y is outside the top 64."""
    hidden, weight, targets, p = _case(vocab=70, length=1)
    order = p[0].argsort(descending=True)
    top, y = order[:64], order[67]
    targets[0] = y
    draws = torch.tensor([[order[64].item(), y.item(), order[66].item(), -1]])  # one draw hits y, one slot empty
    teacher = _teacher(targets, p, has=torch.ones(1, dtype=torch.bool), draws=draws)
    calibration = DataDrawCalibration([0.0, 1.0], [0.5, 2.0, 3.0]) if case == "data_draw_calibrated" else None
    fields = {"drop": {"tail": "drop"}, "data_draw": {"tail": "data_draw"}, "data_draw_calibrated": {"tail": "data_draw"},
              "exact_y": {"tail": "bucket", "exact_y": True}, "exact_y_sampled": {"exact_y": True}}[case]  # fmt: skip
    _, stats = fused_offline_kd_loss(
        hidden[None], targets[None], weight, teacher, OfflineKDConfig(**fields), calibration=calibration, chunk_size=4
    )
    logq = torch.log_softmax(hidden.double() @ weight.double().t(), -1)[0]
    pt = p[0, top]
    exact = (pt * (pt.log() - logq[top])).sum()  # KL over the exact set
    p_tail, p_y, q_y = 1 - pt.sum(), p[0, y], logq[y].exp()
    y_term = p_y * (p_y.log() - logq[y])
    if case == "drop":  # KL of the renormalised top 64 against the student's own log-probs there; no tail
        renormalised = pt / pt.sum()
        kd, tail = (renormalised * (renormalised.log() - logq[top])).sum(), 0.0
    elif case.startswith("data_draw"):  # y outside the exact set: its CE weighted by c(p_tail), 1 uncalibrated
        tail = (2.0 if calibration else 1.0) * -logq[y]
        kd = exact + tail
    elif case == "exact_y":  # y as its own term; the rest of the tail as one bucket
        p_rest, q_rest = p_tail - p_y, (1 - logq[top].exp().sum() - q_y).clamp(min=1e-6)
        tail = p_rest * (p_rest.log() - q_rest.log())
        kd = exact + y_term + tail
    else:  # y as its own term; the 3 draws (the one on y adds 0) weighted by the tail mass
        tail = p_tail * sum(p[0, j].log() - logq[j] for j in draws[0, [0, 2]]) / 3
        kd = exact + y_term + tail
    metrics = reduce_metric_sums(stats.metric_sums, variant=True)
    torch.testing.assert_close(metrics["kd loss"], float(kd), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(metrics["kd tail term"], float(tail), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("alpha", [0.8, 1.0])
@pytest.mark.parametrize(
    "fields",
    [{"tail": "bucket"}, {"tail": "bucket", "exact_y": True}, {"tail": "bucket", "temperature": 2.0, "top_k": 16},
     {}, {"tail_samples": 2}, {"exact_y": True}, {"tail": "data_draw", "top_k": 16}, {"tail": "drop"}],
)  # fmt: skip
def test_every_tail_mode_matches_autograd_through_the_dense_log_softmax(fields: dict, alpha: float) -> None:
    """The fused path (lse from the CE kernel, gathered log-probs, folded and sparse gradients) against autograd on the
    whole vocabulary's ``log_softmax(z / T)`` with the same per-position terms."""
    config = OfflineKDConfig(alpha=alpha, **fields)
    calibration = DataDrawCalibration([0.2, 0.5], [0.5, 1.0, 2.0]) if config.tail == "data_draw" else None
    hidden, weight, targets, p = _case(vocab=80, length=12)
    order = p.argsort(-1, descending=True)
    teacher = _teacher(targets, p, has=torch.ones_like(targets, dtype=torch.bool), draws=order[:, [64, 70, 70, -1]])
    teacher["teacher_topk_ids"] = teacher["teacher_topk_ids"][..., : config.top_k]
    lp = teacher["teacher_topk_logp"]  # the loader's fold: columns past top_k join the tail
    teacher["teacher_tail_logp"] = torch.logaddexp(
        teacher["teacher_tail_logp"], torch.logsumexp(lp[..., config.top_k :], -1)
    )
    teacher["teacher_topk_logp"] = lp[..., : config.top_k]
    h, w = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    loss, _ = fused_offline_kd_loss(h[None], targets[None], w, teacher, config, calibration=calibration, chunk_size=5)
    loss.backward()

    rh, rw = hidden.double().requires_grad_(), weight.double().requires_grad_()
    on = targets != IGNORE_INDEX
    y, z = targets[on], (rh @ rw.t())[on]
    rows = TeacherRows(*(teacher[key][0][on] for key in ROW_KEYS))
    rows = rows._replace(
        sample_ids=rows.sample_ids[:, : config.tail_samples], sample_logp=rows.sample_logp[:, : config.tail_samples]
    )
    ids = torch.cat((y[:, None], rows.topk_ids, rows.sample_ids), 1).clamp(min=0)
    kl = _kd_terms(torch.log_softmax(z / config.temperature, -1).gather(1, ids), rows, y, config, calibration)[0]
    ce = -torch.log_softmax(z, -1).gather(1, y[:, None])[:, 0]
    ((1 - alpha) * ce + alpha * config.temperature**2 * kl).mean().backward()
    torch.testing.assert_close(h.grad.double(), rh.grad, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(w.grad.double(), rw.grad, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_alpha_zero_is_the_chunked_ce_bit_for_bit(dtype: torch.dtype) -> None:
    hidden, weight, targets, p = _case(vocab=96, length=12)
    hidden, weight = hidden.to(dtype), weight.to(dtype)
    teacher = _teacher(targets, p.float(), has=torch.ones_like(targets, dtype=torch.bool))
    h, w = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    loss, _ = fused_offline_kd_loss(h[None], targets[None], w, teacher, OfflineKDConfig(alpha=0.0), chunk_size=5)
    loss.backward()
    rh, rw = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    sums = chunked_conversation_ce([(rh, targets)], rw, ignore_index=IGNORE_INDEX, chunk_size=5)
    reference = sums.sum() / (targets != IGNORE_INDEX).sum()
    reference.backward()
    assert torch.equal(loss, reference)
    assert torch.equal(h.grad, rh.grad) and torch.equal(w.grad, rw.grad)


def test_fp16_logits_stop_the_run() -> None:
    """Review of tracked change (Rohit): the backward tile holds softmax(z) in the logits dtype before the row scale. In FP16 a
    bucket row's ungathered entries (5.6e-9 here) flush to 0 although their scaled gradient (-2.6e-6) would not."""
    hidden, weight, targets, p = _case(vocab=64)
    teacher = _teacher(targets, p.float(), has=torch.ones_like(targets, dtype=torch.bool))
    with pytest.raises(ValueError, match="FP16 logits are not supported"):
        fused_offline_kd_loss(
            hidden.half()[None], targets[None], weight.half(), teacher, OfflineKDConfig(), chunk_size=4
        )


def _one_row(y: int, top: list[int], top_p: list[float], tail: float, draws: list[int], draw_p: float) -> dict:
    """One position's teacher row [1,1,...] from probabilities (FP64 in, FP32 log-probs out, as the loader's)."""
    log = lambda x: torch.tensor(x, dtype=torch.float64).log().float()  # noqa: E731
    row = {
        "teacher_topk_ids": torch.tensor([top]),
        "teacher_topk_logp": log([top_p]),
        "teacher_tail_logp": log([tail]),
        "teacher_sample_ids": torch.tensor([draws]),
        "teacher_sample_logp": log([[draw_p] * len(draws)]),
        "teacher_next_logp": log([top_p[top.index(y)] if y in top else draw_p]),
        "teacher_next_token": torch.tensor([y]),
        "teacher_has": torch.tensor([True]),
    }
    return {key: value[None] for key, value in row.items()}


def _bf16_and_exact_gradients(
    z: torch.Tensor, y: int, teacher: dict, config: OfflineKDConfig, column: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One position with hidden [1, 0] and head [z, column] (bf16): dW[:, 0] is dL/dz itself, dh[1] = dL/dz . column.
    Returns the fused bf16 (dL/dz, dh) and the FP64 autograd ones through the dense log-softmax."""
    w = torch.stack((z, column), 1).bfloat16().requires_grad_()
    h = torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16, requires_grad=True)
    loss, _ = fused_offline_kd_loss(h[None], torch.tensor([[y]]), w, teacher, config, chunk_size=1)
    loss.backward()
    rz = z.bfloat16().double().requires_grad_()
    rows = TeacherRows(*(teacher[key][0] for key in ROW_KEYS))
    rows = rows._replace(
        sample_ids=rows.sample_ids[:, : config.tail_samples], sample_logp=rows.sample_logp[:, : config.tail_samples]
    )
    ids = torch.cat((torch.tensor([[y]]), rows.topk_ids, rows.sample_ids), 1).clamp(min=0)
    s = torch.log_softmax(rz[None] / config.temperature, -1).gather(1, ids)
    kl = _kd_terms(s, rows, torch.tensor([y]), config, None)[0]
    ce = -torch.log_softmax(rz, -1)[y]
    ((1 - config.alpha) * ce + config.alpha * config.temperature**2 * kl).sum().backward()
    exact = rz.grad
    w_exact = torch.stack((rz.detach(), column.bfloat16().double()), 1)
    return w.grad[:, 0].double(), h.grad[0].double(), exact, w_exact.t() @ exact


@pytest.mark.parametrize("case", ["y_in_top_k", "repeated_draws", "bucket_large_row_scale", "bucket_t2"])
def test_bf16_backward_rounds_each_gathered_gradient_once(case: str) -> None:
    """Review of tracked change (Rohit, Yufan): the KD gradient at an id the loss reads is a small difference of large terms
    (the CE kernel's q, the teacher's correction, a second column of the same id). Each entry must be computed whole
    in FP32 and rounded once, like the CE kernel's own derivative; separately rounded parts lose it (each case but
    bucket_t2 fails on 74e8fafeac2: y in the top k gave dL/dz_y = 0 instead of 7.6e-4)."""
    vocab = 2048
    z = torch.zeros(vocab)
    if case == "y_in_top_k":  # default recipe; student and teacher both sure of y
        y, z[7] = 7, 17.75  # q_y ~ 0.99996
        top, p = [7] + list(range(100, 163)), [0.999] + [0.0005 / 63] * 63
        teacher, config = _one_row(y, top, p, 0.0005, [1000, 1001, 1002, 1003], 0.0005 / 1900), OfflineKDConfig()
    elif case == "repeated_draws":  # default recipe; a draw 3 times out of 4: G = -alpha p_tail 3/4 = -0.3 ~ -q_300
        y, z[300] = 7, 6.78125  # q_300 ~ 0.30
        teacher = _one_row(y, list(range(100, 164)), [0.5 / 64] * 64, 0.5, [300, 300, 300, 301], 0.1)
        config = OfflineKDConfig()
    elif case == "bucket_large_row_scale":  # row_scale = 1 - alpha p_tail / q_tail ~ -36: corrections near -q
        y, z[0], z[1] = 1000, 12.0, 10.0
        teacher = _one_row(y, list(range(64)), [0.5 / 64] * 64, 0.5, [1500] * 4, 0.5 / 1984)
        config = OfflineKDConfig(tail="bucket", off_recipe="test")
    else:  # T != 1 rebuilds the tile in FP32; the gathered entries still come whole from the saved log-probs
        y, z[5], z[6] = 5, 20.0, 18.0
        teacher = _one_row(y, [5, 6] + list(range(100, 114)), [0.6, 0.2] + [0.1 / 14] * 14, 0.1, [1500] * 4, 1e-7)
        config = OfflineKDConfig(tail="bucket", temperature=2.0, top_k=16, off_recipe="test")
    gathered = torch.cat((torch.tensor([y]), teacher["teacher_topk_ids"][0, 0], teacher["teacher_sample_ids"][0, 0]))
    dz, dh, exact, exact_h = _bf16_and_exact_gradients(z, y, teacher, config, torch.ones(vocab))
    # atol: q_y = exp(-CE) with an FP32 CE (lse - z_y, lse ~ 18) is good to ~1e-5, for the CE path as well.
    torch.testing.assert_close(dz[gathered], exact[gathered], rtol=2.0**-7, atol=3e-5)
    off = torch.ones(vocab, dtype=torch.bool)
    off[gathered] = False  # the entries the loss does not read: the folded tile itself
    torch.testing.assert_close(dz[off], exact[off], rtol=2.0**-7, atol=2.0**-12 * exact.abs().max().item())
    torch.testing.assert_close(dh, exact_h, rtol=2.0**-6, atol=2.0**-7 * exact.abs().sum().item())  # dh[1] = sum(dz)


def test_t2_rebuilds_the_tile_from_fp32_probabilities() -> None:
    """At T != 1 the tile off the gathered ids is ce_scale q - total softmax(z / T); built from the CE kernel's rounded
    q it lost a near-cancelling entry (dL/dz_50 9.8e-6: -36% before)."""
    z = torch.zeros(2048)
    z[5], z[6], z[50] = 30.0, 28.0, 26.0  # id 50 is not gathered
    tail = 0.098360347  # sets the exact dL/dz_50 to 9.8e-6 against terms of 7.9e-3
    rest = (1 - tail) / 0.9
    teacher = _one_row(5, [5, 6] + list(range(100, 162)), [0.6 * rest, 0.2 * rest] + [0.1 * rest / 62] * 62, tail,
                       [1500] * 4, tail / 1900)  # fmt: skip
    config = OfflineKDConfig(alpha=0.5, temperature=2.0, tail="bucket", off_recipe="test")
    dz, _, exact, _ = _bf16_and_exact_gradients(z, 5, teacher, config, torch.ones(2048))
    torch.testing.assert_close(dz[50], exact[50], rtol=2.0**-7, atol=1e-9)


@pytest.mark.parametrize("tail", ["bucket", "sampled"])
def test_rows_too_small_to_fold_are_scaled_whole(tail: str) -> None:
    """A row whose |row_scale| < 1/16 is scaled in place (its fold is 1): every entry, gathered or not, must match FP64
    autograd, for rows in any chunk (three rows, chunks of 2). Bucket at the recipe alpha 0.8: row_scale 0.5, 0.03, 0.
    Sampled at alpha 0.95 (near 1): rows without draws have row_scale 0.05 + 0.95 p_top: 0.5, 0.06, 0.055."""
    alpha = 0.8 if tail == "bucket" else 0.95
    gen = torch.Generator().manual_seed(0)
    vocab, rows = 2048, 3
    z = torch.randn(rows, vocab, generator=gen) * 2
    z[:, :64] += 3
    z = z.bfloat16().double()
    q = torch.softmax(z, -1)
    parts = []
    for n, c in enumerate((0.5, 0.03, 0.0) if tail == "bucket" else (0.5, 0.06, 0.055)):
        if tail == "bucket":  # row_scale = 1 - alpha p_tail / q_tail
            p_tail, draws = (1 - c) * (1 - q[n, :64].sum().item()) / alpha, [1500] * 4
        else:  # no valid draw: row_scale = 1 - alpha + alpha p_top
            p_tail, draws = 1 - (c - (1 - alpha)) / alpha, [-1] * 4
        top = (q[n, :64] / q[n, :64].sum() * (1 - p_tail)).tolist()
        parts.append(_one_row(1000, list(range(64)), top, p_tail, draws, p_tail / 1984))
    teacher = {key: torch.cat([part[key] for part in parts], 1) for key in parts[0]}
    config = OfflineKDConfig(alpha=alpha, tail=tail, off_recipe="test")
    w = z.t().bfloat16().contiguous().requires_grad_()  # [V, rows]: one-hot hidden n gives logits z[n]
    h = torch.eye(rows, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.full((1, rows), 1000)
    loss, _ = fused_offline_kd_loss(h[None], targets, w, teacher, config, chunk_size=2)
    loss.backward()
    rz = z.clone().requires_grad_()
    trows = TeacherRows(*(teacher[key][0] for key in ROW_KEYS))
    trows = trows._replace(sample_ids=trows.sample_ids[:, :4], sample_logp=trows.sample_logp[:, :4])
    ids = torch.cat((targets[0][:, None], trows.topk_ids, trows.sample_ids), 1).clamp(min=0)
    s = torch.log_softmax(rz, -1).gather(1, ids)
    kl = _kd_terms(
        s, TeacherRows(*(f.double() if f.is_floating_point() else f for f in trows)), targets[0], config, None
    )[0]
    ce = -torch.log_softmax(rz, -1)[:, 1000]
    ((1 - alpha) * ce + alpha * kl).mean().backward()
    got, exact = w.grad.double().t(), rz.grad
    for n in range(rows):
        torch.testing.assert_close(got[n], exact[n], rtol=2.0**-7, atol=2.0**-12 * exact[n].abs().max().item())


def test_a_bucket_row_with_zero_row_scale_keeps_finite_gradients() -> None:
    """Review of tracked change (Greptile, Shijie): alpha 1 with the bucket tail gives row_scale = 1 - p_tail / q_tail, exactly 0
    on this row (FP32, as the loss computes it) while the corrections are not. Dividing them by the dtype's tiny
    overflowed the hidden-gradient projection to inf; a large head entry makes that visible."""
    z = torch.zeros(192)
    z[:4] = torch.tensor([-2.0, 2.5, 0.5, 1.5])
    p = [float.fromhex(x) for x in ("0x1.72a53c34f5c31p-11", "0x1.d119c7d02aeeap-5", "0x1.47860bced99a6p-7",
                                    "0x1.6687c376b8e68p-6")]  # fmt: skip
    q = torch.softmax(z.double(), -1)
    teacher = _one_row(127, [0, 1, 2, 3], p, 1 - q[:4].sum().item(), [-1] * 4, 1.0)
    config = OfflineKDConfig(alpha=1.0, tail="bucket", top_k=4, off_recipe="test")
    rows = TeacherRows(*(teacher[key][0, 0][None] for key in ROW_KEYS))
    lse = torch.nn.functional.cross_entropy(z[None], torch.tensor([127])) + z[127]
    s = (z[torch.tensor([[127, 0, 1, 2, 3, 0, 0, 0, 0]])] - lse).requires_grad_()
    (g,) = torch.autograd.grad(_kd_terms(s, rows, torch.tensor([127]), config, None)[0].sum(), s)
    assert g.sum().item() == 0.0 and g.abs().max().item() > 1e-3  # the case: row_scale 0, corrections not
    column = torch.zeros(192)
    column[1] = 4096.0
    dz, dh, exact, exact_h = _bf16_and_exact_gradients(z, 127, teacher, config, column)
    assert torch.isfinite(dh).all() and torch.isfinite(dz).all()
    torch.testing.assert_close(dz[:4], exact[:4], rtol=2.0**-7, atol=1e-9)
    torch.testing.assert_close(dh, exact_h, rtol=2.0**-6, atol=1e-6)


def test_the_recipe_and_the_batch_guards_stop_the_run() -> None:
    assert "on the recipe" in OfflineKDConfig().check()
    with pytest.raises(ValueError, match="off the recipe"):
        OfflineKDConfig(alpha=0.5).check()
    with pytest.raises(ValueError, match="drop it"):
        OfflineKDConfig(off_recipe="stale").check()
    with pytest.raises(ValueError, match="need top_k 64"):
        OfflineKDConfig(top_k=32, off_recipe="x").check()
    policy = SimpleNamespace(offline_kd=False, kd_off_recipe="reason", kd_change_at_resume=None)
    with pytest.raises(ValueError, match="without offline_kd"):
        offline_kd_config(policy)
    assert (
        offline_kd_config(SimpleNamespace(offline_kd=False, kd_off_recipe=None, kd_change_at_resume="reason")) is None
    )
    # Any KD setting off its default without offline_kd would train CE only: stop (stricter than Megatron).
    for changed in ({"kd_alpha": 0.5}, {"kd_tail": "bucket"}, {"kd_verify_tokens": False}, {"kd_data_draw_calib": "c"}):
        with pytest.raises(ValueError, match=f"{next(iter(changed))} set without offline_kd"):
            offline_kd_config(SimpleNamespace(offline_kd=False, kd_off_recipe=None, **changed))
    assert offline_kd_config(PolicyConfig()) is None  # the defaults without KD
    from omegaconf import OmegaConf

    old_yaml = OmegaConf.create({"some_policy_field": 1})  # a policy from a config.yaml saved before KD existed
    OmegaConf.set_struct(old_yaml, True)
    assert offline_kd_config(old_yaml) is None
    hidden, weight, targets, p = _case(vocab=64)
    has = torch.ones_like(targets, dtype=torch.bool)
    teacher = _teacher(targets, p, has=has)
    teacher["teacher_next_token"][0, 0] = targets[0] + 1  # a row off its label
    with pytest.raises(RuntimeError, match="not on their own label"):
        fused_offline_kd_loss(hidden[None], targets[None], weight, teacher, OfflineKDConfig(), chunk_size=4)
    teacher = _teacher(targets, p, has=has.clone().index_fill_(0, torch.tensor([0]), False))
    with pytest.raises(RuntimeError, match="KD coverage 8/9"):
        fused_offline_kd_loss(hidden[None], targets[None], weight, teacher, OfflineKDConfig(), chunk_size=4)
    fused_offline_kd_loss(
        hidden[None], targets[None], weight, teacher, OfflineKDConfig(min_coverage=None), chunk_size=4
    )
    teacher["teacher_next_token"][0, 0] = DROPPED_NEXT  # dropped by the loader's token check: counted, not a gap
    _, stats = fused_offline_kd_loss(hidden[None], targets[None], weight, teacher, OfflineKDConfig(), chunk_size=4)
    assert math.isclose(reduce_metric_sums(stats.metric_sums, True)["kd token mismatch"], 1 / 9)

    teacher = _teacher(targets, p, has=has)
    teacher["teacher_sample_ids"][0, 1, 0] = weight.shape[0]  # a teacher id past the student's vocabulary
    with pytest.raises(ValueError, match="outside the student vocabulary of 64"):
        fused_offline_kd_loss(hidden[None], targets[None], weight, teacher, OfflineKDConfig(), chunk_size=4)
    past = targets.clone()  # only the last label past the vocabulary (a pack cut mid-document), its row on that label
    past[-1] = weight.shape[0]
    teacher = _teacher(targets, p, has=has)
    teacher["teacher_next_token"][0, -1] = weight.shape[0]
    with pytest.raises(ValueError, match="outside the student vocabulary of 64"):
        fused_offline_kd_loss(hidden[None], past[None], weight, teacher, OfflineKDConfig(), chunk_size=4)
    teacher = _teacher(targets, p, has=has)
    teacher["teacher_tail_logp"] = teacher["teacher_tail_logp"][:, :-1]
    with pytest.raises(ValueError, match="teacher_tail_logp has shape"):
        fused_offline_kd_loss(hidden[None], targets[None], weight, teacher, OfflineKDConfig(), chunk_size=4)
    teacher = _teacher(targets, p, has=has, draws=torch.full((targets.numel(), 2), -1))
    with pytest.raises(ValueError, match="carry 2 draws, tail_samples needs 4"):
        fused_offline_kd_loss(hidden[None], targets[None], weight, teacher, OfflineKDConfig(), chunk_size=4)
    for broken in ({"teacher_next_logp": None}, {"teacher_topk_logp": teacher["teacher_topk_logp"].bfloat16()}):
        rows = {key: value for key, value in (teacher | broken).items() if value is not None}  # a key missing, bf16
        with pytest.raises(ValueError, match="FP32 log-probs"):
            fused_offline_kd_loss(hidden[None], targets[None], weight, rows, OfflineKDConfig(), chunk_size=4)
    teacher, n = _teacher(targets, p, has=has), targets.numel()
    for edges in ([0, 6, 3, n], [0, 4, 4, n], [0, n - 1], [], [[0, n]]):  # decreasing, empty segment, short, none, 2-D
        with pytest.raises(ValueError, match="increasing boundaries cover the complete sequence"):
            fused_offline_kd_loss(
                hidden[None],
                targets[None],
                weight,
                teacher,
                OfflineKDConfig(),
                cu_seq_lens=torch.tensor(edges),
                chunk_size=4,
            )


#: (settings, how many differences Megatron ``kd_recipe.differences`` lists for the matching flags / env).
OFF_RECIPE_CASES = [
    ({}, []), ({"alpha": 0.75}, ["alpha"]), ({"alpha": 1.0}, ["alpha"]), ({"alpha": 0.0}, ["alpha"]),
    ({"tail": "bucket"}, ["tail"]), ({"tail": "bucket", "tail_samples": 2}, ["tail"]),
    ({"tail": "bucket", "top_k": 32}, ["top_k", "tail"]), ({"tail": "bucket", "temperature": 2.0}, ["temperature", "tail"]),
    ({"tail": "data_draw"}, ["tail"]), ({"tail": "drop"}, ["tail"]), ({"tail_samples": 2}, ["tail_samples"]),
    ({"exact_y": True}, ["exact_y"]), ({"verify_tokens": False}, ["verify_tokens"]),
    ({"max_token_mismatch": -1}, ["max_token_mismatch"]), ({"max_token_mismatch": 5}, ["max_token_mismatch"]),
    ({"min_coverage": 0.9}, ["min_coverage"]), ({"min_coverage": None}, ["min_coverage"]),
]  # fmt: skip


@pytest.mark.parametrize(("fields", "megatron_differences"), OFF_RECIPE_CASES)
def test_off_recipe_needs_a_reason_exactly_when_megatron_does(fields: dict, megatron_differences: list[str]) -> None:
    """``megatron_differences``: the settings Megatron's ``kd_recipe.differences`` lists for the matching flags, in its
    order (tail samples only with the sampled tail; the coverage floor 1 or above is on the recipe)."""
    assert [what.split()[0] for what in OfflineKDConfig(**fields).differences()] == megatron_differences
    if megatron_differences:
        with pytest.raises(ValueError, match="off the recipe"):
            OfflineKDConfig(**fields).check()
        assert "OFF the recipe" in OfflineKDConfig(**fields, off_recipe="test").check()
    else:
        OfflineKDConfig(**fields).check()
        with pytest.raises(ValueError, match="drop it"):
            OfflineKDConfig(**fields, off_recipe="stale").check()


@pytest.mark.parametrize(
    ("fields", "problem"),
    [({"min_coverage": 0.0}, "min_coverage 0.0 must be"), ({"min_coverage": 1.5}, "min_coverage 1.5 must be"),
     ({"max_token_mismatch": -2}, "max_token_mismatch -2 must be"), ({"alpha": 1.5}, "alpha 1.5 must be"),
     ({"tail": "other"}, "tail 'other' not in"), ({"tail": "bucket", "temperature": 0.0}, "temperature 0.0 must be"),
     ({"temperature": 2.0}, "need T 1"), ({"tail": "data_draw", "exact_y": True}, "cannot be combined"),
     ({"tail": "bucket", "top_k": 65}, "top_k 65"), ({"tail_samples": 5}, "tail_samples 5"),
     ({"data_draw_calibration": "c.json"}, "without tail data_draw"), ({"off_recipe": " "}, "needs a reason")],
)  # fmt: skip
def test_invalid_settings_stop_the_run(fields: dict, problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        OfflineKDConfig(**{"off_recipe": "test"} | fields).check()


def test_the_kd_forward_needs_the_fused_ce_aligned_labels_and_whole_cp_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _Native()
    with pytest.raises(ValueError, match="requires the chunked fused weighted CE"):  # not configured
        configure_offline_kd(model, None, OfflineKDConfig(), **CHUNKED, chunk_size=4)  # type: ignore[arg-type]
    wrapper = HFModel.__new__(HFModel)
    nn.Module.__init__(wrapper)
    wrapper.model, wrapper.hf_config = model, model.config
    configure_fused_weighted_ce(model, wrapper.fused_weighted_ce_spec(), exponent=0, chunk_size=4)
    for backend, exponent in (("segmented", 0.0), ("chunked", 0.5)):
        with pytest.raises(ValueError, match="requires the chunked fused weighted CE"):
            configure_offline_kd(model, None, OfflineKDConfig(), chunk_size=4, backend=backend, exponent=exponent)  # type: ignore[arg-type]
    configure_offline_kd(model, wrapper.fused_weighted_ce_spec(), OfflineKDConfig(), **CHUNKED, chunk_size=4)
    _, _, targets, p = _case(vocab=70, length=10)
    teacher = _teacher(targets, p.float(), has=torch.ones_like(targets, dtype=torch.bool))
    ids = torch.randint(70, (1, 10))
    with pytest.raises(ValueError, match="pre-aligned next-token targets"):
        model(input_ids=ids, labels=targets[None], **teacher)
    monkeypatch.setattr(offline_kd.dist, "get_world_size", lambda group: 2)
    model._cosmos_cp_group = object()  # a CP2 shard of 10 positions needs teacher rows for 20
    with pytest.raises(ValueError, match="must cover the 20 positions"):
        model(input_ids=ids, labels=targets[None], labels_are_next_token_targets=True, **teacher)


class _Native(nn.Module):
    """A one-layer native text model with the fused-CE hooks (``model``, ``lm_head``)."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="qwen3_vl",
            vision_config=SimpleNamespace(),
            auto_map={"AutoModel": "x"},
        )
        self.model = nn.Embedding(70, 16)
        self.model.forward = lambda input_ids, **kwargs: SimpleNamespace(
            last_hidden_state=nn.Embedding.forward(self.model, input_ids)
        )  # type: ignore[method-assign]  # noqa: E501
        self.lm_head = nn.Linear(16, 70, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **kwargs: Any) -> Any:
        return SimpleNamespace(logits=self.lm_head(self.model(input_ids).last_hidden_state))


def test_the_executor_trains_kd_on_teacher_batches_and_validates_on_ce(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    model = _Native()
    wrapper = HFModel.__new__(HFModel)
    nn.Module.__init__(wrapper)
    wrapper.model, wrapper.hf_config = model, model.config
    configure_fused_weighted_ce(model, wrapper.fused_weighted_ce_spec(), exponent=0, chunk_size=4)
    configure_offline_kd(model, wrapper.fused_weighted_ce_spec(), OfflineKDConfig(), **CHUNKED, chunk_size=4)

    def use_tiny_model(pipeline: ReasonerPipeline, config: ReasonerPipelineConfig, checkpoint: Any) -> None:
        pipeline.model, pipeline.hf_config, pipeline.parallel_dims = wrapper, model.config, None

    monkeypatch.setattr(reasoner_manifest, "_init_vlm", use_tiny_model)
    monkeypatch.setattr(flash_attn, "init_flash_attn_meta", lambda deterministic: None)
    config = ReasonerExecutorConfig(
        policy=ReasonerExecutorPolicyConfig(
            use_weighted_ce=True, weighted_ce_exponent=0, normalize_weighted_ce_over_accumulation_window=True
        )
    )
    policy = PolicyConfig(enable_fused_weighted_ce=True, attn_implementation="cosmos")
    executor = ReasonerExecutor(
        ReasonerPipeline(ReasonerPipelineConfig(policy=policy), config, checkpoint=None), config
    )
    _, _, targets, p = _case(vocab=70, length=10)
    ids = torch.randint(70, (1, 10))
    boundaries = torch.tensor([0, 4, 10], dtype=torch.int32)
    batch = {
        "input_ids": ids,
        "next_token_labels": targets[None],
        "position_ids": torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4, 5]).expand(3, 1, -1),
        "true_packing": True,
        TRUE_PACKING_CPU_PREPARED_KEY: True,
        "seq_lens": [4, 6],
        "packed_cu_seq_lens": boundaries,
        "packed_max_length": 6,
    }
    teacher = _teacher(targets, p.float(), has=torch.ones_like(targets, dtype=torch.bool))
    output, loss = executor.training_step(batch | teacher, iteration=0)
    hidden = model.model(ids).last_hidden_state
    expected, stats = fused_offline_kd_loss(
        hidden, targets[None], model.lm_head.weight, teacher, OfflineKDConfig(), cu_seq_lens=boundaries, chunk_size=4
    )
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(output["offline_kd_metric_sums"], stats.metric_sums)
    val, _ = executor.validation_step(dict(batch), iteration=0)  # no teacher rows: CE, as Megatron's validation
    torch.testing.assert_close(val["val_token_ce_sum"], stats.token_ce_sum)
    val, _ = executor.validation_step(batch | teacher, iteration=0)  # with teacher rows: still CE
    torch.testing.assert_close(val["val_token_ce_sum"], stats.token_ce_sum)
    with pytest.raises(RuntimeError, match="training microbatch without teacher rows"):
        executor.training_step(dict(batch), iteration=0)


def test_the_teacher_log_probs_reach_the_loss_bit_for_bit_through_a_bf16_fsdp_root(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The FSDP root's bf16 MixedPrecisionPolicy casts floating forward inputs; the FP32 log-probs must not be rounded."""
    model = _Native()
    wrapper = HFModel.__new__(HFModel)
    nn.Module.__init__(wrapper)
    wrapper.model, wrapper.hf_config = model, model.config
    configure_fused_weighted_ce(model, wrapper.fused_weighted_ce_spec(), exponent=0, chunk_size=4)
    configure_offline_kd(model, wrapper.fused_weighted_ce_spec(), OfflineKDConfig(), **CHUNKED, chunk_size=4)
    seen: list[dict[str, torch.Tensor]] = []
    real = offline_kd.fused_offline_kd_loss
    monkeypatch.setattr(offline_kd, "fused_offline_kd_loss", lambda *a, **k: seen.append(a[3]) or real(*a, **k))
    _, _, targets, p = _case(vocab=70, length=10)
    targets[3] = targets[2]  # every position trains
    teacher = _teacher(targets, p.float(), has=torch.ones_like(targets, dtype=torch.bool))
    sample = {
        "input_ids": torch.randint(70, (10,)),
        "next_token_labels": targets,
        "loss_mask": torch.ones(10, dtype=torch.bool),
        "cu_seqlens": torch.tensor([0, 10], dtype=torch.int32),
        "pack_row": torch.tensor(0),
        "content_tokens": torch.tensor(10),  # []
        "position_ids": torch.arange(10),
        "max_seqlen": torch.tensor(10),
    }
    batch = _pack_teacher_batch([sample | {key: value[0] for key, value in teacher.items()}])  # the KD loader's collate
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'rendezvous'}")
    try:
        mesh = init_device_mesh("cpu", (1,))
        fully_shard(model, mesh=mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16))
        inputs = {"input_ids": batch["input_ids"], "labels": batch["next_token_labels"]}
        inputs |= {"labels_are_next_token_targets": True, "cu_seq_lens_q": batch["packed_cu_seq_lens"]}
        model(**inputs, **{key: batch[key] for key in offline_kd.TEACHER_FORWARD_KEYS})
        with pytest.raises(ValueError, match="FP32 log-probs"):  # without the bit views the root casts them to bf16
            model(**inputs, **teacher)
    finally:
        dist.destroy_process_group()
    for key in offline_kd.TEACHER_FLOAT_KEYS:
        assert seen[0][key].dtype == torch.float32 and torch.equal(seen[0][key], teacher[key])


def _cp_check(cp: int, group: dist.ProcessGroup) -> None:
    """KD at CP ``cp`` (DP ``4 // cp``) through the KD forward: the WORLD-averaged loss, head and embedding gradients and
    the summed report equal the dense CP1 KD over the same rows."""
    torch.manual_seed(0)
    model = _Native()
    wrapper = HFModel.__new__(HFModel)
    nn.Module.__init__(wrapper)
    wrapper.model, wrapper.hf_config = model, model.config
    configure_fused_weighted_ce(model, wrapper.fused_weighted_ce_spec(), exponent=0, chunk_size=3)
    configure_offline_kd(model, wrapper.fused_weighted_ce_spec(), OfflineKDConfig(), **CHUNKED, chunk_size=3)
    boundaries = torch.tensor([0, 5, 16], dtype=torch.int32)  # a document boundary inside a CP shard
    rows = []
    for seed in range(4 // cp):  # one row per DP replica
        _, _, targets, p = _case(vocab=70, length=16, seed=seed)
        has = torch.ones_like(targets, dtype=torch.bool).index_fill_(0, torch.tensor([7]), False)  # dropped row
        teacher = _teacher(targets, p, has=has)
        teacher["teacher_next_token"][0, 7] = DROPPED_NEXT
        ids = torch.randint(70, (1, 16), generator=torch.Generator().manual_seed(seed))
        rows.append((ids, targets[None], teacher))
    inputs = {"labels_are_next_token_targets": True, "cu_seq_lens_q": boundaries}
    parameters = (model.model.weight, model.lm_head.weight)
    with patch.object(offline_kd.dist, "is_initialized", lambda: False):  # the dense reference, no collectives
        outputs = [model(input_ids=ids, labels=targets, **inputs, **teacher) for ids, targets, teacher in rows]
    counts = [output.stats.objective_denominator.double() for output in outputs]
    reference = sum(output.loss * count for output, count in zip(outputs, counts, strict=True)) / sum(counts)
    expected_grads = torch.autograd.grad(reference, parameters)
    expected_sums = sum(output.stats.metric_sums for output in outputs)

    rank, width = dist.get_rank(group), 16 // cp
    ids, targets, teacher = rows[dist.get_rank() // cp]
    section = slice(rank * width, (rank + 1) * width)
    model._cosmos_cp_group = group
    output = model(input_ids=ids[:, section], labels=targets[:, section], **inputs, **teacher)
    grads = torch.autograd.grad(output.loss, parameters)
    loss = output.loss.detach().clone()  # WORLD means: FSDP averages the gradients over WORLD
    dist.all_reduce(loss)
    torch.testing.assert_close(loss.double() / 4, reference.detach(), rtol=1e-6, atol=1e-7)
    for grad, expected in zip(grads, expected_grads, strict=True):
        grad = grad.clone()
        dist.all_reduce(grad)
        torch.testing.assert_close(grad / 4, expected, rtol=2e-5, atol=2e-6)
    sums = output.stats.metric_sums.clone()
    dist.all_reduce(sums)
    torch.testing.assert_close(sums, expected_sums)
    dense = outputs[dist.get_rank() // cp].stats  # per document: the shards' parts add up to the dense row's
    for local, expected in ((output.stats.per_sample_objective_numerator, dense.per_sample_objective_numerator),
                            (output.stats.per_sample_valid_token_count, dense.per_sample_valid_token_count)):  # fmt: skip
        local = local.detach().clone()
        dist.all_reduce(local, group=group)
        torch.testing.assert_close(local, expected.detach(), rtol=1e-6, atol=1e-6)


def _cp_coverage_check(group: dist.ProcessGroup) -> None:
    """Each CP shard is judged on its own rows, as Megatron's ranks, and every peer stops together."""
    targets, rank = torch.arange(4), dist.get_rank(group)
    has = torch.tensor([True, True, True, False])  # 3/4 on every shard
    check_teacher_batch(targets, has, torch.where(has, targets, -1), torch.tensor(3), 70, 0.7, group=group)
    has = torch.full((4,), rank != 0)  # shard 0 has none; the whole row would have 12/16
    message = "KD coverage 0/4" if rank == 0 else "another rank's KD coverage"
    with pytest.raises(RuntimeError, match=message):
        check_teacher_batch(targets, has, torch.where(has, targets, -1), torch.tensor(3), 70, 0.7, group=group)


def _dp_cp_coverage_check(group: dist.ProcessGroup) -> None:
    """DP2 x CP2: one teacher row missing on rank 0 stops all four ranks before the WORLD loss-count reduction, where
    the other replica would otherwise wait; complete rows pass on every rank."""
    hidden, weight, targets, p = _case(vocab=70, length=16, seed=dist.get_rank() // 2)
    section = slice(dist.get_rank(group) * 8, (dist.get_rank(group) + 1) * 8)

    def loss(has: torch.Tensor) -> None:
        teacher = {key: value[:, section] for key, value in _teacher(targets, p, has=has).items()}
        fused_offline_kd_loss(
            hidden[section][None],
            targets[section][None],
            weight,
            teacher,
            OfflineKDConfig(),
            context_parallel_group=group,
            chunk_size=3,
        )

    has = torch.ones_like(targets, dtype=torch.bool)
    loss(has)
    has[1] = dist.get_rank() != 0
    with pytest.raises(RuntimeError, match="KD coverage 6/7" if dist.get_rank() == 0 else "another rank's KD coverage"):
        loss(has)


def _cp_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=120))
    try:
        pairs = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        _cp_check(4, dist.group.WORLD)  # CP4
        _cp_coverage_check(dist.group.WORLD)
        _cp_check(2, pairs[rank // 2])  # DP2 x CP2
        _dp_cp_coverage_check(pairs[rank // 2])
    finally:
        dist.destroy_process_group()


def test_context_parallel_kd_matches_the_dense_kd(tmp_path: Any) -> None:
    spawn(_cp_worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=4, join=True)

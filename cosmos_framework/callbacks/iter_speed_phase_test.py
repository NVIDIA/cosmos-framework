# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""IterSpeed times the phases a pipeline names per step and reports each one's mean and max."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

import cosmos_framework.callbacks.iter_speed as iter_speed_module
from cosmos_framework.callbacks.iter_speed import IterSpeed
from cosmos_framework.runtime.profiling.method_timer import GradMark

pytestmark = [
    pytest.mark.L0,
    pytest.mark.GPU,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA events need a GPU"),
]

_SLEEP_CYCLES = 10_000_000


class _Sleep(torch.autograd.Function):
    """Keeps the stream busy in the forward and in the backward."""

    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor) -> torch.Tensor:
        torch.cuda._sleep(_SLEEP_CYCLES)
        return tensor.clone()

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> torch.Tensor:
        torch.cuda._sleep(_SLEEP_CYCLES)
        return grad


class _Decoder(nn.Module):
    def forward(self, *, inputs_embeds: torch.Tensor) -> torch.Tensor:  # [N,D] -> [N,D]
        return _Sleep.apply(inputs_embeds)


class _PatchEmbed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:  # [N,D] -> [N,D]
        return self.proj(pixels)


class _Tower(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = _PatchEmbed()

    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, None]:  # [N,D] -> ([N,D], None)
        return _Sleep.apply(self.patch_embed(pixels)), None


class _Pipeline(nn.Module):
    """Names a decoder and a vision tower as its phases, as ReasonerPipeline.phase_timing_targets does."""

    def __init__(self) -> None:
        super().__init__()
        self.decoder = _Decoder()
        self.tower = _Tower()

    def phase_timing_targets(self) -> tuple[dict[str, tuple[Any, str]], dict[str, Any]]:
        forward = {"vision_fwd": (self.tower, "forward"), "decoder_fwd": (self.decoder, "forward")}
        backward = {
            "decoder_bwd": ([GradMark(self.decoder, "forward")], [GradMark(self.decoder, "forward", "inputs_embeds")]),
            "vision_bwd": ([GradMark(self.tower, "forward")], [GradMark(self.tower.patch_embed, "forward")]),
        }
        return forward, backward

    def step(self) -> torch.Tensor:
        pixels = torch.randn(8, 4, device="cuda")  # [N,D]
        embeds, _ = self.tower(pixels)
        return self.decoder(inputs_embeds=embeds).sum()


def _sleep_seconds() -> float:
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    torch.cuda._sleep(_SLEEP_CYCLES)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 1000.0


def _train_step(callback: IterSpeed, model: _Pipeline, iteration: int) -> None:
    callback.on_training_step_start(model, {}, iteration=iteration)
    loss = model.step()
    callback.on_before_backward(model, loss, iteration=iteration)
    loss.backward()
    callback.on_after_backward(model, iteration=iteration)
    torch.cuda.synchronize()
    callback.on_training_step_end(model, {}, {}, loss.detach(), iteration=iteration)


def test_phases_are_timed_per_step_reported_and_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    logged: dict[str, Any] = {}
    monkeypatch.setattr(
        iter_speed_module, "wandb", SimpleNamespace(run=True, log=lambda payload, step: logged.update(payload))
    )
    model = _Pipeline().cuda()
    originals = {
        "tower": model.tower.forward,
        "decoder": model.decoder.forward,
        "embed": model.tower.patch_embed.forward,
    }
    callback = IterSpeed(every_n=1, hit_thres=0, save_s3=False)
    callback.trainer = SimpleNamespace(
        executor=SimpleNamespace(), config=SimpleNamespace(trainer=SimpleNamespace(grad_accum_iter=1))
    )
    callback.on_train_start(model, iteration=0)
    assert list(callback._phase_timers) == ["vision_fwd", "decoder_fwd", "decoder_bwd", "vision_bwd"]

    sleep = _sleep_seconds()
    _train_step(callback, model, iteration=1)
    # A validation forward between steps: not armed, so it adds nothing to the next step's reading.
    with torch.no_grad():
        model.eval()
        model.step()
        model.train()
    _train_step(callback, model, iteration=2)

    # Window 1 only seeds the clock; window 2 reports step 2 (the series is cleared after each window).
    assert logged, "the second window logs to wandb"
    for phase in ("vision_fwd", "decoder_fwd", "decoder_bwd", "vision_bwd"):
        mean = logged[f"timer/{phase}_sec_per_iteration"]
        assert 0.8 * sleep < mean < 1.5 * sleep + 0.002, (phase, mean, sleep)
        assert logged[f"timer/{phase}_sec_per_iteration_max"] == pytest.approx(mean)

    callback.on_train_end(model, iteration=2)
    assert model.tower.forward == originals["tower"]
    assert model.decoder.forward == originals["decoder"]
    assert model.tower.patch_embed.forward == originals["embed"]
    assert callback._phase_timers == {}


def test_an_update_of_several_micro_steps_is_timed_as_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """With gradient accumulation the step start fires every micro-step; the update's micro-steps are summed."""
    logged: dict[str, Any] = {}
    monkeypatch.setattr(
        iter_speed_module, "wandb", SimpleNamespace(run=True, log=lambda payload, step: logged.update(payload))
    )
    model = _Pipeline().cuda()
    callback = IterSpeed(every_n=1, hit_thres=0, save_s3=False)
    trainer = SimpleNamespace(
        executor=SimpleNamespace(),
        config=SimpleNamespace(trainer=SimpleNamespace(grad_accum_iter=2)),
        grad_accum_iter=0,
    )
    callback.trainer = trainer
    callback.on_train_start(model, iteration=0)
    sleep = _sleep_seconds()
    for iteration in (1, 2):
        for micro_step in range(2):
            trainer.grad_accum_iter = micro_step
            callback.on_training_step_start(model, {}, iteration=iteration)
            loss = model.step()
            callback.on_before_backward(model, loss, iteration=iteration)
            loss.backward()
            callback.on_after_backward(model, iteration=iteration)
        trainer.grad_accum_iter = 0
        torch.cuda.synchronize()
        callback.on_training_step_end(model, {}, {}, loss.detach(), iteration=iteration)
    for phase in ("vision_fwd", "decoder_fwd", "decoder_bwd", "vision_bwd"):
        mean = logged[f"timer/{phase}_sec_per_iteration"]
        assert 1.6 * sleep < mean < 3.0 * sleep + 0.004, (phase, mean, sleep)
    callback.on_train_end(model, iteration=2)


def test_phase_timers_can_be_turned_off() -> None:
    model = _Pipeline().cuda()
    callback = IterSpeed(every_n=1, hit_thres=0, save_s3=False, phase_timers=False)
    callback.trainer = SimpleNamespace(executor=SimpleNamespace())
    callback.on_train_start(model, iteration=0)
    assert callback._phase_timers == {}
    assert "forward" not in vars(model.decoder)

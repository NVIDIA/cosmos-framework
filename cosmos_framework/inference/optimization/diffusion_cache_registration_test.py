# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""RF-033-3 (REVIEW-15264 M2): the executor's step registration drives the installed cache as the original sampler did.

The real ``MoTPipelineExecutor.generate_latents`` runs over the generate_latents regression fakes (deterministic
denoiser, fake tokenizers, the real UniPC solver); the cache module is installed as in production and spied on at
``begin_step`` and at the ``denoise`` the installer wraps, so the event stream shows, per solver step, the registration
(with the solver's step index and the original's pathway names) before the step's first forward, and the forced padding
call arriving unregistered.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from cosmos_framework.inference.optimization.diffusion_cache_setup import (
    DiffusionCacheOptions,
    install_diffusion_cache_on_executor,
)
from cosmos_framework.runtime.manifests.mot_inference import build_mot_inference_executor
from cosmos_framework.trainer.pipelines.mot import sampling_batches
from cosmos_framework.trainer.pipelines.mot.generate_latents_regression_test import (
    COMMON,
    T2I_REQUEST,
    _Denoiser,
    _snapshot,
    _TextTokenizer,
    _VideoTokenizer,
)


class _LanguageModel(torch.nn.Module):
    """The attribute the cache installs its decision on; the fake denoiser's forward never reaches it."""

    def forward(self, pack: dict, **kwargs: Any) -> tuple[dict, dict]:
        return pack, {}


class _CachedDenoiser(_Denoiser):
    def __init__(self) -> None:
        super().__init__()
        self.language_model = _LanguageModel()


def _executor_with_spied_cache(path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, list[tuple]]:
    executor = build_mot_inference_executor(_CachedDenoiser(), _VideoTokenizer(), _TextTokenizer(), _snapshot(path))
    events: list[tuple] = []
    box: dict[str, Any] = {}
    real_denoise = executor.pipeline.denoise

    def spied_denoise(*args: Any, **kwargs: Any) -> Any:
        # The installer wraps this as the original denoise: the registered pathway of the call is in the context.
        context = box["cache"]._denoise_context
        events.append(("denoise", None if context is None else context[2]))
        return real_denoise(*args, **kwargs)

    executor.pipeline.denoise = spied_denoise
    cache = install_diffusion_cache_on_executor(executor, DiffusionCacheOptions(enabled=True))
    box["cache"] = cache
    real_begin_step = cache.begin_step

    def spied_begin_step(step_index: int, pathways: tuple[str, ...]) -> None:
        events.append(("begin", step_index, tuple(pathways)))
        real_begin_step(step_index, pathways)

    monkeypatch.setattr(cache, "begin_step", spied_begin_step)
    return executor, cache, events


def _run(executor: Any, **overrides: Any) -> list[float]:
    """One request; returns the solver timesteps the denoiser saw (one per registered forward)."""
    options = COMMON | T2I_REQUEST | overrides
    prompts = options.pop("prompts")
    executor.pipeline.net.calls.clear()
    executor.generate_latents(prompts, **options)
    return [timestep for _, timestep in executor.pipeline.net.calls]


def _per_step(steps: int, pathways: tuple[str, ...]) -> list[tuple]:
    return [item for k in range(steps) for item in (("begin", k, pathways), *(("denoise", p) for p in pathways))]


@pytest.mark.L0
@pytest.mark.CPU
def test_the_executor_registers_each_solver_step_before_its_forwards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = COMMON["num_steps"]
    executor, cache, events = _executor_with_spied_cache(tmp_path, monkeypatch)
    # (a) once per solver step with the index the solver reported, (b) before the step's forward, (c) ("cond",).
    timesteps = _run(executor, guidance=1.0)
    assert len(timesteps) == steps and timesteps == sorted(timesteps, reverse=True)
    assert events == _per_step(steps, ("cond",))
    # The generation lifetime is the call's: reset afterwards, nothing pending.
    assert cache._pending_pathways == [] and cache._pathways == {}
    # (c) guided on every step: cond then uncond, both forwards after the registration.
    events.clear()
    _run(executor, guidance=1.5)
    assert events == _per_step(steps, ("cond", "uncond"))
    # (c) guidance interval: the two middle steps are guided, the first and last are not (the original's
    # interval rule, needs_cfg = lo < t < hi, applied to the registered pathways).
    events.clear()
    inside = (timesteps[1] + timesteps[2]) / 2, (timesteps[0] + timesteps[1]) / 2
    lo, hi = (timesteps[2] + timesteps[3]) / 2, (timesteps[0] + timesteps[1]) / 2
    del inside
    _run(executor, guidance=1.5, guidance_interval=(lo, hi))
    expected = (
        _per_step(1, ("cond",))
        + [
            item
            for k in (1, 2)
            for item in (("begin", k, ("cond", "uncond")), ("denoise", "cond"), ("denoise", "uncond"))
        ]
        + [("begin", 3, ("cond",)), ("denoise", "cond")]
    )
    assert events == expected
    # (c) batched CFG: one registered pathway, one doubled forward per step.
    events.clear()
    _run(executor, guidance=1.5, use_batched_cfg=True)
    assert events == _per_step(steps, ("batched_cfg",))
    # (d) the alignment padding calls stay unregistered: force one padding call and watch it arrive with
    # no registration and no pathway (the cache bypasses it, omni_mot_model.py:4559).
    # A one-rank stand-in for an aligned group: its agreements stay local, and it pads once.
    events.clear()
    alignment = sampling_batches.SamplingAlignment
    monkeypatch.setattr(alignment, "of", classmethod(lambda cls, parallel_dims, device: cls(object(), device)))
    monkeypatch.setattr(alignment, "request", lambda self, *flags, calls=1: tuple(bool(flag) for flag in flags))
    monkeypatch.setattr(alignment, "all_allow", lambda self, *flags: tuple(bool(flag) for flag in flags))
    monkeypatch.setattr(
        alignment, "step", lambda self, needs_guidance, postprocess_forwards=0, refused=False: needs_guidance
    )
    monkeypatch.setattr(alignment, "pad", lambda self, velocity_call: velocity_call())
    _run(executor, guidance=1.0)
    assert events == _per_step(steps, ("cond",)) + [("denoise", None)]

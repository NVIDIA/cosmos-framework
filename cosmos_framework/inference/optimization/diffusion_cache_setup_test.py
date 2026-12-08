# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RF-033-3: the installer presents the route's executor to the original's cache module as its inference pipe."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.inference.optimization import diffusion_cache_setup as setup
from cosmos_framework.inference.optimization.diffusion_cache import DiffusionCache
from cosmos_framework.inference.optimization.diffusion_cache_setup import (
    CAUSAL_MULTIVIEW_MESSAGE,
    REINSTALL_MESSAGE,
    UNSUPPORTED_EXECUTOR_MESSAGE,
    DiffusionCacheOptions,
    install_diffusion_cache_on_executor,
)


class _LanguageModel:
    def forward(self, pack: dict, **kwargs: Any) -> tuple[dict, dict]:
        return pack, {}


class _Pipeline:
    """The three attributes the cache module patches or reads on ``pipe.model``, plus the config predicate reads."""

    def __init__(self, *, causal_multiview: bool = False) -> None:
        self.config = SimpleNamespace(
            video_temporal_causal=causal_multiview,
            teacher_forcing_kv_implementation="multiview_flex_kv" if causal_multiview else None,
        )
        self.net = SimpleNamespace(language_model=_LanguageModel())
        self.parallel_dims = None
        self.denoise_contexts: list[Any] = []

    def denoise(self, net: Any = None, data_batch_packed: Any = None, memory: Any = None) -> dict:
        # Observed from inside the original call: the cache captured this call's batch, memory and pathway.
        cache = getattr(self, "_diffusion_cache", None)
        self.denoise_contexts.append(None if cache is None else cache._denoise_context)
        return {"preds_vision": []}


class FixedStepSampler:  # the duck-typed class name _resolve_generation_num_steps looks for
    def __init__(self, t_list: list[float]) -> None:
        self.t_list = t_list


class _Executor:
    def __init__(self, pipeline: _Pipeline, sampler: Any = None) -> None:
        self.pipeline = pipeline
        self._sampler = sampler
        self.generation_steps: list[int] = []

    @property
    def sampler(self) -> Any:
        return self._sampler

    def generate_latents(self, prompts: list[str], **options: Any) -> list[str]:
        # Observed from inside the original call: the cache adopted this call's step count.
        self.generation_steps.append(self.pipeline._diffusion_cache.num_steps)
        return list(prompts)


@pytest.mark.L0
@pytest.mark.CPU
def test_options_follow_the_original_setup_arguments() -> None:
    assert DiffusionCacheOptions().enabled is False  # the original's shared setup default (args.py:832)
    assert DiffusionCacheOptions().config_overrides() is None
    assert DiffusionCacheOptions(thresh=0.5, residual_order=2, max_consecutive_cached=3).config_overrides() == {
        "diffusion_cache_thresh": 0.5,
        "residual_order": 2,
        "max_consecutive_cached": 3,
    }
    with pytest.raises(ValueError, match="non-negative"):
        DiffusionCacheOptions(enabled=True, max_consecutive_cached=-1).validate()
    DiffusionCacheOptions(enabled=True, max_consecutive_cached=0).validate()


@pytest.mark.L0
@pytest.mark.CPU
def test_disabled_options_install_nothing() -> None:
    executor = _Executor(_Pipeline())
    generate = executor.generate_latents
    assert install_diffusion_cache_on_executor(executor, DiffusionCacheOptions()) is None
    assert executor.generate_latents == generate
    assert not hasattr(executor.pipeline, "_diffusion_cache")


@pytest.mark.L0
@pytest.mark.CPU
def test_causal_multiview_replay_bypasses_the_cache_with_the_original_text(monkeypatch: pytest.MonkeyPatch) -> None:
    messages: list[str] = []
    monkeypatch.setattr(setup.log, "info", lambda message, *args, **kwargs: messages.append(message))
    executor = _Executor(_Pipeline(causal_multiview=True))
    assert install_diffusion_cache_on_executor(executor, DiffusionCacheOptions(enabled=True)) is None
    assert messages == [CAUSAL_MULTIVIEW_MESSAGE]
    assert not hasattr(executor.pipeline, "_diffusion_cache")


@pytest.mark.L0
@pytest.mark.CPU
def test_install_patches_generate_latents_and_denoise_through_the_pipeline() -> None:
    pipeline = _Pipeline()
    executor = _Executor(pipeline)
    cache = install_diffusion_cache_on_executor(executor, DiffusionCacheOptions(enabled=True))
    assert isinstance(cache, DiffusionCache) and pipeline._diffusion_cache is cache
    assert pipeline._diffusion_cache_installed is True
    # generate_samples_from_batch -> executor.generate_latents: the call's num_steps drives the generation lifetime,
    # the cache is reset afterwards (install(): patched_generate).
    assert executor.generate_latents(["a", "b"], num_steps=7, seed=[1, 2]) == ["a", "b"]
    assert executor.generation_steps == [7]
    # reset(): a fresh State for the adopted step count (step -1 until the first begin_step), no histories.
    assert cache.state == DiffusionCache.State(num_steps=7)
    assert cache._pathways == {} and cache._pending_pathways == []
    # denoise -> pipeline.denoise: the batch / memory / pathway capture surrounds the original call.
    batch = object()
    pipeline.denoise(data_batch_packed=batch, memory=None)
    assert pipeline.denoise_contexts == [(batch, None, None)]
    assert cache._denoise_context is None
    # net.language_model.forward is the patched decision; the original forward is still reachable through it
    # (no registered step -> bypass -> original output).
    pack = {"causal_seq": __import__("torch").zeros(2, 4), "full_only_seq": __import__("torch").zeros(3, 4)}
    assert pipeline.net.language_model.forward(pack) == (pack, {})


@pytest.mark.L0
@pytest.mark.CPU
def test_the_step_hook_registers_the_originals_pathway_names() -> None:
    pipeline = _Pipeline()
    executor = _Executor(pipeline)
    cache = install_diffusion_cache_on_executor(executor, DiffusionCacheOptions(enabled=True))
    cache.begin_generation(4)
    hook = pipeline._diffusion_cache_begin_step

    # _velocity_pathways (omni_mot_model.py:4395-4409): one conditional forward; cond + uncond; batched; cfg-parallel.
    def denoise_each_pathway() -> None:  # the patched denoise pops one registered pathway per call
        for _ in list(cache._pending_pathways):
            pipeline.denoise(data_batch_packed=object())

    hook(0, False)
    assert (cache.state.step, cache._active_pathways) == (0, ("cond",))
    denoise_each_pathway()
    hook(1, True)
    assert (cache.state.step, cache._active_pathways) == (1, ("cond", "uncond"))
    denoise_each_pathway()
    hook(2, True, batched_cfg=True)
    assert cache._active_pathways == ("batched_cfg",)
    denoise_each_pathway()
    hook(3, True, cfgp_rank=1)
    assert cache._active_pathways == ("cfgp",)
    assert [context[2] for context in pipeline.denoise_contexts] == ["cond", "cond", "uncond", "batched_cfg"]
    cache.reset()


@pytest.mark.L0
@pytest.mark.CPU
def test_begin_cache_step_declares_the_control_cfg_branch_in_legacy_order() -> None:
    """transfer.py:1207-1215 declares ("cond_no_control",) while the interval is active; omni_mot_model.py:4403-4409
    assigns pathways in call order: cond, the postprocess branches, uncond."""
    pipeline = _Pipeline()
    executor = _Executor(pipeline)
    cache = install_diffusion_cache_on_executor(executor, DiffusionCacheOptions(enabled=True))
    cache.begin_generation(4)
    hook = pipeline._diffusion_cache_begin_step

    def denoise_each_pathway() -> None:  # the patched denoise pops one registered pathway per call
        for _ in list(cache._pending_pathways):
            pipeline.denoise(data_batch_packed=object())

    hook(0, True, cfg_branches=("cond_no_control",))
    assert (cache.state.step, cache._active_pathways) == (0, ("cond", "cond_no_control", "uncond"))
    denoise_each_pathway()
    hook(1, False, cfg_branches=("cond_no_control",))
    assert (cache.state.step, cache._active_pathways) == (1, ("cond", "cond_no_control"))
    denoise_each_pathway()
    assert [context[2] for context in pipeline.denoise_contexts] == [
        "cond",
        "cond_no_control",
        "uncond",
        "cond",
        "cond_no_control",
    ]
    # omni_mot_model.py:4396-4402: cfgp_rank is None whenever a postprocess exists, so a control step never reaches the
    # cache with a CFG-parallel rank; were one passed, it would take precedence over the declared branches.
    hook(2, True, cfgp_rank=0, cfg_branches=("cond_no_control",))
    assert (cache.state.step, cache._active_pathways) == (2, ("cfgp",))
    cache.reset()


@pytest.mark.L0
@pytest.mark.CPU
def test_fixed_step_sampler_sets_the_generation_step_count_like_the_original() -> None:
    executor = _Executor(_Pipeline(), sampler=FixedStepSampler([1.0, 0.75, 0.5, 0.25, 0.0]))
    install_diffusion_cache_on_executor(executor, DiffusionCacheOptions(enabled=True))
    executor.generate_latents(["a"], num_steps=35)
    assert executor.generation_steps == [4]  # len(t_list) - 1, as _resolve_generation_num_steps resolves it


@pytest.mark.L0
@pytest.mark.CPU
def test_overrides_reach_the_cache_config_and_a_second_install_is_the_same_cache() -> None:
    executor = _Executor(_Pipeline())
    options = DiffusionCacheOptions(enabled=True, thresh=0.5, residual_order=2, max_consecutive_cached=3)
    cache = install_diffusion_cache_on_executor(executor, options)
    assert (cache.config.diffusion_cache_thresh, cache.config.residual_order, cache.config.max_consecutive_cached) == (
        0.5,
        2,
        3,
    )
    assert install_diffusion_cache_on_executor(executor, options) is cache
    with pytest.raises(ValueError, match=REINSTALL_MESSAGE[:40]):
        install_diffusion_cache_on_executor(executor, DiffusionCacheOptions(enabled=True, thresh=0.25))
    # Greptile 77564543: the flag off after a cached run is also a settings change -- the patched methods cannot be
    # removed in place, so the request is refused instead of silently running cached.
    with pytest.raises(ValueError, match=REINSTALL_MESSAGE[:40]):
        install_diffusion_cache_on_executor(executor, DiffusionCacheOptions())
    assert executor.pipeline._diffusion_cache is cache and executor.generate_latents != _Executor.generate_latents
    # An executor without a cache takes the flag off as before (an executor port without .pipeline included).
    assert install_diffusion_cache_on_executor(_Executor(_Pipeline()), DiffusionCacheOptions()) is None
    assert install_diffusion_cache_on_executor(object(), DiffusionCacheOptions()) is None
    # ... but cannot host the cache (REVIEW-15264 L1): a route message, not an AttributeError.
    with pytest.raises(ValueError, match=UNSUPPORTED_EXECUTOR_MESSAGE[:30]):
        install_diffusion_cache_on_executor(object(), DiffusionCacheOptions(enabled=True))


@pytest.mark.L0
@pytest.mark.CPU  # RF-032-4 T2 review-line finding: L0-only since tracked change (538b92d666b) -> silently deselected by the CI expression
def test_resolve_generation_num_steps_prefers_the_call_sampler_then_the_default_solver() -> None:
    """The cache reads the solver through the executor's model view (diffusion_cache_setup._ModelView: sampler ->
    executor.sampler); _resolve_generation_num_steps prefers the call's sampler kwarg and falls back to the default
    solver (RF-030 fixed-step explicit choice, Liang tracked change note 78400319): the Inferencer's explicit FixedStepSampler gives a
    distilled model len(t_list) - 1; a caller without a sampler on a UniPC default keeps the call's num_steps."""
    from types import SimpleNamespace

    from cosmos_framework.generation.diffusion.solvers.fixed_step import FixedStepSampler
    from cosmos_framework.inference.optimization.diffusion_cache import _resolve_generation_num_steps

    fixed = FixedStepSampler(t_list=[1.0, 0.75, 0.5, 0.25], sample_type="sde", num_train_timesteps=1000.0)
    unipc_default = SimpleNamespace(name="UniPCSampler stand-in (no t_list)")
    model = SimpleNamespace(sampler=unipc_default)
    assert _resolve_generation_num_steps(model, {"num_steps": 35, "sampler": fixed}) == 4
    assert _resolve_generation_num_steps(model, {"num_steps": 35}) == 35
    assert _resolve_generation_num_steps(model, {}) == 35
    # The legacy implicit case (a model whose default solver is the fixed-step one) still resolves from the default.
    assert _resolve_generation_num_steps(SimpleNamespace(sampler=fixed), {"num_steps": 35}) == 4

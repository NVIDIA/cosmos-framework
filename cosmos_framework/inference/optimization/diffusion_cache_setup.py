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

"""Install the original entry's SeaCache diffusion-time inference cache on the standalone route (RF-033-3)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any

from cosmos_framework.data.generator.processors.multiview import is_causal_multiview_config
from cosmos_framework.runtime.logging import log

CAUSAL_MULTIVIEW_MESSAGE = "Diffusion cache is disabled for causal multiview replay; its KV cache is model-controlled."
UNSUPPORTED_EXECUTOR_MESSAGE = (
    "--diffusion-cache needs the route's MoT executor (a pipeline with denoise and net.language_model); the supplied "
    "executor exposes no pipeline."
)
REINSTALL_MESSAGE = (
    "A diffusion cache is already installed on this executor and the requested settings differ (or ask for no cache); "
    "the original entry built one inference pipe per process, so the route neither reconfigures nor removes an "
    "installed cache -- use a new Inferencer for other diffusion-cache settings."
)


@dataclass(frozen=True)
class DiffusionCacheOptions:
    """The original's four diffusion-cache setup arguments (``common/args.py:832-852``); ``None`` keeps the default."""

    enabled: bool = False
    thresh: float | None = None
    residual_order: int | None = None
    max_consecutive_cached: int | None = None

    def validate(self) -> None:
        if self.max_consecutive_cached is not None and self.max_consecutive_cached < 0:
            raise ValueError("diffusion_cache_max_consecutive_cached must be a non-negative integer.")

    def config_overrides(self) -> dict[str, Any] | None:
        """The ``config_overrides`` the original built from its setup arguments; ``None`` when empty."""
        overrides = {}
        if self.thresh is not None:
            overrides["diffusion_cache_thresh"] = self.thresh
        if self.residual_order is not None:
            overrides["residual_order"] = self.residual_order
        if self.max_consecutive_cached is not None:
            overrides["max_consecutive_cached"] = self.max_consecutive_cached
        return overrides or None


class _ModelView:
    __slots__ = ("_executor",)

    def __init__(self, executor: Any) -> None:
        object.__setattr__(self, "_executor", executor)

    def __getattr__(self, name: str) -> Any:
        if name == "generate_samples_from_batch":
            return self._executor.generate_latents
        if name == "sampler":
            return self._executor.sampler
        return getattr(self._executor.pipeline, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "generate_samples_from_batch":
            self._executor.generate_latents = value
        else:
            setattr(self._executor.pipeline, name, value)


def begin_cache_step(
    cache: Any,
    step_index: int,
    needs_guidance: bool,
    *,
    batched_cfg: bool = False,
    cfgp_rank: int | None = None,
    cfg_branches: tuple[str, ...] = (),
) -> None:
    """Register a solver step and its denoise pathways as the original sampler did (omni_mot_model.py:4395-4409).

    ``cfg_branches`` are the postprocess branch names the original's ``VelocityPostprocess.cfg_branches(timestep)``
    declared (omni_mot_model.py:4386-4388); pathway assignment follows call order (cond, *cfg_branches, uncond).
    """
    from cosmos_framework.inference.optimization.diffusion_cache import _velocity_pathways

    cache.begin_step(
        step_index,
        _velocity_pathways(needs_guidance, cfg_branches=cfg_branches, batched_cfg=batched_cfg, cfgp_rank=cfgp_rank),
    )


def install_diffusion_cache_on_executor(executor: Any, options: DiffusionCacheOptions) -> Any | None:
    """Install the cache when ``options.enabled`` (``OmniInference._maybe_install_diffusion_cache``) and return it."""
    options.validate()
    pipeline = getattr(executor, "pipeline", None)
    if not options.enabled:
        if getattr(pipeline, "_diffusion_cache", None) is not None:
            raise ValueError(REINSTALL_MESSAGE)
        return None
    if pipeline is None:
        raise ValueError(UNSUPPORTED_EXECUTOR_MESSAGE)
    if is_causal_multiview_config(pipeline.config):
        log.info(CAUSAL_MULTIVIEW_MESSAGE)
        return None
    installed = getattr(pipeline, "_diffusion_cache", None)
    if installed is not None:
        if getattr(pipeline, "_diffusion_cache_options", None) != options:
            raise ValueError(REINSTALL_MESSAGE)
        executor._diffusion_cache = installed
        return installed
    from cosmos_framework.inference.optimization.diffusion_cache import install_diffusion_cache

    cache = install_diffusion_cache(
        pipe=SimpleNamespace(model=_ModelView(executor)),
        enabled=True,
        sample_args_list=[],
        config_overrides=options.config_overrides(),
    )
    pipeline._diffusion_cache_options = options
    pipeline._diffusion_cache_begin_step = partial(begin_cache_step, cache)
    # The raw source entry observes the same cache; the pipeline remains its state owner.
    executor._diffusion_cache = cache
    return cache

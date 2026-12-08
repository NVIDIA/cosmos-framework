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

"""Selected Q6 default construction and explicit distilled solver selection.

The one shared sampler retains source UniPC/EDM construction. Fixed-step is a
separate cached property and only published requests select it explicitly.
Training and inference owners share these source construction semantics.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.generation.diffusion.solvers.fixed_step import FixedStepSampler
from cosmos_framework.inference.config.execution import InferenceExecutionConfig
from cosmos_framework.inference.sampling.diffusion_policy import EDMSampler, UniPCSampler
from cosmos_framework.trainer.pipelines.mot.config import (
    FixedStepSamplerConfig,
    RectifiedFlowInferenceConfig,
)
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# Published Super 4Step distilled schedule (excluding the terminal 0.0 the solver appends).
SUPER_4STEP_T_LIST = [1.0, 0.9375, 0.8333333333333334, 0.625]

# A training executor's own config and the inference lifecycle config share the property.
LIFECYCLES = [
    pytest.param(SimpleNamespace(enable_inference_mode=False), id="training"),
    pytest.param(InferenceExecutionConfig(), id="inference"),
]


def _executor(pipeline_config: Any, lifecycle: Any) -> MoTPipelineExecutor:
    """Exercise the real lazy property without building training resources (as ``mot_test`` does)."""
    executor = object.__new__(MoTPipelineExecutor)
    executor.pipeline = SimpleNamespace(
        config=pipeline_config,
        device=torch.device("cpu"),
        dtype=torch.float32,
        tensor_kwargs={"device": torch.device("cpu"), "dtype": torch.float32},
    )
    executor.config = lifecycle
    return executor


def _pipeline_config(
    scheduler_type: str = "unipc",
    fixed_step: FixedStepSamplerConfig | None = None,
    *,
    num_train_timesteps: int = 1000,
    shift: float = 2.5,
) -> SimpleNamespace:
    return SimpleNamespace(
        rectified_flow_inference_config=RectifiedFlowInferenceConfig(
            scheduler_type=scheduler_type,
            num_train_timesteps=num_train_timesteps,
            shift=shift,
            use_dynamic_shifting=True,
        ),
        fixed_step_sampler_config=fixed_step,
    )


@pytest.mark.parametrize("lifecycle", LIFECYCLES)
def test_unipc_is_selected_without_a_fixed_step_config(lifecycle: Any) -> None:
    executor = _executor(_pipeline_config(), lifecycle)
    rng_before = torch.get_rng_state().clone()
    sampler = executor.sampler
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert type(sampler) is UniPCSampler
    assert sampler.cfg.num_train_timesteps == 1000
    assert sampler.cfg.shift == 2.5 and isinstance(sampler.cfg.shift, float)
    assert sampler.cfg.use_dynamic_shifting is True
    assert sampler.tensor_kwargs == {"device": torch.device("cpu"), "dtype": torch.float32}
    assert sampler.tensor_kwargs is executor.pipeline.tensor_kwargs
    # Lazy and cached: repeated access returns the same solver object.
    assert executor.sampler is sampler


@pytest.mark.parametrize("scheduler_type", ["unipc", "edm"])
def test_fixed_step_is_an_explicit_choice_independent_of_the_default_scheduler(scheduler_type: str) -> None:
    config = _pipeline_config(
        scheduler_type,
        FixedStepSamplerConfig(t_list=list(SUPER_4STEP_T_LIST), sample_type="sde"),
        num_train_timesteps=1000,
    )
    executor = _executor(config, InferenceExecutionConfig())
    rng_before = torch.get_rng_state().clone()
    sampler = executor.fixed_step_sampler
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert type(sampler) is FixedStepSampler
    # The solver appends the terminal 0.0 itself; the config list is not mutated.
    assert sampler.t_list == SUPER_4STEP_T_LIST + [0.0]
    assert config.fixed_step_sampler_config.t_list == SUPER_4STEP_T_LIST
    assert sampler.sample_type == "sde"
    assert sampler.num_train_timesteps == 1000.0 and isinstance(sampler.num_train_timesteps, float)
    assert executor.fixed_step_sampler is sampler
    assert type(executor.sampler) is (UniPCSampler if scheduler_type == "unipc" else EDMSampler)
    assert executor.sampler is not sampler


@pytest.mark.parametrize(
    "lifecycle",
    [
        pytest.param(SimpleNamespace(enable_inference_mode=False), id="training"),
        pytest.param(SimpleNamespace(), id="no-field"),
    ],
)
def test_training_lifecycle_shares_the_source_default_and_explicit_fixed_solver(lifecycle: Any) -> None:
    config = _pipeline_config(fixed_step=FixedStepSamplerConfig(t_list=list(SUPER_4STEP_T_LIST), sample_type="sde"))
    executor = _executor(config, lifecycle)
    assert type(executor.sampler) is UniPCSampler
    assert type(executor.fixed_step_sampler) is FixedStepSampler
    assert executor.sampler is not executor.fixed_step_sampler
    edm = _executor(_pipeline_config("edm", config.fixed_step_sampler_config), lifecycle)
    assert type(edm.sampler) is EDMSampler
    assert type(edm.fixed_step_sampler) is FixedStepSampler


def test_fixed_step_solver_reads_the_shared_timestep_count() -> None:
    config = _pipeline_config(fixed_step=FixedStepSamplerConfig(t_list=[0.8, 0.4]), num_train_timesteps=2048)
    sampler = _executor(config, InferenceExecutionConfig()).fixed_step_sampler
    assert isinstance(sampler, FixedStepSampler)
    assert sampler.num_train_timesteps == 2048.0
    assert sampler.t_list == [0.8, 0.4, 0.0]


@pytest.mark.parametrize("scheduler_type", ["ddim"])
def test_unsupported_default_scheduler_keeps_the_source_assertion(scheduler_type: str) -> None:
    executor = _executor(_pipeline_config(scheduler_type), InferenceExecutionConfig())
    with pytest.raises(AssertionError):
        executor.sampler
    # A failed selection caches nothing; the next access evaluates the config again.
    assert not hasattr(executor, "_sampler")


def test_pipeline_config_without_the_fixed_step_field_defaults_to_unipc() -> None:
    config = SimpleNamespace(rectified_flow_inference_config=RectifiedFlowInferenceConfig())
    assert type(_executor(config, InferenceExecutionConfig()).sampler) is UniPCSampler


def test_unsupported_fixed_step_sample_type_is_rejected_by_the_solver() -> None:
    config = _pipeline_config(fixed_step=FixedStepSamplerConfig(t_list=[0.5], sample_type="ode"))
    with pytest.raises(AssertionError, match="sample_type='sde'"):
        _executor(config, InferenceExecutionConfig()).fixed_step_sampler

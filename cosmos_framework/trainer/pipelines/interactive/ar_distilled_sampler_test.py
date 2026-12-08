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

"""Exercise AR sampler selection through the real inherited sampler setup."""

from types import SimpleNamespace

import attrs
import pytest
import torch

from cosmos_framework.generation.diffusion.solvers.fixed_step import FixedStepSampler
from cosmos_framework.trainer.pipelines.interactive.config import OmniMoTCausalModelConfig
from cosmos_framework.trainer.pipelines.interactive.executor import InteractiveMoTExecutor
from cosmos_framework.trainer.pipelines.interactive.pipeline import InteractiveMoTPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def initialized_model(override: str | None) -> InteractiveMoTExecutor:
    """Build real schedulers without allocating an unrelated transformer."""
    model = object.__new__(InteractiveMoTExecutor)
    model.pipeline = object.__new__(InteractiveMoTPipeline)
    torch.nn.Module.__init__(model.pipeline)
    model.config = model.pipeline.config = SimpleNamespace(
        ar_distilled_sample_type=override,
        fixed_step_sampler_config=SimpleNamespace(t_list=[1.0, 0.5, 0.25], sample_type="sde"),
        rectified_flow_training_config=SimpleNamespace(shift=5, train_time_weight="uniform"),
        rectified_flow_inference_config=SimpleNamespace(
            scheduler_type="unipc", num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False
        ),
        vision_gen=False,
        action_gen=False,
        sound_gen=False,
    )
    model.pipeline.tensor_kwargs = {"device": "cpu", "dtype": torch.float32}
    model.set_up_scheduler_and_sampler()
    return model


def linear_velocity(x: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:  # x: [B,N], timestep: [B,1]
    del timestep
    return x  # [B,N]


@pytest.mark.parametrize("override", [None, "sde", "ode"])
def test_ar_override_keeps_shared_sampler_initialization_valid(override: str | None) -> None:
    model = initialized_model(override)
    assert isinstance(model.fixed_step_sampler, FixedStepSampler)
    assert model.fixed_step_sampler.sample_type == "sde"
    assert model.config.fixed_step_sampler_config.sample_type == "sde"
    assert model.config.ar_distilled_sample_type == override
    assert model._get_ar_distilled_timestep_schedule() == [1.0, 0.5, 0.25, 0.0]


@pytest.mark.parametrize("seed", [0, 7])
def test_ar_ode_override_reaches_euler_path_after_real_setup(seed: int) -> None:
    model = initialized_model("ode")
    initial = torch.tensor([[2.0, -1.0, 0.25]])  # [1,3]
    output = model._run_distilled_ar_sampler(  # [1,3]
        linear_velocity, initial, seed=seed, frame_idx=13, num_frames=451
    )
    # For v(x)=x, Euler over 1 -> .5 -> .25 -> 0 multiplies by .5*.75*.75.
    expected = initial * 0.28125  # [1,3]
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_default_and_explicit_sde_preserve_identical_ar_values() -> None:
    initial = torch.tensor([[2.0, -1.0, 0.25]])  # [1,3]
    default = initialized_model(None)
    explicit = initialized_model("sde")
    unchanged = default._run_distilled_ar_sampler(  # [1,3]
        linear_velocity, initial, seed=0, frame_idx=13, num_frames=451
    )
    selected = explicit._run_distilled_ar_sampler(  # [1,3]
        linear_velocity, initial, seed=0, frame_idx=13, num_frames=451
    )
    another_seed = default._run_distilled_ar_sampler(  # [1,3]
        linear_velocity, initial, seed=7, frame_idx=13, num_frames=451
    )
    torch.testing.assert_close(unchanged, selected, rtol=0, atol=0)
    assert not torch.equal(unchanged, another_seed)


@pytest.mark.parametrize("invalid", ["", "unipc", "ODE"])
def test_invalid_ar_sampler_rejected_even_for_one_step(invalid: str) -> None:
    model = initialized_model(invalid)
    model.config.fixed_step_sampler_config.t_list = [1.0]
    initial = torch.ones(1, 3)  # [1,3]
    with pytest.raises(ValueError, match="Unsupported distilled sample_type"):
        model._run_distilled_ar_sampler(linear_velocity, initial, seed=0, frame_idx=0)  # [1,3]


@pytest.mark.parametrize("override", [None, "sde", "ode"])
def test_config_accepts_only_supported_optional_ar_modes(override: str | None) -> None:
    field = attrs.fields(OmniMoTCausalModelConfig).ar_distilled_sample_type
    assert field.default is None
    assert field.validator is not None
    field.validator(None, field, override)
    with pytest.raises(ValueError):
        field.validator(None, field, "unipc")

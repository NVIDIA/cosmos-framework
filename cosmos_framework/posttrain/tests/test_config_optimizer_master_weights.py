# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""L0 tests for `OptimizerConfig.checkpoint_master_weights`, the opt-in exact FusedAdam resume.

The switch only means something for the optimizer that keeps fp32 master weights, and only the LLM
trainer restores them; everywhere else it is refused when the config is built, not ignored. The
mechanism itself is covered on real GPUs by `test_roles_trainer_master_weights.py`.
"""

from __future__ import annotations

import pytest

from cosmos_framework.posttrain.config.rl import DPOConfig, GRPOConfig, NFTConfig, OptimizerConfig


@pytest.mark.L0
@pytest.mark.CPU
def test_switch_defaults_off_and_is_accepted_for_fusedadam() -> None:
    assert OptimizerConfig().checkpoint_master_weights is False
    assert OptimizerConfig(name="fusedadam").checkpoint_master_weights is False
    assert OptimizerConfig(name="fusedadam", checkpoint_master_weights=True).checkpoint_master_weights is True
    assert GRPOConfig(optimizer=OptimizerConfig(name="fusedadam", checkpoint_master_weights=True))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("name", ["adamw", "muon", "i4_fusedadam"])
def test_switch_is_refused_for_optimizers_without_fp32_masters(name: str) -> None:
    with pytest.raises(ValueError, match=rf"checkpoint_master_weights applies only to name='fusedadam'.*{name}"):
        OptimizerConfig(name=name, checkpoint_master_weights=True)


@pytest.mark.L0
@pytest.mark.CPU
def test_switch_must_be_a_bool() -> None:
    with pytest.raises(TypeError, match="checkpoint_master_weights must be a bool"):
        OptimizerConfig(name="fusedadam", checkpoint_master_weights="true")  # type: ignore[arg-type]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("config_class", [DPOConfig, NFTConfig])
def test_diffusion_trainer_configs_refuse_the_switch(config_class: type) -> None:
    with pytest.raises(ValueError, match="checkpoint_master_weights is not supported by the diffusion trainer"):
        config_class(optimizer=OptimizerConfig(name="fusedadam", checkpoint_master_weights=True))

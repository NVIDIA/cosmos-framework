# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""An optimizer that cannot train the parameter storage is refused before training: torch adamw on bfloat16
storage (most updates round away) and fusedadam without Transformer Engine. The controller judges the configuration
of every trained role; a GRPO or PPO worker judges the parameters it built."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.posttrain.config.build import refuse_rounding_or_unavailable_optimizer_for_parameters
from cosmos_framework.posttrain.config.rl import GRPOConfig, OptimizerConfig

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Net(torch.nn.Module):
    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.body = torch.nn.Linear(2, 2, dtype=dtype)
        self.head = torch.nn.Linear(2, 1, dtype=torch.float32)


def _no_te(monkeypatch: pytest.MonkeyPatch) -> None:
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: None if name == "transformer_engine" else find_spec(name)
    )


def test_the_parameter_form_judges_what_the_optimizer_trains(monkeypatch: pytest.MonkeyPatch) -> None:
    adamw = OptimizerConfig(name="adamw")
    refuse_rounding_or_unavailable_optimizer_for_parameters(_Net(torch.float32), adamw, "policy")
    with pytest.raises(ValueError, match=r"bfloat16\+float32 on the critic role's trained parameters"):
        refuse_rounding_or_unavailable_optimizer_for_parameters(_Net(torch.bfloat16), adamw, "critic")
    # Only the trained parameters count: frozen ones, or those outside train_keys, are not the optimizer's.
    frozen = _Net(torch.bfloat16)
    frozen.body.requires_grad_(False)
    refuse_rounding_or_unavailable_optimizer_for_parameters(frozen, adamw, "policy")
    keyed = OptimizerConfig(name="adamw", train_keys=["head"])
    refuse_rounding_or_unavailable_optimizer_for_parameters(_Net(torch.bfloat16), keyed, "policy")
    # A model's training body is its ``net`` when it has one.
    refuse_rounding_or_unavailable_optimizer_for_parameters(SimpleNamespace(net=_Net(torch.float32)), adamw, "policy")
    # fusedadam keeps fp32 masters for bfloat16 storage, but only where Transformer Engine imports (the deprecated
    # explicit apex route asks for apex instead).
    fused = OptimizerConfig(name="fusedadam")
    _no_te(monkeypatch)
    with pytest.raises(ValueError, match="requires Transformer Engine"):
        refuse_rounding_or_unavailable_optimizer_for_parameters(_Net(torch.bfloat16), fused, "policy")
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "apex" else find_spec(name))
    with pytest.raises(ValueError, match="impl='apex'\\) requires apex"):
        refuse_rounding_or_unavailable_optimizer_for_parameters(
            _Net(torch.bfloat16), OptimizerConfig(name="fusedadam", impl="apex"), "policy"
        )


def test_the_grpo_controller_refuses_rounding_storage_before_any_model() -> None:
    from cosmos_framework.posttrain.config.model import HFModelConfig
    from cosmos_framework.posttrain.config.rl import RolloutConfig
    from cosmos_framework.posttrain.entrypoints import grpo

    config = SimpleNamespace(model_backend="hf", model_hf=HFModelConfig(), rollout=RolloutConfig())
    with pytest.raises(ValueError, match="OptimizerConfig\\(name='adamw'\\) with parameter storage in bfloat16"):
        grpo._validate_online_backend(config, GRPOConfig())


def test_ppo_preflight_judges_the_policy_and_the_hf_critic(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.config.config_ppo import (
        PosttrainPPOConfig,
        refuse_rounding_or_unavailable_ppo_optimizers,
    )

    config = PosttrainPPOConfig(model=None, optimizer=None, scheduler=None, dataloader_train=None, dataloader_val=None)
    with pytest.raises(ValueError, match="parameter storage in bfloat16 on the HF seat"):
        refuse_rounding_or_unavailable_ppo_optimizers(config, config.rl)
    # fp32 storage covers both roles: the critic resolves its precision from the same rl split.
    config.rl.master_dtype = "float32"
    refuse_rounding_or_unavailable_ppo_optimizers(config, config.rl)
    config.rl.critic_optimizer = OptimizerConfig(name="fusedadam")
    _no_te(monkeypatch)
    with pytest.raises(ValueError, match="requires Transformer Engine"):
        refuse_rounding_or_unavailable_ppo_optimizers(config, config.rl)


def test_the_native_ppo_recipe_changes_only_its_optimizer_class() -> None:
    from cosmos_framework.posttrain.config.config_ppo import make_config as root
    from cosmos_framework.posttrain.configs import ppo_qwen3vl30b_a3b

    recipe, base = ppo_qwen3vl30b_a3b.make_config(), root()
    assert (recipe.rl.optimizer.name, recipe.rl.critic_optimizer.name) == ("fusedadam", "fusedadam")
    for name in ("optimizer", "critic_optimizer"):
        changed, default = vars(getattr(recipe.rl, name)), vars(getattr(base.rl, name))
        assert {key: value for key, value in changed.items() if key != "name"} == {
            key: value for key, value in default.items() if key != "name"
        }

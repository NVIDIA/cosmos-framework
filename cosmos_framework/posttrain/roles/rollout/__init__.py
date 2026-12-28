# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""roles.rollout — rollout variants. `local` (reference) + `hf` +
`vllm` (real inference engine, #6); SGLang / TRT-LLM drop in as further siblings.

Concrete role exports resolve lazily so importing standalone serving modules does not
load Torch, training packers, or model implementations.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cosmos_framework.posttrain.roles.rollout.agent import AgentRolloutRole
    from cosmos_framework.posttrain.roles.rollout.base import GenerationRollout, Rollout, ShardSpec
    from cosmos_framework.posttrain.roles.rollout.hf import HFRollout
    from cosmos_framework.posttrain.roles.rollout.local import LocalRollout
    from cosmos_framework.posttrain.roles.rollout.ppo import PPOVLLMRollout
    from cosmos_framework.posttrain.roles.rollout.validation import ValidationRolloutContext
    from cosmos_framework.posttrain.roles.rollout.vllm import VLLMRollout
    from cosmos_framework.posttrain.roles.rollout.wfm import WFMOnlineRollout

__all__ = [
    "GenerationRollout",
    "Rollout",
    "AgentRolloutRole",
    "ShardSpec",
    "ValidationRolloutContext",
    "LocalRollout",
    "HFRollout",
    "VLLMRollout",
    "PPOVLLMRollout",
    "WFMOnlineRollout",
]


_MODULES = {
    "GenerationRollout": "base",
    "Rollout": "base",
    "AgentRolloutRole": "agent",
    "ShardSpec": "base",
    "ValidationRolloutContext": "validation",
    "LocalRollout": "local",
    "HFRollout": "hf",
    "VLLMRollout": "vllm",
    "PPOVLLMRollout": "ppo",
    "WFMOnlineRollout": "wfm",
}


def __getattr__(name: str) -> object:
    # Keep concrete roles lazy: serving/control imports must not initialize a training runtime.
    if name in _MODULES:
        module = importlib.import_module(f"{__name__}.{_MODULES[name]}")
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

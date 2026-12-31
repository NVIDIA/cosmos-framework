# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Register ``Qwen3DSparkConvModel`` drafts with a process's vLLM 0.30.0.

vLLM 0.30.0 decides what a ``method=dspark`` draft is from its architecture name
(``SpeculativeConfig.__post_init__``): a draft that does not name ``Qwen3DSparkModel`` (or the Omni, Gemma4 or K3
variants) is taken for a DeepSeek-V4 draft inside the target checkpoint, and its config is rewritten to that model
type. vLLM passes every draft config through ``SpeculativeConfig.hf_config_override`` first, so that is where a
``Qwen3DSparkConvModel`` draft also gets the stock name: vLLM then treats it as the Qwen3 DSpark draft it extends,
and the model registry still builds this package's class, which the config names first.

Imports no model or worker module: it runs in the API server as well as in every engine worker.
"""

from __future__ import annotations

import importlib.metadata
from typing import Any

from cosmos_framework.posttrain.roles.rollout.serving.dspark_conv import ARCHITECTURE, STOCK_ARCHITECTURE, VLLM_VERSION

# Where `install` keeps vLLM's own override on ``SpeculativeConfig``.
_STOCK_OVERRIDE = "_posttrain_stock_hf_config_override"


def draft_config_override(hf_config: Any) -> Any:
    """vLLM's own draft-config override, then the stock DSpark architecture name after this draft's own.

    Module-level, so the draft ``ModelConfig`` that holds it stays picklable for spawned engine processes. In a
    process where `install` has not run, vLLM's override is still the class's own.
    """
    from vllm.config.speculative import SpeculativeConfig

    stock = getattr(SpeculativeConfig, _STOCK_OVERRIDE, None) or SpeculativeConfig.hf_config_override
    hf_config = stock(hf_config)
    architectures = list(getattr(hf_config, "architectures", None) or ())
    if ARCHITECTURE in architectures and STOCK_ARCHITECTURE not in architectures:
        hf_config.architectures = [*architectures, STOCK_ARCHITECTURE]
    return hf_config


def install() -> None:
    """Register the draft class and the config override once; does nothing on a vLLM other than 0.30.0.

    A later vLLM declares a draft's speculator on its model class and is served by the drafter package's own
    plugin (`cosmos_specdec_vllm`), so this package stays out of its way.
    """
    if importlib.metadata.version("vllm") != VLLM_VERSION:
        return
    from vllm import ModelRegistry
    from vllm.config.speculative import SpeculativeConfig

    if ARCHITECTURE not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(ARCHITECTURE, f"{__package__}.model:Qwen3DSparkConvForCausalLM")
    if getattr(SpeculativeConfig, _STOCK_OVERRIDE, None) is None:
        setattr(SpeculativeConfig, _STOCK_OVERRIDE, SpeculativeConfig.hf_config_override)
        SpeculativeConfig.hf_config_override = staticmethod(draft_config_override)

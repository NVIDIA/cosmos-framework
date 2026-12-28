# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Route a vLLM 0.30.0 V2 worker's DSpark speculator to the suffix-first speculator.

Called from the worker extension module, which vLLM imports in every worker process before the model
runner is built. The model runner binds ``init_speculator`` at import, so the module global is replaced,
and its constructor is wrapped to hand the request state to the speculator. Both depend on vLLM 0.30.0
internals; any other version is refused.
"""

from __future__ import annotations

import functools
import importlib.metadata
from typing import Any

VLLM_VERSION = "0.30.0"
_INSTALLED = "_posttrain_suffix_first_installed"


def install() -> None:
    """Patch this process's vLLM V2 model runner once; raises for an unqualified vLLM version."""
    version = importlib.metadata.version("vllm")
    if version != VLLM_VERSION:
        raise RuntimeError(f"suffix-first speculation requires vllm=={VLLM_VERSION}, found {version}")
    from vllm.v1.worker.gpu import model_runner

    if getattr(model_runner, _INSTALLED, False):
        return
    from cosmos_framework.posttrain.roles.rollout.serving.suffix_first import speculator

    def init_speculator(vllm_config: Any, device: Any) -> Any:
        method = vllm_config.speculative_config.method
        if method != "dspark":
            raise RuntimeError(f"suffix-first speculation requires speculative method dspark, got {method!r}")
        return speculator.SuffixFirstDSparkSpeculator(vllm_config, device)

    runner_class = model_runner.GPUModelRunner
    original_init = runner_class.__init__

    @functools.wraps(original_init)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        speculator.attach(self)

    model_runner.init_speculator = init_speculator
    runner_class.__init__ = __init__
    setattr(model_runner, _INSTALLED, True)

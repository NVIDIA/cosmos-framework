# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Generator processes, which receive the resolved config through their environment."""

import json
import os
import sys
from dataclasses import replace
from typing import Self

from ..configs.generator import GeneratorConfig
from .command import Command

CONFIG_ENV = "COSMOS3_GENERATOR_CONFIG"
# Passed separately so that it can be left out of launch-plan logs.
API_KEY_ENV = "COSMOS3_PROMPT_UPSAMPLING_API_KEY"


class GeneratorCommand(Command):
    RUNTIME = "cosmos3_serving.generator.runtime"
    API = "cosmos3_serving.generator.api"

    @classmethod
    def from_config(cls, config: GeneratorConfig, module: str = RUNTIME) -> Self:
        """``python -m module``: the Triton runtime by default, or ``API``, or another HTTP API."""
        payload = config.model_dump_json(exclude={"prompt_upsampling": {"api_key"}})
        api_key = config.prompt_upsampling.api_key.get_secret_value()
        return cls(
            executable=[sys.executable, "-m", module],
            environment={
                CONFIG_ENV: payload,
                API_KEY_ENV: api_key,
                # vLLM-Omni's default Quack FP8 GEMMs on Blackwell make CUDA graph
                # capture slow enough to miss the startup deadline.
                "VLLM_OMNI_USE_QUACK_FP8": os.environ.get("VLLM_OMNI_USE_QUACK_FP8", "0"),
                # vLLM-Omni caps each diffusion request at 600 s by default; multiview
                # requests take longer. Match the runtime's own 30 h request timeout.
                "VLLM_OMNI_DLO_DP_WAVE_TIMEOUT": os.environ.get("VLLM_OMNI_DLO_DP_WAVE_TIMEOUT", "108000"),
            },
            terminate_timeout_secs=30,
        )

    def __repr__(self) -> str:
        return Command.__repr__(
            replace(self, environment={**self.environment, CONFIG_ENV: "<resolved config>", API_KEY_ENV: "<redacted>"})
        )


def load_config() -> GeneratorConfig:
    """The config resolved by ``GeneratorCommand``'s parent; init values beat every source."""
    values = json.loads(os.environ[CONFIG_ENV])
    values["prompt_upsampling"]["api_key"] = os.environ.get(API_KEY_ENV, "")
    # Already resolved and complete, so it is not resolved again and no default probes the host.
    return GeneratorConfig(**values)

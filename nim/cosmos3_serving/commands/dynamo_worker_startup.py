# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import sys
from copy import deepcopy
from typing import Any, Self

from ..configs import ReasonerConfig
from ..plugins import vllm_plugins
from .command import Command
from .vllm_startup import build_engine_args

# Dynamo messages carry media payloads, which exceed Dynamo's default limit.
DYNAMO_ENVIRONMENT = {"DYN_TCP_MAX_MESSAGE_SIZE": "67108864"}

# Engine settings that are not always engine arguments, or that Dynamo spells differently.
_ENGINE_SETTINGS = frozenset(
    {
        "attention_backend",
        "limit_mm_per_prompt",
        "mm_processor_cache_gb",
        "num_speculative_tokens",
        "spec_method",
        "spec_model",
    }
)

# Consumed by the embedded API rather than Dynamo's EngineArgs.
_OMIT_FROM_DYNAMO_CLI = frozenset(
    {
        "chat_template_content_format",
        "enable_auto_tool_choice",
        "enable_log_requests",
        "stream_interval",
        "tool_call_parser",
        "trust_request_chat_template",
        "trust_request_mm_kwargs",
    }
)


class DynamoWorkerStartupCommand(Command):
    """The Dynamo vLLM worker, or the streaming worker when streaming is enabled."""

    @classmethod
    def from_config(cls, config: ReasonerConfig) -> Self:
        module = (
            "cosmos3_serving.streaming.dynamo.worker"
            if config.streaming.enabled
            else "dynamo.vllm"
        )
        return cls(
            executable=[sys.executable, "-m", module],
            arguments=build_dynamo_worker_args(config),
            environment={
                **DYNAMO_ENVIRONMENT,
                **config.streaming.environment(),
                **config.multimodal.environment(),
                # Dynamo serves its own API, so `vllm serve` endpoint plugins don't apply.
                "VLLM_PLUGINS": vllm_plugins(streaming=False),
            },
        )


def build_dynamo_worker_args(config: ReasonerConfig) -> dict[str, Any]:
    """Add Dynamo's own arguments to the engine arguments, which they cannot override."""
    engine_args = build_engine_args(config)
    dynamo_args = {
        name.replace("-", "_"): value for name, value in config.dynamo.arguments.items()
    }
    if overridden := sorted((engine_args.keys() | _ENGINE_SETTINGS) & dynamo_args.keys()):
        raise ValueError(
            f"Dynamo arguments cannot override Reasoner engine settings: {overridden}"
        )
    # Dynamo publishes its parser in the model card for the Rust frontend;
    # the embedded-vLLM API's tool_call_parser flag is not consumed there.
    arguments = {
        "dyn_tool_call_parser": engine_args["tool_call_parser"],
        "discovery_backend": config.dynamo.discovery_backend,
        **engine_args,
        **deepcopy(dynamo_args),
    }
    return {
        name: value
        for name, value in arguments.items()
        if name not in _OMIT_FROM_DYNAMO_CLI
    }

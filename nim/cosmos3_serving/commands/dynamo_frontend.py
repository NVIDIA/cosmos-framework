# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import sys
from typing import Self

from ..configs import ReasonerConfig
from .command import Command
from .dynamo_worker_startup import DYNAMO_ENVIRONMENT


class DynamoFrontendCommand(Command):
    """The Dynamo routing frontend, serving clients directly or behind a proxy."""

    @classmethod
    def from_config(cls, config: ReasonerConfig, *, host: str, port: int) -> Self:
        module = (
            "cosmos3_serving.streaming.dynamo.frontend"
            if config.streaming.enabled
            else "dynamo.frontend"
        )
        # Clients do not name a worker, so the frontend must select one itself.
        # Dynamo's direct mode is reserved for an upstream scheduler such as
        # GAIE/EPP that supplies an explicit worker ID.
        arguments = {
            "http-host": host,
            "http-port": str(port),
            "discovery-backend": config.dynamo.discovery_backend,
            "dyn-chat-processor": "dynamo",
            "router-mode": "round-robin",
        }
        if config.dynamo.streaming_endpoint is not None:
            arguments["streaming-endpoint"] = config.dynamo.streaming_endpoint
        return cls(
            executable=[sys.executable, "-m", module],
            arguments=arguments,
            environment=dict(DYNAMO_ENVIRONMENT),
        )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""vLLM plugins for Cosmos3 engines, and which installed plugins each engine loads."""

import os
from importlib.metadata import entry_points

from .streaming import StreamingEndpointPlugin


def vllm_plugins(*, streaming: bool, endpoint: str | None = None) -> str:
    """VLLM_PLUGINS for a Reasoner engine: every plugin vLLM would load except vLLM-Omni's.

    vLLM-Omni serves only the Generator, but its plugin patches every vLLM process
    (e.g. Quack FP8 GEMMs on Blackwell). An explicit VLLM_PLUGINS is kept as is.
    """
    configured = os.environ.get("VLLM_PLUGINS")
    if configured is not None:
        names = configured.split(",")
    else:
        names = [
            ep.name for ep in entry_points()
            if ep.group.startswith("vllm.")
            and ep.group != "vllm.endpoint_plugins"
            and not ep.value.startswith("vllm_omni.")
        ]
    if endpoint and endpoint not in names:
        names.append(endpoint)
    if streaming:
        names.append(StreamingEndpointPlugin.name)
    return ",".join(filter(None, names))

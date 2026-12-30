# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A vLLM parser plugin file (``--tool-parser-plugin`` / ``--reasoning-parser-plugin`` format) for model family
tests: it registers vLLM's own Qwen3 parsers under names vLLM does not ship."""

from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers import ToolParserManager

ToolParserManager.register_module("posttrain-plugin-hermes", module=ToolParserManager.get_tool_parser("hermes"))
ReasoningParserManager.register_module(
    "posttrain-plugin-qwen3", module=ReasoningParserManager.get_reasoning_parser("qwen3")
)

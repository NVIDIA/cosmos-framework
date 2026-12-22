# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Model families of the tests, registered by them (``FAMILIES``) as a family added to this tree is."""

from pathlib import Path

from cosmos_framework.posttrain.roles.rollout.serving.families import Qwen3

PLUGIN = str(Path(__file__).with_name("parser_plugin.py"))


class PluginQwen3(Qwen3):
    """Qwen3 through parser names only the plugin file ``parser_plugin.py`` registers."""

    tool_parser = "posttrain-plugin-hermes"
    reasoning_parser = "posttrain-plugin-qwen3"
    tool_parser_plugin = PLUGIN
    reasoning_parser_plugin = PLUGIN


class OfficialTemplateQwen3(Qwen3):
    """Qwen3 on the model's own chat template, which drops thinking before the last user query."""

    chat_template = None

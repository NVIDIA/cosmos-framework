# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Resolve template overrides consistently in training and offline packing."""

import json
from pathlib import Path



def supports_reasoning_effort(template: object) -> bool:
    """Only presets that declare this opt-in receive per-conversation effort from Lance."""
    return isinstance(template, str) and "{#- cosmos: reasoning_effort -#}" in template


def resolve_chat_template_path(path: str) -> Path:
    """Relative overrides use the repository root, independently of the working directory."""
    template = Path(path)
    return template if template.is_absolute() else Path(__file__).resolve().parents[3] / template


def validate_chat_template_model(model_name: str) -> None:
    """Explicit template overrides apply to models with the Qwen3 tokenizer."""
    model_path = Path(model_name)
    if model_path.name.lower().startswith("qwen3"):
        return
    config_path = model_path / "config.json"
    if config_path.is_file():
        model_type = str(json.loads(config_path.read_text()).get("model_type", "")).lower()
        if model_type.startswith("qwen3"):
            return


    raise ValueError("chat_template override supports Qwen3 models only")


def infer_tool_call_parser(template: str) -> str | None:
    """Match the tool-call wire format; ordinary ChatML/thinking tags do not select a parser."""
    if "<function=" in template:
        return "qwen3_coder"
    if "<tool_call>" in template:
        return "hermes"
    return None

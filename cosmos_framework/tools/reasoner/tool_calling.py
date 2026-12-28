# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Select serving flags from the exported tool-use template, after checkpoint conversion."""

import argparse
import json
from pathlib import Path

from cosmos_framework.data.reasoner.chat_template import infer_tool_call_parser

TOOL_CALL_PARSERS: tuple[str, ...] = ("auto", "none", "hermes", "qwen3_coder")


def _template_text(value: object) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        value = {
            item["name"]: item["template"]
            for item in value
            if isinstance(item, dict) and isinstance(item.get("name"), str) and isinstance(item.get("template"), str)
        }
    if isinstance(value, dict):
        selected = value.get("tool_use", value.get("default"))
        if isinstance(selected, str):
            return selected
    raise ValueError("Exported chat_template must be text or contain a tool_use/default template")


def read_tool_chat_template(model_dir: Path) -> str | None:
    """Prefer the exported standalone template, as the converter and HF tokenizer do."""
    standalone = model_dir / "chat_template.jinja"
    if standalone.is_file():
        return standalone.read_text()
    for name in ("tokenizer_config.json", "chat_template.json", "processor_config.json"):
        path = model_dir / name
        if path.is_file():
            template = _template_text(json.loads(path.read_text()).get("chat_template"))
            if template is not None:
                return template
    return None


def select_tool_call_parser(template: str | None, parser: str = "auto") -> str | None:
    """Keep JSON checkpoints on Hermes and reject an explicit parser/template mismatch."""
    if parser not in TOOL_CALL_PARSERS:
        raise ValueError(f"Unsupported tool-call parser: {parser}")
    if parser == "none":
        return None
    inferred = infer_tool_call_parser(template) if template is not None else None
    if parser != "auto" and inferred is not None and parser != inferred:
        raise ValueError(f"Exported template requires tool_call_parser={inferred}, got {parser}")
    return inferred if parser == "auto" else parser


def serving_tool_call_args(model_dir: Path, parser: str = "auto") -> list[str]:
    selected = select_tool_call_parser(read_tool_chat_template(model_dir), parser)
    return ["--enable-auto-tool-choice", "--tool-call-parser", selected] if selected is not None else []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--parser", choices=TOOL_CALL_PARSERS, default="auto")
    args = parser.parse_args()
    # Every output word is a fixed flag or an allowlisted parser, safe for serve-line word splitting.
    print(" ".join(serving_tool_call_args(args.model, args.parser)))


if __name__ == "__main__":
    main()

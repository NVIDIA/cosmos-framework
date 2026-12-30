# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
import subprocess
import sys
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from cosmos_framework.tools.reasoner.tool_calling import (
    read_tool_chat_template,
    serving_tool_call_args,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
_ROOT = Path(__file__).resolve().parents[3]
_TEMPLATES = _ROOT / "cosmos_framework/data/reasoner/processors/qwen3vl_presets/chat_templates"


_BUNDLED_VARIANTS = ("with_empty_thinking", "no_empty_thinking")
_XML_VARIANTS = (
    "standalone",
)


def _xml_template(variant: str) -> str:
    # Exercise the format of an external checkpoint independently of the bundled JSON templates.
    return """{%- for message in messages %}
{%- for content in message.content %}
{%- if content.type == 'image' %}<image>
{%- elif content.type == 'video' or 'video' in content %}<video>
{%- endif %}
{%- endfor %}
{%- for call in message.tool_calls %}
<function={{ call.function.name }}>
{%- for key, value in call.function.arguments.items() %}
<parameter={{ key }}>
{{ value }}
</parameter>
{%- endfor %}
</function>
{%- endfor %}
{%- endfor %}"""


@pytest.mark.parametrize("variant", _XML_VARIANTS)
def test_audio_packaging_preserves_xml_tool_format(tmp_path: Path, variant: str) -> None:
    from transformers.utils.chat_template_utils import _compile_jinja_template

    from cosmos_framework.tools.reasoner.audio_code_export import package_audio_code

    original = _xml_template(variant)
    (tmp_path / "config.json").write_text(json.dumps({"cosmos_audio": {}}))
    (tmp_path / "processor_config.json").write_text(json.dumps({"chat_template": original}))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": original}))
    (tmp_path / "chat_template.jinja").write_text(original)
    package_audio_code(tmp_path)
    packaged = read_tool_chat_template(tmp_path)
    assert packaged is not None
    assert (tmp_path / "chat_template.vlm.jinja").read_text() == original
    assert json.loads((tmp_path / "processor_config.json").read_text())["chat_template"] == packaged
    assert serving_tool_call_args(tmp_path)[-1] == "qwen3_coder"
    rendered = _compile_jinja_template(packaged).render(
        messages=[
            {"role": "user", "content": [{"type": "audio", "audio": "waveform"}]},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "python", "arguments": {"code": 'print("x")\n'}}}],
            },
        ],
        tools=[],
        add_generation_prompt=False,
    )
    assert "<audio_start><audio_pad><audio_end>" in rendered
    assert '<parameter=code>\nprint("x")\n\n</parameter>' in rendered


@pytest.mark.parametrize(
    ("variant", "xml"),
    [(variant, False) for variant in _BUNDLED_VARIANTS] + [(variant, True) for variant in _XML_VARIANTS],
)
def test_exported_template_selects_its_parser(tmp_path: Path, variant: str, xml: bool) -> None:
    template = _xml_template(variant) if xml else (_TEMPLATES / f"qwen3_vl_{variant}.jinja").read_text()
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
    wanted = "qwen3_coder" if xml else "hermes"
    assert serving_tool_call_args(tmp_path) == ["--enable-auto-tool-choice", "--tool-call-parser", wanted]
    assert serving_tool_call_args(tmp_path, wanted)[-1] == wanted
    assert serving_tool_call_args(tmp_path, "none") == []
    with pytest.raises(ValueError, match="Exported template requires"):
        serving_tool_call_args(tmp_path, "hermes" if xml else "qwen3_coder")


@pytest.mark.parametrize("asset", ["chat_template.jinja", "chat_template.json", "processor_config.json"])
def test_parser_falls_back_to_saved_template_assets(tmp_path: Path, asset: str) -> None:
    template = "<function=write_file>"
    (tmp_path / asset).write_text(template if asset.endswith("jinja") else json.dumps({"chat_template": template}))
    assert read_tool_chat_template(tmp_path) == template
    assert serving_tool_call_args(tmp_path)[-1] == "qwen3_coder"


@pytest.mark.parametrize("named", [False, True])
def test_tokenizer_tool_use_template_is_used_without_external_files(tmp_path: Path, named: bool) -> None:
    templates = {"default": "plain chat", "tool_use": "<function=write_file>"}
    stored = [{"name": name, "template": text} for name, text in templates.items()] if named else templates
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": stored}))
    assert serving_tool_call_args(tmp_path)[-1] == "qwen3_coder"


def test_no_tools_template_does_not_enable_tool_calling(tmp_path: Path) -> None:
    (tmp_path / "chat_template.jinja").write_text("<|im_start|>assistant\n<think>")
    assert serving_tool_call_args(tmp_path) == []


def test_parser_cli_rejects_mismatch_before_server_start(tmp_path: Path) -> None:
    (tmp_path / "chat_template.jinja").write_text("<function=write_file>")
    command = [
        sys.executable,
        "-m",
        "cosmos_framework.tools.reasoner.tool_calling",
        "--model",
        str(tmp_path),
    ]
    ok = subprocess.run(command, cwd=_ROOT, check=True, capture_output=True, text=True)
    assert ok.stdout.strip() == "--enable-auto-tool-choice --tool-call-parser qwen3_coder"
    bad = subprocess.run([*command, "--parser", "hermes"], cwd=_ROOT, capture_output=True, text=True)
    assert bad.returncode != 0
    assert "requires tool_call_parser=qwen3_coder" in bad.stderr


@pytest.mark.parametrize("xml", [False, True])
def test_standalone_template_precedence_matches_transformers(tmp_path: Path, xml: bool) -> None:
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")), unk_token="[UNK]"
    )
    tokenizer.save_pretrained(tmp_path)
    chosen = "<function=write_file>" if xml else "<tool_call> JSON"
    stale = "<tool_call> JSON" if xml else "<function=write_file>"
    config_path = tmp_path / "tokenizer_config.json"
    config = json.loads(config_path.read_text())
    config["chat_template"] = {"default": stale, "tool_use": stale}
    config_path.write_text(json.dumps(config))
    (tmp_path / "chat_template.jinja").write_text(chosen)
    loaded = PreTrainedTokenizerFast.from_pretrained(tmp_path, local_files_only=True)
    expected = loaded.get_chat_template(tools=[{"type": "function", "function": {"name": "write_file"}}])
    assert expected == chosen
    assert read_tool_chat_template(tmp_path) == expected
    assert serving_tool_call_args(tmp_path)[-1] == ("qwen3_coder" if xml else "hermes")

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The public repository's documented ``python -m cosmos_framework.scripts.<name>`` entry points still resolve."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from cosmos_framework import scripts as _scripts

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_PACKAGE = _scripts.__name__.rsplit(".", 1)[0]

# Documented name -> module (relative to the framework package) that implements it.
_FORWARDED = {
    "caption_from_video": "tools.data.sft.caption_from_video",
    "captions_to_sft_jsonl": "tools.data.sft.captions_to_sft_jsonl",
    "curator_to_sft_jsonl": "tools.data.sft.curator_to_sft_jsonl",
    "multiview_collage": "tools.multiview_auto.multiview_collage",
    "prepare_student_config": "tools.export.prepare_student_config",
    "upsample_prompts": "inference.services.upsample_prompts",
}


@pytest.mark.parametrize(("name", "target"), sorted(_FORWARDED.items()))
def test_documented_entry_point_forwards_to_its_implementation(name: str, target: str) -> None:
    spec = importlib.util.find_spec(f"{_PACKAGE}.scripts.{name}")
    assert spec is not None and spec.origin is not None
    forwarded = re.findall(r'run_module\(\s*"([^"]+)"', Path(spec.origin).read_text())
    assert forwarded == [f"{_PACKAGE}.{target}"]
    assert importlib.util.find_spec(forwarded[0]) is not None


def test_export_config_store_defaults_to_installed_module(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.configs.base import config
    from cosmos_framework.runtime.launch import script_init

    monkeypatch.setattr(script_init, "init_script", lambda **kwargs: None)
    from cosmos_framework.tools.export.export_config_store import Args

    default = Args.model_fields["config_file"].default
    assert config.get_config_module(default) == config.__name__


def test_config_store_exports_live_padding_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import yaml
    from omegaconf import OmegaConf

    from cosmos_framework.configs.base.defaults.callbacks import BASIC_CALLBACKS
    from cosmos_framework.configs.core.registry import locate
    from cosmos_framework.runtime.launch import script_init
    from cosmos_framework.runtime.manifests.mot import get_padding_stats

    monkeypatch.setattr(script_init, "init_script", lambda **kwargs: None)
    from cosmos_framework.tools.export.export_config_store import _save_config

    node = OmegaConf.create(BASIC_CALLBACKS, flags={"allow_objects": True})
    _save_config(node, "basic.yaml", "callbacks", "trainer.callbacks", tmp_path, "error")
    provider = yaml.safe_load((tmp_path / "callbacks/basic.yaml").read_text())["sequence_packing_padding"][
        "get_padding_stats"
    ]
    assert locate(provider["_target_"])(provider["name"]) is get_padding_stats
    assert node.sequence_packing_padding.get_padding_stats is get_padding_stats
    node.sequence_packing_padding.get_padding_stats = lambda: {}
    with pytest.raises(ValueError, match="get_padding_stats"):
        _save_config(node, "custom.yaml", "callbacks", "trainer.callbacks", tmp_path, "error")

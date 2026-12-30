# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Focused tests for Nemotron Hugging Face vision tower helpers."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from cosmos_framework.checkpoint.formats.huggingface import (
    _dtensor_shard_chunk,
    _load_bundled_vision_tower,
    load_nemotron_vision_tower_weights,
    resolve_nemotron_vision_tower_artifact,
)


def _write_bundle(root: Path, *, standalone_token_ids: bool) -> tuple[dict, dict]:
    vision_dir = root / "vision_encoder"
    vision_dir.mkdir(parents=True)
    save_file({"model.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}, vision_dir / "model.safetensors")
    top = {"image_token_id": 30, "video_token_id": 31, "vision_start_token_id": 29, "top": True}
    standalone = {"vision_config": {"hidden_size": 8}, "projector_config": {"out_hidden_size": 16}}
    if standalone_token_ids:
        standalone.update(top)
    (root / "config.json").write_text(json.dumps(top), encoding="utf-8")
    (vision_dir / "config.json").write_text(json.dumps(standalone), encoding="utf-8")
    return standalone, top


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("standalone_token_ids", [False, True])
def test_load_bundled_vision_tower_preserves_config_precedence(tmp_path: Path, standalone_token_ids: bool) -> None:
    standalone, top = _write_bundle(tmp_path, standalone_token_ids=standalone_token_ids)

    result = _load_bundled_vision_tower(str(tmp_path))

    assert result == (
        str(tmp_path / "vision_encoder" / "model.safetensors"),
        standalone,
        standalone if standalone_token_ids else top,
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_resolve_nemotron_vision_tower_artifact_prefers_local_bundle(tmp_path: Path) -> None:
    standalone, top = _write_bundle(tmp_path, standalone_token_ids=False)
    model = type("LocalModel", (), {"_local_checkpoint_dir": str(tmp_path)})()

    result = resolve_nemotron_vision_tower_artifact(model, "must-not-be-used")

    assert result == (str(tmp_path / "vision_encoder" / "model.safetensors"), standalone, top)


@pytest.mark.L0
@pytest.mark.CPU
def test_load_nemotron_vision_tower_weights_remaps_model_prefix(tmp_path: Path) -> None:
    encoder = torch.nn.Linear(3, 2, bias=False)
    expected = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    weights = tmp_path / "model.safetensors"
    save_file({"model.weight": expected}, weights)

    load_nemotron_vision_tower_weights(encoder, str(weights), load_file)

    torch.testing.assert_close(encoder.weight, expected)


@pytest.mark.L0
@pytest.mark.CPU
def test_load_nemotron_vision_tower_weights_preserves_mismatch_error(tmp_path: Path) -> None:
    encoder = torch.nn.Linear(3, 2, bias=True)
    weights = tmp_path / "model.safetensors"
    save_file({"model.unexpected": torch.ones(1)}, weights)

    with pytest.raises(
        RuntimeError,
        match=r"Vision tower weight load mismatch: missing=\['weight', 'bias'\] unexpected=\['unexpected'\]",
    ):
        load_nemotron_vision_tower_weights(encoder, str(weights), load_file)


from types import SimpleNamespace

import torch.nn as nn

from cosmos_framework.checkpoint.formats.huggingface import load_weights
from cosmos_framework.model.reasoner.hf_model import HFModel
from cosmos_framework.model.reasoner.hf_model_test import _make_audio_wrapper


@pytest.mark.L0
@pytest.mark.CPU
def test_audio_weight_policy_skips_encoder_and_optionally_loads_projector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrapper = _make_audio_wrapper(freeze_projector=False)
    wrapper.hf_config = SimpleNamespace(model_type="qwen3_vl", vision_config=object())
    captured = {}

    def fake_load_vlm_model(**kwargs: object) -> set[str]:
        captured.update(kwargs)
        return {"sound_und_model.projector.weight"}

    monkeypatch.setattr(
        "cosmos_framework.checkpoint.formats.huggingface.load_vlm_model", fake_load_vlm_model
    )

    loaded = load_weights(wrapper, "checkpoint")

    assert loaded == {"sound_und_model.projector.weight"}
    assert captured["model"] is wrapper.model
    assert captured["skip_patterns"] == [r"^sound_und_model\.encoder\..+$"]
    assert captured["optional_missing_patterns"] == [r"^sound_und_model\.projector\..+$"]


@pytest.mark.L0
@pytest.mark.CPU
def test_disabled_audio_weight_policy_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    wrapper = HFModel.__new__(HFModel)
    nn.Module.__init__(wrapper)
    wrapper.sound_und = False
    wrapper.model = nn.Linear(2, 2)
    wrapper.hf_config = SimpleNamespace(model_type="qwen3_vl", vision_config=object())
    captured = {}

    def fake_load_vlm_model(**kwargs: object) -> set[str]:
        captured.update(kwargs)
        return set()

    monkeypatch.setattr(
        "cosmos_framework.checkpoint.formats.huggingface.load_vlm_model", fake_load_vlm_model
    )

    load_weights(wrapper, "checkpoint")

    assert captured["skip_patterns"] == []
    assert "optional_missing_patterns" not in captured


@pytest.mark.L0
@pytest.mark.CPU
def test_expert_fsdp_slices_follow_dtensor_shard_for_uneven_rows() -> None:
    """Expert-FSDP rows need not divide evenly: trailing ranks get shorter or empty ``torch.chunk`` pieces."""
    tensor = torch.arange(2 * 5 * 3).reshape(2, 5, 3)  # [E_local,H,N]
    pieces = [_dtensor_shard_chunk(tensor, 4, dim=1, index=rank) for rank in range(4)]
    assert [piece.shape[1] for piece in pieces] == [2, 2, 1, 0]
    torch.testing.assert_close(torch.cat(pieces, dim=1), tensor)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("model_type", "cosmos_audio", "projector_optional"),
    [
        ("qwen3_vl", {"config": {}}, True),
    ],
)
def test_audio_checkpoint_optional_projector(
    monkeypatch: pytest.MonkeyPatch,
    model_type: str,
    cosmos_audio: dict[str, object] | None,
    projector_optional: bool,
) -> None:
    wrapper = _make_audio_wrapper(freeze_projector=False)
    wrapper.hf_config = SimpleNamespace(model_type=model_type, vision_config=object(), cosmos_audio=cosmos_audio)
    captured = {}

    def fake_load_vlm_model(**kwargs: object) -> set[str]:
        captured.update(kwargs)
        return set()

    monkeypatch.setattr(
        "cosmos_framework.checkpoint.formats.huggingface.load_vlm_model", fake_load_vlm_model
    )

    load_weights(wrapper, "checkpoint")

    # The encoder always comes from the standalone artifact; only projector strictness depends on the config.
    assert captured["skip_patterns"][-1] == r"^sound_und_model\.encoder\..+$"
    if projector_optional:
        assert captured["optional_missing_patterns"] == [r"^sound_und_model\.projector\..+$"]
    else:
        assert "optional_missing_patterns" not in captured

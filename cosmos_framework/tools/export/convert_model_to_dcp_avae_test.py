# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Verify DCP conversion materializes training AVAE files beside published ``sound_tokenizer/``."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from cosmos_framework.checkpoint.tokenizer_avae import (
    AVAE_CHECKPOINT_NAME,
    AVAE_CONFIG_NAME,
    materialize_source_avae_if_present,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_materialize_source_avae_creates_ckpt_and_json(tmp_path: Path) -> None:
    sound_dir = tmp_path / "sound_tokenizer"
    sound_dir.mkdir(parents=True)
    save_file(
        {
            "decoder.conv1.weight": torch.ones(2, 2, 1),
            "decoder.block.0.conv_t1.weight": torch.ones(2, 2, 1),
        },
        str(sound_dir / "diffusion_pytorch_model.safetensors"),
    )
    (sound_dir / "config.json").write_text(json.dumps({"sample_rate": 48000}) + "\n", encoding="utf-8")

    materialize_source_avae_if_present(tmp_path, managed_snapshot=False)

    ckpt_path = sound_dir / AVAE_CHECKPOINT_NAME
    cfg_path = sound_dir / AVAE_CONFIG_NAME
    assert ckpt_path.is_file() and cfg_path.is_file()
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert loaded["state_dict"]
    checkpoint_mtime = ckpt_path.stat().st_mtime_ns
    materialize_source_avae_if_present(tmp_path, managed_snapshot=False)
    assert ckpt_path.stat().st_mtime_ns == checkpoint_mtime
    assert json.loads(cfg_path.read_text(encoding="utf-8"))["sample_rate"] == 48000


def test_materialize_source_avae_skips_missing_or_readonly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # No sound_tokenizer/ directory -> clean no-op
    materialize_source_avae_if_present(tmp_path, managed_snapshot=False)
    assert not (tmp_path / "sound_tokenizer").exists()

    # Read-only sound_tokenizer/ -> skips without raising PermissionError
    sound_dir = tmp_path / "sound_tokenizer"
    sound_dir.mkdir(parents=True)
    save_file(
        {
            "decoder.conv1.weight": torch.ones(2, 2, 1),
            "decoder.block.0.conv_t1.weight": torch.ones(2, 2, 1),
        },
        str(sound_dir / "diffusion_pytorch_model.safetensors"),
    )
    (sound_dir / "config.json").write_text("{}", encoding="utf-8")
    materialize_source_avae_if_present(tmp_path, managed_snapshot=True)
    assert not (sound_dir / AVAE_CHECKPOINT_NAME).exists()
    assert not (sound_dir / AVAE_CONFIG_NAME).exists()
    monkeypatch.setattr(os, "access", lambda path, mode: False)

    materialize_source_avae_if_present(tmp_path, managed_snapshot=False)
    assert not (sound_dir / AVAE_CHECKPOINT_NAME).exists()

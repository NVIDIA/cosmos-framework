# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Hugging Face model-source contract using the installed runtime package."""

import json

import pytest

huggingface_hub = pytest.importorskip("huggingface_hub")
from huggingface_hub import constants  # noqa: E402

from cosmos3_serving.model.model_source import (  # noqa: E402
    materialize_model_source,
    parse_model_source,
    validate_checkpoint_directory,
)


def _checkpoint(root):
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3VLForConditionalGeneration"],
                "model_type": "qwen3_vl",
                "text_config": {
                    "hidden_size": 4096,
                    "num_hidden_layers": 36,
                    "torch_dtype": "bfloat16",
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "model.safetensors").write_bytes(b"weights")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (root / "processor_config.json").write_text("{}", encoding="utf-8")
    return root


def test_huggingface_source_downloads_and_validates(monkeypatch, tmp_path):
    snapshot = _checkpoint(tmp_path / "snapshot")
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    source = parse_model_source("hf://nvidia/cosmos3-reasoner:release")
    assert source is not None

    local_path = materialize_model_source(
        source,
        cache_dir=tmp_path / "cache",
        hf_token="secret",
        download_disabled=False,
    )

    assert local_path == snapshot
    assert validate_checkpoint_directory(local_path).model_variant == "nano"
    assert calls == [
        {
            "repo_id": "nvidia/cosmos3-reasoner",
            "revision": "release",
            "cache_dir": str(tmp_path / "cache"),
            "token": "secret",
            "local_files_only": False,
        }
    ]


def test_huggingface_download_failure_is_preserved(monkeypatch, tmp_path):
    def fail_download(**kwargs):
        raise ConnectionError("Hub unavailable")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail_download)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    source = parse_model_source("hf://nvidia/cosmos3-generator:release")
    assert source is not None

    with pytest.raises(ConnectionError, match="Hub unavailable"):
        materialize_model_source(
            source,
            cache_dir=tmp_path / "cache",
            hf_token=None,
            download_disabled=False,
        )

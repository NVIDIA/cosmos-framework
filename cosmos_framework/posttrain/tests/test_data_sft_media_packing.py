# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""S3 image/video rows through the real CPU Qwen processor and SFT masks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers", minversion="5.8.1")

from cosmos_framework.posttrain.config.sft import SFTDatasetConfig
from cosmos_framework.posttrain.data.datasets.sft import build_sft_dataset
from cosmos_framework.posttrain.data.packer.sft import QwenSFTDataPacker
from cosmos_framework.posttrain.schema import SFTTarget
from cosmos_framework.posttrain.scripts.prepare_sft_example import prepare_example
from cosmos_framework.posttrain.tests.helpers.object_store_fake import FakeS3Client
from cosmos_framework.posttrain.tests.helpers.sft_packer import local_processor, local_tokenizer
from cosmos_framework.posttrain.utils import object_store

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("mode", ["image", "video", "both", "tool_image"])
def test_s3_media_matches_local_processor_inputs_and_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    root = tmp_path / "example"
    prepare_example(root, train_samples=4, validation_samples=1)
    rows = [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]
    row = rows[{"image": 1, "video": 2, "both": 3, "tool_image": 1}[mode]]
    if mode == "tool_image":
        image = row["messages"][1]["content"][0]
        row = {
            "tools": [{"type": "function", "function": {"name": "view_image", "parameters": {"type": "object"}}}],
            "messages": [
                {"role": "user", "content": "Inspect the image."},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "call-1", "function": {"name": "view_image", "arguments": {}}}],
                },
                {"role": "tool", "tool_call_id": "call-1", "content": [image]},
                {"role": "assistant", "content": "red"},
            ],
        }
    payload = json.dumps(row).encode()
    source = root / "selected.jsonl"
    source.write_bytes(payload)
    client = FakeS3Client()
    client.plant("example/selected.jsonl", payload)
    for file in (root / "media").iterdir():
        client.plant(f"example/media/{file.name}", file.read_bytes())
    monkeypatch.setattr(object_store, "build_s3_client", lambda credentials: client)
    local = build_sft_dataset(SFTDatasetConfig(path=str(source)))
    remote = build_sft_dataset(SFTDatasetConfig(path="s3://bucket/example/selected.jsonl"))
    tokenizer = local_tokenizer()
    packer = QwenSFTDataPacker(tokenizer, processor=local_processor(tokenizer), max_length=4096)
    local_row, remote_row = local[0], remote[0]
    local_sample = packer.sft_process_sample(SFTTarget(local_row["messages"], tools=local_row.get("tools")))
    remote_sample = packer.sft_process_sample(SFTTarget(remote_row["messages"], tools=remote_row.get("tools")))
    assert remote_sample.input_ids == local_sample.input_ids
    assert remote_sample.labels == local_sample.labels
    assert any(label != -100 for label in remote_sample.labels)
    assert remote_sample.mm_kwargs is not None and local_sample.mm_kwargs is not None
    assert remote_sample.mm_kwargs.keys() == local_sample.mm_kwargs.keys()
    for key, value in local_sample.mm_kwargs.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(remote_sample.mm_kwargs[key], value, rtol=0, atol=0)
        else:
            assert remote_sample.mm_kwargs[key] == value
    remote.close()

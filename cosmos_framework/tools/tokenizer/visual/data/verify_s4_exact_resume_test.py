# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations  # noqa: I001

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from cosmos_framework.callbacks.tokenizer.uniae.dataloader_state import DataLoaderStateCallback
from cosmos_framework.data.tokenizer.visual.collate import (
    PACKED_TEXT_SEGMENT_LENGTHS_KEY,
    PACKED_TEXT_WORK_COUNTS_KEY,
)
from cosmos_framework.tools.tokenizer.visual.data import verify_s4_exact_resume as replay

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def _batch(*, sample_key: str = "private-key") -> dict[str, Any]:
    """Return one small post-collate batch with exact resume metadata."""
    return {
        "coords": torch.tensor([[0, 0, 0, 0, 0]], dtype=torch.int64),  # [N,D]
        "feats": torch.tensor([[0.25, -0.5]], dtype=torch.bfloat16),  # [N,C]
        "image_patch_indices": torch.tensor([0], dtype=torch.int64),  # [N_image]
        "packed_sample_keys": [sample_key],
        "packed_source_urls": ["s3://private/path.tar"],
        "resolved_task_type": "image_vqa_p16",
        "sample_epoch": torch.tensor([0], dtype=torch.int64),  # [N]
        "sample_index": torch.tensor([7], dtype=torch.int64),  # [N]
        "sample_rank": torch.tensor([0], dtype=torch.int64),  # [N]
        "sample_resume_anchor_epoch": torch.tensor([0], dtype=torch.int64),  # [N]
        "sample_resume_anchor_index": torch.tensor([4], dtype=torch.int64),  # [N]
        "sample_resume_anchor_sample_offset": torch.tensor([2], dtype=torch.int64),  # [N]
        "sample_stream_name": ["stream"],
        "sample_topology_fingerprint": ["topology"],
        "sample_worker_id": torch.tensor([1], dtype=torch.int64),  # [N]
        "segment_ids": torch.tensor([[0, 0]], dtype=torch.int64),  # [B,S]
        "task_type": "image_vqa_p16",
        "text_inputs": torch.tensor([[101, 102]], dtype=torch.int64),  # [B,S]
        "text_targets": torch.tensor([[-100, 102]], dtype=torch.int64),  # [B,S]
        PACKED_TEXT_SEGMENT_LENGTHS_KEY: [[2]],
        PACKED_TEXT_WORK_COUNTS_KEY: {
            "natten_attention_pairs": 3,
            "natten_compute_tokens": 2,
            "sdpa_attention_pairs": 3,
            "sdpa_compute_tokens": 2,
        },
    }


def _artifact() -> dict[str, Any]:
    """Return one minimal valid rank artifact."""
    return {
        "artifact_version": 1,
        "boundary_microsteps": 40,
        "compare_microsteps": 2,
        "dataloader_state": {"format": "test"},
        "rank": 3,
        "reference_records": [{}, {}],
        "world_size": 16,
    }


def test_trace_record_hashes_private_identity_and_detects_sample_change() -> None:
    callback = DataLoaderStateCallback()
    first = replay._trace_record(callback, _batch())
    changed = replay._trace_record(callback, _batch(sample_key="different-private-key"))

    serialized = json.dumps(first, sort_keys=True)
    assert "private-key" not in serialized
    assert "private/path" not in serialized
    assert first["post_collate_content_sha256"] == changed["post_collate_content_sha256"]
    assert first["packed_identity_sha256"] != changed["packed_identity_sha256"]


def test_private_json_round_trip_enforces_permissions(tmp_path: Path) -> None:
    path = tmp_path / "private" / "rank_00000.json"
    replay._write_private_json(path, _artifact())

    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700
    assert replay._read_private_json(path) == _artifact()

    path.chmod(0o644)
    with pytest.raises(RuntimeError, match="private"):
        replay._read_private_json(path)


def test_loaded_artifact_rejects_topology_and_record_count_drift() -> None:
    payload = _artifact()
    replay._validate_loaded_artifact(
        payload,
        rank=3,
        world_size=16,
        boundary_microsteps=40,
        compare_microsteps=2,
    )

    payload["world_size"] = 8
    with pytest.raises(RuntimeError, match="world_size"):
        replay._validate_loaded_artifact(
            payload,
            rank=3,
            world_size=16,
            boundary_microsteps=40,
            compare_microsteps=2,
        )


@pytest.mark.parametrize("value", [True, False, 0, -1])
def test_positive_integer_validation_rejects_invalid_values(value: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        replay._require_positive_int(value, name="count")

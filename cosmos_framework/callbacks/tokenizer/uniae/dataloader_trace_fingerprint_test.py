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

from __future__ import annotations

import json
from typing import Any, cast

import pytest
import torch

from cosmos_framework.callbacks.tokenizer.uniae import dataloader_state
from cosmos_framework.callbacks.tokenizer.uniae.dataloader_state import DataLoaderStateCallback
from cosmos_framework.data.tokenizer.visual.collate import (
    PACKED_TEXT_SEGMENT_LENGTHS_KEY,
    PACKED_TEXT_WORK_COUNTS_KEY,
)

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def _vqa_batch() -> dict[str, Any]:
    """Return one small S4-shaped post-collate VQA batch."""
    return {
        "coords": torch.tensor([[0, 0, 0, 0, 0], [0, 0, 0, 1, 0]], dtype=torch.int64),  # [N,D]
        "feats": torch.tensor([[0.25, -0.5], [1.0, 2.0]], dtype=torch.bfloat16),  # [N,C]
        "image_patch_indices": torch.tensor([0], dtype=torch.int64),  # [N_image]
        "resolved_task_type": "image_vqa_p16",
        "segment_ids": torch.tensor([[0, 0, -1, -1]], dtype=torch.int64),  # [B,S]
        "task_type": "image_vqa_p16",
        "text_inputs": torch.tensor([[101, 102, 0, 0]], dtype=torch.int64),  # [B,S]
        "text_targets": torch.tensor([[-100, 102, -100, -100]], dtype=torch.int64),  # [B,S]
        PACKED_TEXT_SEGMENT_LENGTHS_KEY: [[2]],
        PACKED_TEXT_WORK_COUNTS_KEY: {
            "natten_attention_pairs": 3,
            "natten_compute_tokens": 2,
            "sdpa_attention_pairs": 3,
            "sdpa_compute_tokens": 2,
        },
    }


def _fingerprint(batch: dict[str, Any]) -> tuple[str, list[str], dict[str, Any]]:
    """Fingerprint one VQA test batch through the production trace helper."""
    return dataloader_state._post_collate_fingerprint(batch, task_type="image_vqa_p16")


def test_post_collate_fingerprint_detects_content_drift_without_changing_work() -> None:
    baseline = _vqa_batch()
    changed_conversation = _vqa_batch()
    changed_conversation["text_inputs"][0, 1] = 777  # [B,S]
    changed_augmentation = _vqa_batch()
    changed_augmentation["feats"][0, 0] = torch.tensor(0.75, dtype=torch.bfloat16)  # [N,C]

    baseline_digest, _keys, baseline_work = _fingerprint(baseline)
    conversation_digest, _keys, conversation_work = _fingerprint(changed_conversation)
    augmentation_digest, _keys, augmentation_work = _fingerprint(changed_augmentation)

    assert baseline_digest != conversation_digest
    assert baseline_digest != augmentation_digest
    assert baseline_work == conversation_work == augmentation_work


def test_post_collate_fingerprint_is_chunk_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dataloader_state, "_POST_COLLATE_COPY_CHUNK_BYTES", 2)
    small_chunk_digest, _keys, _work = _fingerprint(_vqa_batch())
    monkeypatch.setattr(dataloader_state, "_POST_COLLATE_COPY_CHUNK_BYTES", 64)
    large_chunk_digest, _keys, _work = _fingerprint(_vqa_batch())

    assert small_chunk_digest == large_chunk_digest


@pytest.mark.parametrize(
    "noncontiguous_feats",
    [
        torch.arange(8, dtype=torch.float32).reshape(2, 4)[:, ::2],  # [N,C]
        torch.arange(4, dtype=torch.float32).reshape(2, 2).transpose(0, 1),  # [N,C]
    ],
)
def test_post_collate_fingerprint_canonicalizes_noncontiguous_tensors(
    noncontiguous_feats: torch.Tensor,  # [N,C]
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dataloader_state, "_POST_COLLATE_COPY_CHUNK_BYTES", 4)
    assert not noncontiguous_feats.is_contiguous()
    noncontiguous_batch = _vqa_batch()
    noncontiguous_batch["feats"] = noncontiguous_feats
    contiguous_batch = _vqa_batch()
    contiguous_batch["feats"] = noncontiguous_feats.contiguous()  # [N,C]

    assert _fingerprint(noncontiguous_batch) == _fingerprint(contiguous_batch)


def test_post_collate_fingerprint_rejects_sparse_tensor_layouts() -> None:
    source = torch.arange(8, dtype=torch.float32).reshape(2, 4)  # [N,2C]
    sparse_batch = _vqa_batch()
    sparse_batch["feats"] = source[:, :2].to_sparse().coalesce()  # [N,C]

    with pytest.raises(TypeError, match="strided"):
        _fingerprint(sparse_batch)


def test_post_collate_fingerprint_fails_closed_for_incomplete_vqa_batch() -> None:
    batch = _vqa_batch()
    del batch["text_targets"]

    with pytest.raises(KeyError, match="text_targets"):
        _fingerprint(batch)


def test_post_collate_trace_opt_in_bounds_hashing_to_trace_window(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def _fake_fingerprint(
        data_batch: dict[str, Any],
        *,
        task_type: str,
    ) -> tuple[str, list[str], dict[str, Any]]:
        del data_batch
        calls.append(task_type)
        return "a" * 64, ["coords", "feats"], {"vision_patch_rows": 0}

    monkeypatch.setattr(dataloader_state, "_post_collate_fingerprint", _fake_fingerprint)
    monkeypatch.setattr(dataloader_state.log, "info", lambda *args, **kwargs: None)
    batch: dict[str, Any] = {"task_type": "image_rec_p16"}
    output_batch = {"task_type": "image_rec_p16"}
    loss = torch.tensor(0.0)  # []

    disabled = DataLoaderStateCallback(sample_trace_start_iteration=0, sample_trace_end_iteration=1)
    disabled.on_training_step_batch_start(cast(Any, None), batch, iteration=0)
    disabled.on_training_step_batch_end(cast(Any, None), batch, output_batch, loss, iteration=0)
    enabled = DataLoaderStateCallback(
        sample_trace_start_iteration=0,
        sample_trace_end_iteration=1,
        sample_trace_post_collate_content=True,
    )
    enabled.on_training_step_batch_start(cast(Any, None), batch, iteration=1)
    enabled.on_training_step_batch_end(cast(Any, None), batch, output_batch, loss, iteration=1)
    enabled.on_training_step_batch_start(cast(Any, None), batch, iteration=0)
    enabled.on_training_step_batch_end(cast(Any, None), batch, output_batch, loss, iteration=0)

    assert calls == ["image_rec_p16"]


def test_post_collate_trace_hashes_batch_start_and_emits_structural_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages: list[str] = []
    monkeypatch.setattr(
        dataloader_state.log,
        "info",
        lambda message, rank0_only=True: messages.append(str(message)) if not rank0_only else None,
    )
    callback = DataLoaderStateCallback(
        sample_trace_start_iteration=0,
        sample_trace_end_iteration=1,
        sample_trace_post_collate_content=True,
    )
    batch = _vqa_batch()
    expected_digest, _keys, _work = _fingerprint(batch)

    callback.on_training_step_batch_start(cast(Any, None), batch, iteration=0)
    batch["text_inputs"][0, 0] = 999  # [B,S]
    callback.on_training_step_batch_end(
        cast(Any, None),
        batch,
        {"task_type": "image_vqa_p16"},
        torch.tensor(0.0),  # []
        iteration=0,
    )

    start_message = next(
        message for message in messages if message.startswith(dataloader_state.SAMPLE_KEY_TRACE_BATCH_START_LOG_PREFIX)
    )
    start_payload = json.loads(start_message.split(" ", 1)[1])
    assert start_payload["iteration"] == 0
    assert start_payload["microbatch_index"] == 0
    assert start_payload["task_type"] == "image_vqa_p16"
    assert start_payload[dataloader_state.POST_COLLATE_CONTENT_SHA256_KEY] == expected_digest
    assert start_payload[dataloader_state.POST_COLLATE_WORK_KEY]["supervised_target_tokens"] == 1

    end_message = next(
        message for message in messages if message.startswith(f"{dataloader_state.SAMPLE_KEY_TRACE_LOG_PREFIX} ")
    )
    payload = json.loads(end_message.split(" ", 1)[1])
    assert payload["loss"] == 0.0
    assert payload[dataloader_state.POST_COLLATE_CONTENT_SHA256_KEY] == expected_digest
    assert payload[dataloader_state.POST_COLLATE_WORK_KEY]["supervised_target_tokens"] == 1
    assert payload[dataloader_state.POST_COLLATE_WORK_KEY]["packed_valid_tokens"] == 2

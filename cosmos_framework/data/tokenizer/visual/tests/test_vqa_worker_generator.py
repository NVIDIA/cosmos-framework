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

"""Tests for the opt-in rank-stable VQA DataLoader worker generator."""

from __future__ import annotations

import multiprocessing
import random
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from PIL import Image

from cosmos_framework.data.tokenizer.visual.vlm_image_vqa_adapter import (
    VLMToTokenizerImageVQAAugmentor,
)

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


class _WorkerOwnedVqaRngDataset(torch.utils.data.Dataset[dict[str, int | str]]):
    """Exercise an augmentor constructed in the parent and seeded in each worker."""

    def __init__(self, global_draws_per_sample: int) -> None:
        self.global_draws_per_sample = global_draws_per_sample
        self.augmentor = VLMToTokenizerImageVQAAugmentor(
            random_select_conversation=True,
            use_worker_local_python_rng=True,
        )
        self.row = {
            "texts": [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": "image_0"},
                            {"type": "text", "text": f"Prompt {candidate_index}."},
                        ],
                    },
                    {"role": "assistant", "content": f"Answer {candidate_index}."},
                ]
                for candidate_index in range(4)
            ],
            "media": {"image_0": Image.new("RGB", (4, 4), color=(10, 20, 30))},
        }

    def __len__(self) -> int:
        return 32

    def __getitem__(self, index: int) -> dict[str, int | str]:
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            raise RuntimeError("Worker-owned VQA RNG probe requires a DataLoader worker")
        for _ in range(self.global_draws_per_sample):
            random.random()
        result = self.augmentor(deepcopy(self.row))
        if result is None:
            raise RuntimeError("Worker-owned VQA RNG probe unexpectedly dropped a sample")
        return {
            "index": index,
            "worker_id": worker_info.id,
            "worker_seed": worker_info.seed,
            "conversations": result["conversations"],
        }


def _collect_worker_owned_vqa_samples(global_draws_per_sample: int) -> list[dict[str, int | str]]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(43_000)
    dataloader = torch.utils.data.DataLoader(
        _WorkerOwnedVqaRngDataset(global_draws_per_sample),
        batch_size=1,
        num_workers=2,
        shuffle=False,
        persistent_workers=False,
        multiprocessing_context="fork",
        generator=generator,
    )
    samples: list[dict[str, int | str]] = []
    for batch in dataloader:
        samples.append(
            {
                "index": int(batch["index"].item()),
                "worker_id": int(batch["worker_id"].item()),
                "worker_seed": int(batch["worker_seed"].item()),
                "conversations": str(batch["conversations"][0]),
            }
        )
    return samples


def _make_stateless_vqa_row(
    *,
    sample_key: str = "sample-0001",
    sample_index: int = 7,
    rank: int = 2,
    worker_id: int = 1,
    anchor_index: int = 11,
) -> dict[str, Any]:
    """Build one VQA row with the stable metadata used by no-replace streams."""
    row = deepcopy(_WorkerOwnedVqaRngDataset(global_draws_per_sample=0).row)
    row["__key__"] = sample_key
    row["__url__"] = SimpleNamespace(
        root="vlm-db-exports/test-source",
        path="000001.tar",
        dset_id="test-source",
        sample_meta=SimpleNamespace(
            sample_rank=rank,
            sample_worker_id=worker_id,
            sample_epoch=3,
            sample_resume_anchor_epoch=3,
            sample_resume_anchor_index=anchor_index,
            sample_resume_anchor_sample_offset=5,
            sample_index=sample_index,
            sample_stream_name="s4-vqa",
        ),
    )
    return row


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires fork workers")
@pytest.mark.serial
def test_worker_owned_vqa_rng_replays_despite_worker_global_draws() -> None:
    baseline = _collect_worker_owned_vqa_samples(global_draws_per_sample=0)
    interfered = _collect_worker_owned_vqa_samples(global_draws_per_sample=257)

    assert interfered == baseline
    assert len({int(sample["worker_seed"]) for sample in baseline}) == 2


def test_worker_local_rng_restores_global_state_and_replays(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.data.tokenizer.visual import vlm_image_vqa_adapter

    monkeypatch.setattr(
        vlm_image_vqa_adapter.torch.utils.data,
        "get_worker_info",
        lambda: SimpleNamespace(seed=123456789, id=2),
    )
    row = _WorkerOwnedVqaRngDataset(global_draws_per_sample=0).row

    def collect(augmentor: VLMToTokenizerImageVQAAugmentor, global_seed: int) -> list[str]:
        random.seed(global_seed)
        outputs: list[str] = []
        for _ in range(16):
            random.random()
            state = random.getstate()
            result = augmentor(deepcopy(row))
            assert result is not None
            outputs.append(result["conversations"])
            assert random.getstate() == state
        return outputs

    first = collect(
        VLMToTokenizerImageVQAAugmentor(random_select_conversation=True, use_worker_local_python_rng=True), 1
    )
    replay = collect(
        VLMToTokenizerImageVQAAugmentor(random_select_conversation=True, use_worker_local_python_rng=True),
        999,
    )
    assert first == replay
    assert len(set(first)) > 1


def test_stateless_vqa_rng_replays_by_sample_identity_and_restores_global_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    augmentor = VLMToTokenizerImageVQAAugmentor(stateless_sample_python_rng_seed=43_000)
    monkeypatch.setattr(
        augmentor,
        "_adapt",
        lambda _row: {"draws": [random.getrandbits(64) for _ in range(4)]},
    )
    row = _make_stateless_vqa_row()
    different_row = _make_stateless_vqa_row(sample_index=8)
    different_window_row = _make_stateless_vqa_row(anchor_index=12)
    different_rank_row = _make_stateless_vqa_row(rank=3)
    different_worker_row = _make_stateless_vqa_row(worker_id=0)

    random.seed(1)
    ambient_state = random.getstate()
    first = augmentor(deepcopy(row))
    assert random.getstate() == ambient_state

    assert augmentor(deepcopy(different_row)) != first
    assert augmentor(deepcopy(different_window_row)) != first
    assert augmentor(deepcopy(different_rank_row)) != first
    assert augmentor(deepcopy(different_worker_row)) != first
    assert augmentor(deepcopy(row)) == first

    replay_augmentor = VLMToTokenizerImageVQAAugmentor(stateless_sample_python_rng_seed=43_000)
    monkeypatch.setattr(
        replay_augmentor,
        "_adapt",
        lambda _row: {"draws": [random.getrandbits(64) for _ in range(4)]},
    )
    random.seed(999)
    replay_ambient_state = random.getstate()
    assert replay_augmentor(deepcopy(row)) == first
    assert random.getstate() == replay_ambient_state


def test_stateless_vqa_rng_replays_formatted_conversation_after_unrelated_samples() -> None:
    augmentor = VLMToTokenizerImageVQAAugmentor(
        random_select_conversation=True,
        stateless_sample_python_rng_seed=43_000,
    )
    row = _make_stateless_vqa_row()
    first = augmentor(deepcopy(row))
    assert first is not None

    for sample_index in range(20, 36):
        assert augmentor(_make_stateless_vqa_row(sample_index=sample_index)) is not None

    replay = augmentor(deepcopy(row))
    assert replay is not None
    assert replay["conversations"] == first["conversations"]


@pytest.mark.parametrize("invalid_seed", [-1, True, 1.5, "17", 1 << 63])
def test_invalid_stateless_vqa_rng_seeds_fail_closed(invalid_seed: Any) -> None:
    with pytest.raises(ValueError, match="stateless_sample_python_rng_seed"):
        VLMToTokenizerImageVQAAugmentor(stateless_sample_python_rng_seed=invalid_seed)


def test_stateless_and_worker_local_vqa_rngs_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        VLMToTokenizerImageVQAAugmentor(
            use_worker_local_python_rng=True,
            stateless_sample_python_rng_seed=43_000,
        )


@pytest.mark.parametrize(
    "row",
    [
        {},
        {"__key__": "sample"},
        {"__key__": "sample", "__url__": SimpleNamespace(root="root", path="path", dset_id="dset")},
    ],
)
def test_stateless_vqa_rng_requires_stable_sample_metadata(row: dict[str, Any]) -> None:
    augmentor = VLMToTokenizerImageVQAAugmentor(stateless_sample_python_rng_seed=43_000)
    with pytest.raises(ValueError, match="Stateless VQA augmentation requires"):
        augmentor(row)


@pytest.mark.parametrize(
    "field_name",
    [
        "sample_rank",
        "sample_worker_id",
        "sample_epoch",
        "sample_resume_anchor_epoch",
        "sample_resume_anchor_index",
        "sample_resume_anchor_sample_offset",
        "sample_index",
    ],
)
def test_stateless_vqa_rng_requires_complete_occurrence_metadata(field_name: str) -> None:
    """The shared v2 occurrence schema must fail closed when any integer anchor is absent."""
    row = _make_stateless_vqa_row()
    delattr(row["__url__"].sample_meta, field_name)
    augmentor = VLMToTokenizerImageVQAAugmentor(stateless_sample_python_rng_seed=43_000)

    with pytest.raises(ValueError, match=field_name):
        augmentor(row)

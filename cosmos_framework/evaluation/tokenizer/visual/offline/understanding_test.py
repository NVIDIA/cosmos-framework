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

"""Distributed offline-understanding evaluation regressions."""

from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from cosmos_framework.evaluation.tokenizer.visual.offline import understanding

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


class _RetrievalNetwork:
    """Minimal replicated encoder used by COCO evaluator tests."""

    def __init__(self) -> None:
        self.text_encoder = object()
        self.encode_calls = 0

    def encode(
        self,
        sparse_inputs: Any,
        normalize: bool,
    ) -> tuple[None, torch.Tensor, None]:  # returns image embeddings: [B,D]
        self.encode_calls += 1
        image_embeddings = sparse_inputs.feats.float()  # [B,D]
        if normalize:
            image_embeddings = F.normalize(image_embeddings, dim=-1)  # [B,D]
        return None, image_embeddings, None

    def encode_text(
        self,
        text_tokens: torch.Tensor,
        normalize: bool,
    ) -> torch.Tensor:  # text_tokens: [N,D], returns: [N,D]
        text_embeddings = text_tokens.float()  # [N,D]
        if normalize:
            text_embeddings = F.normalize(text_embeddings, dim=-1)  # [N,D]
        return text_embeddings


class _RetrievalModel:
    """Evaluator-shaped model wrapper."""

    def __init__(self) -> None:
        self.network = _RetrievalNetwork()


class _RetrievalTextEncoder(torch.nn.Module):
    """Minimal standalone semantic encoder for retrieval-only unit tests."""

    def forward(self, text_tokens: torch.Tensor) -> SimpleNamespace:
        """Expose test vectors through the production pooler-output contract."""
        return SimpleNamespace(pooler_output=text_tokens.float())


def _prepare_retrieval_text_encoder_for_test(
    _model: Any,
    _device: torch.device,
    *,
    rank: int = 0,
) -> tuple[torch.nn.Module, str]:
    """Return an isolated encoder so mapping tests need no external snapshot."""
    del rank
    return _RetrievalTextEncoder(), "0" * 64


def _build_retrieval_batch(
    vectors: torch.Tensor,
    *,
    key_start: int = 0,
) -> dict[str, torch.Tensor | list[int] | list[str]]:
    """Build one sparse batch with one caption per image."""
    batch_size = vectors.shape[0]
    coords = torch.zeros((batch_size, 5), dtype=torch.int32)  # [B,5]
    coords[:, 0] = torch.arange(batch_size, dtype=torch.int32)  # [B]
    return {
        "feats": vectors.clone(),  # [B,D]
        "coords": coords,
        "text": vectors.clone(),  # [B,D]
        "caption_counts": [1] * batch_size,
        "__key__": [f"sample-{key_start + sample_index}" for sample_index in range(batch_size)],
    }


def _distributed_coco_retrieval_worker(
    rank: int,
    world_size: int,
    init_method: str,
    result_path: str,
) -> None:
    """Exercise empty and unequal local partitions with real Gloo collectives."""
    understanding.prepare_offline_semantic_text_encoder = _prepare_retrieval_text_encoder_for_test
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:
        global_vectors = torch.eye(3, dtype=torch.float32)  # [N,D]
        partitions = {
            "empty_local_rank": ((0, 0), (0, 2)),
            "unequal_local_ranks": ((0, 1), (1, 3)),
        }
        rank_zero_results: dict[str, dict[str, float]] = {}

        for scenario, bounds_by_rank in partitions.items():
            start, end = bounds_by_rank[rank]
            local_vectors = global_vectors[start:end]  # [N_local,D]
            dataloader = [_build_retrieval_batch(local_vectors, key_start=start)] if start < end else []
            model = _RetrievalModel()

            results = understanding.evaluate_coco_retrieval(
                model=model,
                dataloader=dataloader,
                device=torch.device("cpu"),
                rank=rank,
                world_size=world_size,
                precision="float32",
            )

            assert model.network.encode_calls == (1 if start < end else 0)
            if rank == 0:
                rank_zero_results[scenario] = results
            else:
                assert results == {}

        try:
            understanding.evaluate_coco_retrieval(
                model=_RetrievalModel(),
                dataloader=[],
                device=torch.device("cpu"),
                rank=rank,
                world_size=world_size,
                precision="float32",
            )
        except ValueError as error:
            assert "no samples across all ranks" in str(error)
        else:
            raise AssertionError("A globally empty distributed COCO evaluation must fail on every rank.")

        if rank == 0:
            torch.save(rank_zero_results, result_path)
    finally:
        torch.distributed.destroy_process_group()


def test_merge_coco_payloads_preserves_empty_ranks_and_caption_order() -> None:
    """Rank filtering must keep image, text, and caption-count ordering aligned."""
    image_rank_one = torch.tensor([[1.0, 0.0]])  # [1,D]
    text_rank_one = torch.tensor([[1.0, 0.0], [1.0, 0.0]])  # [2,D]
    image_rank_two = torch.tensor([[0.0, 1.0]])  # [1,D]
    text_rank_two = torch.tensor([[0.0, 1.0]])  # [1,D]

    images, texts, caption_counts, keyed_caption_counts = understanding._merge_coco_retrieval_payloads(
        [
            (None, None, [], []),
            (image_rank_one, text_rank_one, [2], [("image-one", 2)]),
            (image_rank_two, text_rank_two, [1], [("image-two", 1)]),
        ]
    )

    torch.testing.assert_close(images, torch.cat([image_rank_one, image_rank_two], dim=0))
    torch.testing.assert_close(texts, torch.cat([text_rank_one, text_rank_two], dim=0))
    assert caption_counts == [2, 1]
    assert keyed_caption_counts == [("image-one", 2), ("image-two", 1)]


def test_coco_retrieval_preserves_multiple_caption_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Merged caption counts must retain every valid text-to-image association."""
    monkeypatch.setattr(
        understanding,
        "prepare_offline_semantic_text_encoder",
        _prepare_retrieval_text_encoder_for_test,
    )
    image_vectors = torch.eye(2, dtype=torch.float32)  # [N_images,D]
    batch = _build_retrieval_batch(image_vectors)
    batch["text"] = torch.tensor(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )  # [N_captions,D]
    batch["caption_counts"] = [2, 1]

    results = understanding.evaluate_coco_retrieval(
        model=_RetrievalModel(),
        dataloader=[batch],
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        precision="float32",
    )

    assert results["coco_images"] == 2
    assert results["coco_captions"] == 3
    assert results["coco_t2i_r1"] == 100.0
    assert results["coco_i2t_r1"] == 100.0


def test_coco_retrieval_rejects_globally_empty_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """A globally empty evaluation should fail clearly instead of calling torch.cat on an empty list."""
    monkeypatch.setattr(
        understanding,
        "prepare_offline_semantic_text_encoder",
        _prepare_retrieval_text_encoder_for_test,
    )
    with pytest.raises(ValueError, match="no samples across all ranks"):
        understanding.evaluate_coco_retrieval(
            model=_RetrievalModel(),
            dataloader=[],
            device=torch.device("cpu"),
            rank=0,
            world_size=1,
            precision="float32",
        )


def test_coco_retrieval_real_gloo_handles_empty_and_unequal_partitions(tmp_path: Path) -> None:
    """Distributed retrieval must evaluate every sample when rank lengths differ."""
    world_size = 2
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    preflight_init = tmp_path / "understanding_gloo_preflight"
    try:
        torch.distributed.init_process_group(
            backend="gloo",
            init_method=f"file://{preflight_init}",
            rank=0,
            world_size=1,
        )
        torch.distributed.destroy_process_group()
    except RuntimeError as error:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        message = str(error)
        if "Operation not permitted" in message or "Cannot resolve" in message:
            pytest.skip(f"gloo unavailable in this environment: {message}")
        raise

    init_method = f"file://{tmp_path / 'understanding_dist_init'}"
    result_path = tmp_path / "understanding_results.pt"
    context = mp.get_context("spawn")
    processes = [
        context.Process(
            target=_distributed_coco_retrieval_worker,
            args=(rank, world_size, init_method, str(result_path)),
        )
        for rank in range(world_size)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=60)
            assert process.exitcode == 0, f"Distributed worker failed with exit code {process.exitcode}"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)

    results = torch.load(result_path, weights_only=True)
    assert results["empty_local_rank"]["coco_images"] == 2
    assert results["empty_local_rank"]["coco_captions"] == 2
    assert results["unequal_local_ranks"]["coco_images"] == 3
    assert results["unequal_local_ranks"]["coco_captions"] == 3
    for scenario_results in results.values():
        assert scenario_results["coco_t2i_r1"] == 100.0
        assert scenario_results["coco_i2t_r1"] == 100.0


def test_imagenet_empty_local_rank_uses_only_final_statistics_reduction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ImageNet must not truncate at an empty rank before its final statistics reduction."""
    # Classifier validation runs even when this rank has no local samples.
    model = type(
        "ImageNetModel",
        (),
        {
            "zeroshot_weights": torch.zeros((1, 5)),  # [D,N_classes]
            "network": object(),
        },
    )()
    reduction_shapes: list[tuple[int, ...]] = []

    def fake_all_reduce(tensor: torch.Tensor, op: object) -> None:  # tensor: [3]
        assert op == understanding.dist.ReduceOp.SUM
        reduction_shapes.append(tuple(tensor.shape))
        assert tensor.shape == (3,)
        tensor.copy_(torch.tensor([1.0, 1.0, 1.0], dtype=tensor.dtype))  # [3]

    monkeypatch.setattr(understanding.dist, "all_reduce", fake_all_reduce)

    results = understanding.evaluate_imagenet_zeroshot(
        model=model,
        dataloader=[],
        device=torch.device("cpu"),
        rank=0,
        world_size=2,
        precision="float32",
    )

    assert reduction_shapes == [(3,)]
    assert results == {
        "imagenet_top1_acc": 100.0,
        "imagenet_top5_acc": 100.0,
        "imagenet_samples": 1,
    }

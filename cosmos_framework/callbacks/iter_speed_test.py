# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

import cosmos_framework.callbacks.iter_speed as iter_speed_module
from cosmos_framework.callbacks.iter_speed import IterSpeed


class _StubModel:
    """A VFM-shaped model: the callback probes for these three attributes by name."""

    input_image_key = "images"
    input_video_key = "video"

    def is_image_batch(self, data_batch: dict[str, Any]) -> bool:
        # What PipelineBase answers for each batch shape, including the vision-less one.
        return self.input_image_key in data_batch


def _logged_metrics(
    monkeypatch: pytest.MonkeyPatch,
    data_batch: dict[str, Any],
    output_batch: dict[str, Any] | None = None,
    model: Any = None,
) -> dict[str, Any]:
    """Run one log window and return the metrics the callback reported to wandb."""
    captured: dict[str, Any] = {}

    def _capture(payload: dict[str, Any], step: int | None = None) -> None:
        captured.update(payload)

    monkeypatch.setattr(iter_speed_module, "wandb", SimpleNamespace(run=True, log=_capture))

    callback = IterSpeed(every_n=1, save_s3=False)
    trainer = SimpleNamespace(config=SimpleNamespace(trainer=SimpleNamespace(grad_accum_iter=1)))
    # The first call only seeds the window's start time and returns; the second reports.
    for iteration in (1, 2):
        callback.every_n_impl(
            trainer=trainer,
            model=model if model is not None else _StubModel(),
            data_batch=data_batch,
            output_batch=output_batch if output_batch is not None else {},
            loss=torch.tensor(0.5),
            iteration=iteration,
        )
    return captured


@pytest.mark.L0
def test_vision_less_batch_reports_lidar_batch_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """A LiDAR-only batch carries neither media key, and this callback must not index one.

    ``is_image_batch`` answers False for it, so reading the video key from a plain ``else``
    raised ``KeyError: 'video'`` at the first logging iteration of the run.
    """
    metrics = _logged_metrics(monkeypatch, {"lidar": [torch.zeros(1)]})

    assert "video_batch_size" not in metrics
    assert "image_batch_size" not in metrics
    assert metrics["lidar_batch_size"] == 1
    # The window still reports, so throughput logging survives the missing camera stream.
    assert "timer/iter_speed" in metrics


@pytest.mark.L0
def test_video_batch_still_reports_its_batch_size(monkeypatch: pytest.MonkeyPatch) -> None:
    metrics = _logged_metrics(monkeypatch, {"video": [torch.zeros(1), torch.zeros(1)]})

    assert metrics["video_batch_size"] == 2
    assert "image_batch_size" not in metrics


class _UnifiedVisionStubModel(_StubModel):
    """``PipelineBase.is_image_batch`` for a unified ``vision`` batch: the ``sample_is_image`` flags decide."""

    def is_image_batch(self, data_batch: dict[str, Any]) -> bool:
        flags = data_batch["sample_is_image"]
        return bool(flags) and all(flags)


@pytest.mark.L0
def test_unified_vision_image_batch_reports_its_batch_size_without_a_step_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``trainer.sample_only`` passes an empty output: the batch's own image count is read, from the video key.

    The normalized unified batch keeps its images under the video key (``input_image_key`` is absent), which raised
    ``KeyError: 'images'`` at the first logging iteration.
    """
    batch = {"video": [torch.zeros(1), torch.zeros(1)], "sample_is_image": [True, True]}
    metrics = _logged_metrics(monkeypatch, batch, model=_UnifiedVisionStubModel())

    assert metrics["image_batch_size"] == 2
    assert "video_batch_size" not in metrics


@pytest.mark.L0
def test_flattened_multi_item_batch_counts_logical_samples_not_media_items(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two control + target samples are 4 flattened media items but 2 samples (``trainer.sample_only`` logs these)."""
    video = {"video": [torch.zeros(1)] * 4, "num_vision_items_per_sample": [2, 2]}
    assert _logged_metrics(monkeypatch, video)["video_batch_size"] == 2
    images = {"images": [torch.zeros(1)] * 4, "num_vision_items_per_sample": [2, 2]}
    assert _logged_metrics(monkeypatch, images)["image_batch_size"] == 2


@pytest.mark.L0
def test_image_batch_still_reports_its_batch_size(monkeypatch: pytest.MonkeyPatch) -> None:
    metrics = _logged_metrics(monkeypatch, {"images": [torch.zeros(1), torch.zeros(1)]})

    assert metrics["image_batch_size"] == 2
    assert "video_batch_size" not in metrics


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("raw_key", ["images", "video", "vision"])
@pytest.mark.parametrize(("images", "videos"), [(2, 3), (4, 0), (0, 5), (0, 0)])
def test_processed_batch_counts_override_raw_batch_classification(
    monkeypatch: pytest.MonkeyPatch, raw_key: str, images: int, videos: int
) -> None:
    # CP can process another rank's payload while this rank retains its raw batch.
    # Explicit zeroes also clear the previous modality count in W&B summaries.
    metrics = _logged_metrics(
        monkeypatch,
        {raw_key: [object()] * 9},
        {"image_batch_size": images, "video_batch_size": videos},
    )

    assert metrics["image_batch_size"] == images
    assert metrics["video_batch_size"] == videos


@pytest.mark.L0
@pytest.mark.CPU
def test_processed_lidar_counts_override_raw_image_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    # CP can process LiDAR while this rank retains a unified image payload without an `images` key.
    metrics = _logged_metrics(
        monkeypatch,
        {"vision": [object()], "sample_is_image": [True]},
        {"image_batch_size": 0, "video_batch_size": 0, "lidar_batch_size": 2},
    )

    assert metrics["image_batch_size"] == 0
    assert metrics["video_batch_size"] == 0
    assert metrics["lidar_batch_size"] == 2


@pytest.mark.L0
@pytest.mark.CPU
def test_grouped_phase_series_reduce_in_one_sum_and_one_max(monkeypatch: pytest.MonkeyPatch) -> None:
    # Two ranks: this one, and a peer whose readings are 1 s slower in every phase and step.
    calls: list[Any] = []

    def all_reduce(tensor: torch.Tensor, op: Any) -> None:
        calls.append(op)
        peer = tensor + 1.0
        tensor.copy_(tensor + peer if op == torch.distributed.ReduceOp.SUM else torch.maximum(tensor, peer))

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    series = {"decoder_forward": [1.0, 3.0], "vision_forward": [0.5, 0.5], "decoder_backward": [2.0, 4.0]}

    grouped = IterSpeed._reduce_step_series_group(series)
    assert len(calls) == 2  # one SUM and one MAX for all three phases
    calls.clear()
    assert grouped == {name: IterSpeed._reduce_step_series(values) for name, values in series.items()}
    assert grouped["decoder_forward"] == (3.0, 2.5)
    assert len(calls) == 6  # the per-series reduction it replaces: two collectives per phase
    calls.clear()
    assert IterSpeed._reduce_step_series_group({"decoder_forward": [], "vision_forward": []}) == {
        "decoder_forward": None,
        "vision_forward": None,
    }
    assert len(calls) == 2  # an empty window still joins the collectives, as every rank must
    assert IterSpeed._reduce_step_series_group({}) == {}

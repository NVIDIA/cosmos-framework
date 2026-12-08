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

"""Tests for process-shared LPIPS weight-cache warmup."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_shared_cache_warmup_serializes_only_the_first_constructor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A ready marker must let later processes construct without taking the shared lock."""
    from cosmos_framework.evaluation.tokenizer.visual import lpips_cache

    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    events: list[str] = []

    def record_flock(_descriptor: int, operation: int) -> None:
        if operation == lpips_cache.fcntl.LOCK_EX:
            events.append("lock")
        elif operation == lpips_cache.fcntl.LOCK_UN:
            events.append("unlock")

    def construct_first() -> object:
        events.append("construct-first")
        return object()

    def construct_second() -> object:
        events.append("construct-second")
        return object()

    monkeypatch.setattr(lpips_cache.fcntl, "flock", record_flock)

    first = lpips_cache.construct_with_shared_cache_warmup("tokenbench_lpips_vgg_v1", construct_first)
    second = lpips_cache.construct_with_shared_cache_warmup("tokenbench_lpips_vgg_v1", construct_second)

    assert first is not second
    assert events == ["lock", "construct-first", "unlock", "construct-second"]
    assert (tmp_path / "checkpoints" / "tokenbench_lpips_vgg_v1.ready").is_file()


def test_shared_cache_warmup_does_not_publish_after_failed_constructor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed cold start must leave the next process able to retry under the lock."""
    from cosmos_framework.evaluation.tokenizer.visual import lpips_cache

    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))

    def fail_constructor() -> object:
        raise RuntimeError("injected LPIPS construction failure")

    with pytest.raises(RuntimeError, match="injected LPIPS construction failure"):
        lpips_cache.construct_with_shared_cache_warmup("torchmetrics_lpips_vgg_v1", fail_constructor)

    ready_path = tmp_path / "checkpoints" / "torchmetrics_lpips_vgg_v1.ready"
    assert not ready_path.exists()
    model = lpips_cache.construct_with_shared_cache_warmup("torchmetrics_lpips_vgg_v1", object)
    assert model is not None
    assert ready_path.is_file()


def test_stale_ready_marker_rewarms_missing_weight_artifact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Removing cached weights must invalidate an otherwise valid readiness marker."""
    from cosmos_framework.evaluation.tokenizer.visual import lpips_cache

    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    weight_filename = "vgg16-397923af.pth"
    weight_path = tmp_path / "checkpoints" / weight_filename
    constructor_calls = 0

    def construct_and_populate_weight() -> object:
        nonlocal constructor_calls
        constructor_calls += 1
        weight_path.write_bytes(b"complete-vgg-weights")
        return object()

    lpips_cache.construct_with_shared_cache_warmup(
        "tokenbench_lpips_vgg_v1",
        construct_and_populate_weight,
        required_cache_filenames=(weight_filename,),
    )
    weight_path.unlink()
    lpips_cache.construct_with_shared_cache_warmup(
        "tokenbench_lpips_vgg_v1",
        construct_and_populate_weight,
        required_cache_filenames=(weight_filename,),
    )

    assert constructor_calls == 2
    assert weight_path.read_bytes() == b"complete-vgg-weights"


def test_ready_marker_publication_race_rechecks_required_weight_artifacts(tmp_path: Path) -> None:
    """An existing marker must not win publication when its required weights are absent."""
    from cosmos_framework.evaluation.tokenizer.visual import lpips_cache

    ready_path = tmp_path / "tokenbench_lpips_vgg_v1.ready"
    ready_path.write_bytes(lpips_cache._READY_MARKER_PAYLOAD)

    with pytest.raises(RuntimeError, match="completion marker could not be published"):
        lpips_cache._publish_ready_marker(ready_path, ("vgg16-397923af.pth",))

    assert list(tmp_path.glob(".lpips-ready-*")) == []


def test_ready_marker_retries_transient_short_lustre_read(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A cross-client short read of a newly linked marker must not fail validation."""
    from cosmos_framework.evaluation.tokenizer.visual import lpips_cache

    ready_path = tmp_path / "cache.ready"
    ready_path.write_bytes(lpips_cache._READY_MARKER_PAYLOAD)
    original_read_bytes = Path.read_bytes
    read_count = 0

    def read_once_short(path: Path) -> bytes:
        nonlocal read_count
        read_count += 1
        if read_count == 1:
            return b""
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read_once_short)
    monkeypatch.setattr(lpips_cache.time, "sleep", lambda _seconds: None)

    assert lpips_cache._ready_marker_exists(ready_path)
    assert read_count == 2


@pytest.mark.parametrize("cache_key", ["", "../escape", "vgg.ready", "VGG"])
def test_shared_cache_warmup_rejects_unsafe_cache_key(
    cache_key: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cache coordination files must remain inside the torch checkpoints directory."""
    from cosmos_framework.evaluation.tokenizer.visual import lpips_cache

    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    with pytest.raises(ValueError, match="unsupported characters"):
        lpips_cache.construct_with_shared_cache_warmup(cache_key, object)


def test_reconstruction_lpips_uses_shared_cache_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    """ImageNet LPIPS initialization must use the same non-serializing cache gate."""
    from cosmos_framework.evaluation.tokenizer.visual import reconstruction_metrics

    cache_calls: list[tuple[str, tuple[str, ...]]] = []

    class FakeMetric:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    def fake_warmup(
        cache_key: str,
        constructor: Callable[[], object],
        *,
        required_cache_filenames: tuple[str, ...] = (),
    ) -> object:
        cache_calls.append((cache_key, required_cache_filenames))
        return constructor()

    monkeypatch.setattr(reconstruction_metrics, "HAS_TORCHMETRICS", True)
    monkeypatch.setattr(reconstruction_metrics, "LearnedPerceptualImagePatchSimilarity", FakeMetric)
    monkeypatch.setattr(reconstruction_metrics, "construct_with_shared_cache_warmup", fake_warmup)

    metric = reconstruction_metrics.LPIPSMetric(net_type="vgg")

    assert isinstance(metric._lpips_metric, FakeMetric)
    assert metric._lpips_metric.kwargs == {
        "dist_sync_on_step": False,
        "net_type": "vgg",
        "sync_on_compute": False,
    }
    assert cache_calls == [("torchmetrics_lpips_vgg_v1", ("vgg16-397923af.pth",))]

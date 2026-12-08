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

from typing import Any
from unittest.mock import Mock

import pytest
import torch

from cosmos_framework.callbacks import packing_stats_monitor
from cosmos_framework.callbacks.packing_stats_monitor import PackingStatsMonitor
from cosmos_framework.datasets.generator.joint_dataloader import _PackingMetrics

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture
def monitor_runtime(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock, Mock]:
    def cpu_cuda(value: torch.Tensor) -> torch.Tensor:  # value, returns: [...]
        return value  # [...]

    def gather_names(output: list[list[str]], local: list[str]) -> None:
        assert local == sorted(local)
        output[0] = local

    def gather_tensor(value: torch.Tensor) -> list[torch.Tensor]:  # value, returns entries: [datasets,stats,4]
        return [value]

    name_gather = Mock(side_effect=gather_names)
    gather = Mock(side_effect=gather_tensor)
    log = Mock()
    monkeypatch.setattr(torch.Tensor, "cuda", cpu_cuda)
    monkeypatch.setattr(packing_stats_monitor.dist, "get_world_size", Mock(return_value=1))
    monkeypatch.setattr(packing_stats_monitor.dist, "all_gather_object", name_gather)
    monkeypatch.setattr(packing_stats_monitor.distributed, "all_gather_tensor", gather)
    monkeypatch.setattr(packing_stats_monitor.distributed, "is_rank0", Mock(return_value=True))
    monkeypatch.setattr(packing_stats_monitor.wandb, "run", object())
    monkeypatch.setattr(packing_stats_monitor.wandb, "log", log)
    return name_gather, gather, log


def test_packing_stats_uses_global_cadence_and_resets_partial_resumed_window(
    monitor_runtime: tuple[Mock, Mock, Mock],
) -> None:
    name_gather, gather, log = monitor_runtime
    monitor = PackingStatsMonitor(every_n=5)
    model: Any = None
    loss = torch.tensor(0.0)  # []
    monitor.on_training_step_end(model, {}, {}, loss, iteration=0)
    name_gather.assert_not_called()

    # Only end-of-step batches count, preserving the detailed monitor's existing
    # gradient-accumulation semantics when packing statistics move callbacks.
    monitor.on_training_step_batch_end(model, {"_num_samples": 1000}, {}, loss, iteration=8)
    for iteration, samples in ((8, 2), (9, 6), (10, 4)):
        batch: dict[str, Any] = {
            "dataset_name": ["video", "ignored"],
            "_num_tokens": samples * 100,
            "_num_samples": samples,
        }
        monitor.on_training_step_end(model, batch, {}, loss, iteration=iteration)
        if iteration < 10:
            name_gather.assert_not_called()
            gather.assert_not_called()
            log.assert_not_called()

    name_gather.assert_called_once()
    gather.assert_called_once()
    assert log.call_args.kwargs == {"step": 10}
    assert log.call_args.args[0] == {
        "dl_packing_stats/video_token_fraction": 1.0,
        "dl_packing_stats/video_tokens_total": 1200,
        "dl_packing_stats/video_samples_total": 12,
        "dl_packing_stats/video_dropped_total": 0,
        "dl_packing_stats/video_samples_per_batch_mean": 4.0,
        "dl_packing_stats/video_samples_per_batch_min": 2.0,
        "dl_packing_stats/video_samples_per_batch_max": 6.0,
    }

    # The next window has another source, so stale source names and observations
    # must disappear; missing dataset metadata retains the legacy default label.
    monitor.on_training_step_end(model, {"_num_tokens": 50, "_num_samples": 10}, {}, loss, iteration=15)
    assert name_gather.call_count == gather.call_count == log.call_count == 2
    assert log.call_args.kwargs == {"step": 15}
    assert log.call_args.args[0] == {
        "dl_packing_stats/default_token_fraction": 1.0,
        "dl_packing_stats/default_tokens_total": 50,
        "dl_packing_stats/default_samples_total": 10,
        "dl_packing_stats/default_dropped_total": 0,
        "dl_packing_stats/default_samples_per_batch_mean": 10.0,
        "dl_packing_stats/default_samples_per_batch_min": 10.0,
        "dl_packing_stats/default_samples_per_batch_max": 10.0,
    }


def test_mixed_packing_stats_reduce_unequal_source_counts_across_ranks(
    monkeypatch: pytest.MonkeyPatch, monitor_runtime: tuple[Mock, Mock, Mock]
) -> None:
    name_gather, gather, log = monitor_runtime
    monkeypatch.setattr(packing_stats_monitor.dist, "get_world_size", Mock(return_value=3))
    names = ["audio", "images", "mixed", "video"]
    stat_index = {key: index for index, (key, _, _) in enumerate(_PackingMetrics.STATS_SPEC)}

    def gather_names(output: list[list[str]], local: list[str]) -> None:
        assert local == ["images", "mixed", "video"]
        output[:] = [local, ["audio", "images", "video"], []]

    def gather_summaries(local: torch.Tensor) -> list[torch.Tensor]:  # local, returns entries: [datasets,stats,4]
        assert local.shape == (len(names), len(_PackingMetrics.STATS_SPEC), 4)
        remote = torch.zeros_like(local)  # [datasets,stats,4]
        for source, tokens, count, total, minimum, maximum in (
            ("audio", 100, 1, 2, 2, 2),
            ("images", 30, 1, 9, 9, 9),
            ("video", 70, 3, 12, 2, 6),
        ):
            row = names.index(source)
            remote[row, stat_index["_num_tokens"]] = remote.new_tensor([1, tokens, tokens, tokens])  # [4]
            remote[row, stat_index["_num_samples"]] = remote.new_tensor([count, total, minimum, maximum])  # [4]
        # Missing ranks and missing source/metric observations must not lower minima
        # or add fake zero samples to distributions.
        return [local, remote, torch.zeros_like(local)]  # list of [datasets,stats,4]

    name_gather.side_effect = gather_names
    gather.side_effect = gather_summaries
    monitor = PackingStatsMonitor(every_n=10)
    model: Any = None
    loss = torch.tensor(0.0)  # []
    first: dict[str, Any] = {
        "dataset_name": ["video", "images", "images", "images"],
        "_num_tokens": 100,
        "_num_samples": 4,
        "_source_packing_metrics": {
            "video": {"_num_tokens": 80, "_num_samples": 1},
            "images": {"_num_tokens": 20, "_num_samples": 3},
        },
        "_from_buffer": 1,
        "_from_workers": 5,
        "_buffer_size": 2,
        "_dropped_count": 3,
        "_projected_iteration_ms": 120,
    }
    second: dict[str, Any] = {
        "dataset_name": ["images"] * 6,
        "_num_tokens": 200,
        "_num_samples": 6,
        "_source_packing_metrics": {"images": {"_num_tokens": 200, "_num_samples": 6}},
        "_from_buffer": 3,
        "_from_workers": 2,
        "_buffer_size": 0,
        "_dropped_count": 0,
        "_projected_iteration_ms": 240,
    }
    monitor.on_training_step_end(model, first, {}, loss, iteration=9)
    monitor.on_training_step_end(model, second, {}, loss, iteration=10)

    name_gather.assert_called_once()
    gather.assert_called_once()
    log.assert_called_once()
    expected: dict[str, float | int] = {
        "dl_packing_stats/audio_token_fraction": 0.2,
        "dl_packing_stats/audio_tokens_total": 100,
        "dl_packing_stats/images_tokens_total": 250,
        "dl_packing_stats/video_tokens_total": 150,
        "dl_packing_stats/mixed_tokens_total": 0,
        "dl_packing_stats/audio_samples_total": 2,
        "dl_packing_stats/images_samples_total": 18,
        "dl_packing_stats/video_samples_total": 13,
        "dl_packing_stats/mixed_samples_total": 0,
        "dl_packing_stats/images_token_fraction": 0.5,
        "dl_packing_stats/video_token_fraction": 0.3,
        "dl_packing_stats/mixed_token_fraction": 0.0,
        "dl_packing_stats/audio_dropped_total": 0,
        "dl_packing_stats/images_dropped_total": 0,
        "dl_packing_stats/video_dropped_total": 0,
        "dl_packing_stats/mixed_dropped_total": 3,
    }
    for metric, mean, minimum, maximum in (
        ("audio_samples_per_batch", 2.0, 2.0, 2.0),
        ("images_samples_per_batch", 6.0, 3.0, 9.0),
        ("video_samples_per_batch", 3.25, 1.0, 6.0),
        ("mixed_from_buffer", 2.0, 1.0, 3.0),
        ("mixed_from_workers", 3.5, 2.0, 5.0),
        ("mixed_buffer_size", 1.0, 0.0, 2.0),
        ("mixed_projected_iteration_ms", 180.0, 120.0, 240.0),
    ):
        expected[f"dl_packing_stats/{metric}_mean"] = mean
        expected[f"dl_packing_stats/{metric}_min"] = minimum
        expected[f"dl_packing_stats/{metric}_max"] = maximum
    assert log.call_args.args[0] == pytest.approx(expected)


@pytest.mark.parametrize("rank0", [False, True])
def test_empty_rank_participates_but_only_rank0_copies_and_logs(
    rank0: bool, monkeypatch: pytest.MonkeyPatch, monitor_runtime: tuple[Mock, Mock, Mock]
) -> None:
    name_gather, gather, log = monitor_runtime
    monkeypatch.setattr(packing_stats_monitor.dist, "get_world_size", Mock(return_value=2))
    monkeypatch.setattr(packing_stats_monitor.distributed, "is_rank0", Mock(return_value=rank0))
    dump = Mock()
    monkeypatch.setattr(packing_stats_monitor.easy_io, "dump", dump)
    copies: list[tuple[int, ...]] = []

    def cpu_copy(value: torch.Tensor) -> torch.Tensor:  # value, returns: [...]
        copies.append(tuple(value.shape))
        return value  # [...]

    monkeypatch.setattr(torch.Tensor, "cpu", cpu_copy)

    def gather_names(output: list[list[str]], local: list[str]) -> None:
        assert local == []
        output[:] = [[], ["remote"]]

    def gather_summaries(local: torch.Tensor) -> list[torch.Tensor]:  # local, returns entries: [datasets,stats,4]
        assert not local[..., 0].any()  # [datasets,stats]
        remote = torch.zeros_like(local)  # [datasets,stats,4]
        token_index = next(
            index for index, (key, _, _) in enumerate(_PackingMetrics.STATS_SPEC) if key == "_num_tokens"
        )
        remote[0, token_index] = remote.new_tensor([1, 100, 100, 100])  # [4]
        return [local, remote]

    name_gather.side_effect = gather_names
    gather.side_effect = gather_summaries
    monitor = PackingStatsMonitor(every_n=5, save_s3=True)
    model: Any = None
    loss = torch.tensor(0.0)  # []
    monitor.on_training_step_end(model, {}, {}, loss, iteration=5)
    name_gather.assert_called_once()
    gather.assert_called_once()
    if rank0:
        assert len(copies) == 1
        log.assert_called_once_with(
            {
                "dl_packing_stats/remote_token_fraction": 1.0,
                "dl_packing_stats/remote_tokens_total": 100,
                "dl_packing_stats/remote_samples_total": 0,
                "dl_packing_stats/remote_dropped_total": 0,
            },
            step=5,
        )
        dump.assert_called_once_with(log.call_args.args[0], "s3://rundir/PackingStatsMonitor/iter_000000005.yaml")
    else:
        assert copies == []
        log.assert_not_called()
        dump.assert_not_called()


def test_no_packing_metadata_anywhere_skips_numeric_collective_and_logging(
    monitor_runtime: tuple[Mock, Mock, Mock],
) -> None:
    name_gather, gather, log = monitor_runtime
    monitor = PackingStatsMonitor(every_n=5)
    model: Any = None
    loss = torch.tensor(0.0)  # []
    monitor.on_training_step_end(model, {}, {}, loss, iteration=5)
    name_gather.assert_called_once()
    gather.assert_not_called()
    log.assert_not_called()

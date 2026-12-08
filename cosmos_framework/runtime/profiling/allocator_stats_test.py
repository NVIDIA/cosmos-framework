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

import gc
import json
import weakref
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import wandb

from cosmos_framework.runtime.profiling import allocator_stats

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture
def cuda_stats(monkeypatch: pytest.MonkeyPatch) -> Generator[dict[str, int], None, None]:
    stats = {
        "allocated_bytes.all.current": 100,
        "allocated_bytes.all.peak": 200,
        "reserved_bytes.all.current": 300,
        "reserved_bytes.all.peak": 400,
        "active_bytes.all.current": 100,
        "inactive_split_bytes.all.current": 20,
        "num_alloc_retries": 5,
        "num_ooms": 1,
        "num_sync_all_streams": 10,
        "num_device_alloc": 15,
        "num_device_free": 7,
    }

    def snapshot(_device: object = None) -> dict[str, int]:
        return stats.copy()

    monkeypatch.setattr(torch.cuda, "current_device", Mock(return_value=0))
    monkeypatch.setattr(torch.cuda, "memory_stats", snapshot)
    monkeypatch.setattr(wandb, "run", None)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    perf_counter = Mock(side_effect=AssertionError("Allocator diagnostics must reuse TrainingTimer readings"))
    monkeypatch.setattr(
        allocator_stats,
        "time",
        SimpleNamespace(
            time=allocator_stats.time.time, time_ns=allocator_stats.time.time_ns, perf_counter=perf_counter
        ),
    )
    forbidden_calls: list[Mock] = [perf_counter]
    for owner, names in (
        (
            torch.cuda,
            ("synchronize", "Event", "empty_cache", "reset_peak_memory_stats", "reset_accumulated_memory_stats"),
        ),
        (torch.distributed, ("all_reduce", "all_gather", "barrier", "new_group")),
    ):
        for name in names:
            forbidden = Mock(side_effect=AssertionError(f"Allocator diagnostics must not call {name}"))
            monkeypatch.setattr(owner, name, forbidden)
            forbidden_calls.append(forbidden)
    yield stats
    for forbidden in forbidden_calls:
        forbidden.assert_not_called()


def _records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_accumulated_microbatches_reuse_existing_timings_and_counter_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cuda_stats: dict[str, int]
) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    memory_snapshot = Mock(wraps=torch.cuda.memory_stats)
    monkeypatch.setattr(torch.cuda, "memory_stats", memory_snapshot)
    profiler = allocator_stats.AllocatorStats(str(tmp_path), rank=7, flush_interval=1)
    profiler.begin_step(41)
    for duration, tokens in ((2.0, 120), (3.0, 180)):
        # Accumulation re-enters begin_step without resetting the step baseline.
        profiler.begin_step(41)
        cuda_stats["num_alloc_retries"] += 1
        cuda_stats["num_device_alloc"] += 4
        profiler.record_batch({"und_token_length": tokens, "gen_token_length": 24, "batch_size": 2})
        cuda_stats["num_sync_all_streams"] += 2
        cuda_stats["num_device_free"] += 1
        profiler.record_timings({"forward": duration, "backward": 3.0})
    cuda_stats["allocated_bytes.all.current"] = 250
    profiler.finish_step()
    profiler.close()

    [record] = _records(tmp_path / "allocator_stats" / "12345" / "rank_00007.jsonl")
    assert record["iteration"] == 41
    assert record["status"] == "complete"
    assert record["rank"] == 7
    assert record["host"] and record["pid"] and record["session_id"] and record["timestamp"]
    assert record["timing_s"] == {"forward": 5.0, "backward": 6.0}
    assert record["timing_source"] == "training_timer"
    assert record["timing_kind"] == "host_wall"
    assert record["memory_start"]["allocated_bytes.all.current"] == 100
    assert record["memory_end"]["allocated_bytes.all.current"] == 250
    assert "phase_memory" not in record
    assert memory_snapshot.call_count == 2
    assert record["counter_delta"] == {
        "num_alloc_retries": 2,
        "num_ooms": 0,
        "num_sync_all_streams": 4,
        "num_device_alloc": 8,
        "num_device_free": 2,
    }
    assert [batch["und_token_length"] for batch in record["microbatches"]] == [120, 180]


def test_periodic_flush_restart_append_and_interrupted_close(tmp_path: Path, cuda_stats: dict[str, int]) -> None:
    path = tmp_path / "allocator_stats" / "local" / "rank_00003.jsonl"
    profiler = allocator_stats.AllocatorStats(str(tmp_path), rank=3, flush_interval=2)
    for iteration in (1, 2):
        profiler.begin_step(iteration)
        profiler.finish_step()
    assert [record["iteration"] for record in _records(path)] == [1, 2]
    profiler.begin_step(3)
    profiler.finish_step()
    profiler.close()
    profiler.close()

    restarted = allocator_stats.AllocatorStats(str(tmp_path), rank=3, flush_interval=2)
    restarted.begin_step(4)
    try:
        with pytest.raises(RuntimeError, match="training failed"):
            restarted.record_timings({"forward": 2.0})
            cuda_stats["num_ooms"] += 1
            raise RuntimeError("training failed")
    finally:
        restarted.close()

    records = _records(path)
    assert [(record["iteration"], record["status"]) for record in records] == [
        (1, "complete"),
        (2, "complete"),
        (3, "complete"),
        (4, "interrupted"),
    ]
    assert records[-1]["session_id"] != records[0]["session_id"]
    assert records[-1]["counter_delta"]["num_ooms"] == 1
    assert records[-1]["timing_s"] == {"forward": 2.0}


def test_batch_metadata_never_reads_or_retains_tensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cuda_stats: dict[str, int]
) -> None:
    tensor = torch.tensor(8)  # []
    tensor_ref = weakref.ref(tensor)
    view_counts = [2, 3]
    readback_calls: list[Mock] = []
    for name in ("item", "cpu", "tolist", "numpy", "to", "__int__", "__float__", "__bool__"):
        forbidden = Mock(side_effect=AssertionError(f"Metadata must not call Tensor.{name}"))
        monkeypatch.setattr(torch.Tensor, name, forbidden)
        readback_calls.append(forbidden)
    profiler = allocator_stats.AllocatorStats(str(tmp_path), rank=0)
    profiler.begin_step(1)
    profiler.record_batch(
        {
            "und_token_length": 120,
            "gen_token_length": 24,
            "batch_size": tensor,
            "is_image_batch": False,
            "split_lens": (5, 15),
            "attn_modes": ["causal", "full", "full"],
            "num_views_per_vision_item": view_counts,
            "num_vision_items_per_sample": [tensor],
            "loss": tensor,
            "unrelated_metadata": "not part of the allocator schema",
        },
        attention_implementation="sdpa",
    )
    view_counts.append(4)
    del tensor
    gc.collect()
    assert tensor_ref() is None, "The active record must not retain model tensors"
    profiler.finish_step()
    profiler.close()

    [record] = _records(tmp_path / "allocator_stats" / "local" / "rank_00000.jsonl")
    [batch] = record["microbatches"]
    assert batch["und_token_length"] == 120
    assert batch["gen_token_length"] == 24
    assert batch["total_tokens"] == 144
    assert batch["is_image_batch"] is False
    assert batch["attention_implementation"] == "sdpa"
    assert batch["sequence_lengths"] == {"count": 2, "min": 5, "max": 15, "sum": 20, "sum_squares": 250}
    assert batch["attention_mode_counts"] == {"causal": 1, "full": 2}
    assert batch["num_views_per_vision_item"] == [2, 3]
    assert "num_vision_items_per_sample" not in batch
    assert "batch_size" not in batch
    assert "loss" not in batch
    assert "unrelated_metadata" not in batch
    for forbidden in readback_calls:
        forbidden.assert_not_called()


@pytest.mark.parametrize("rank", [0, 1])
def test_wandb_cadence_and_custom_axis_do_not_commit_or_set_global_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cuda_stats: dict[str, int], rank: int
) -> None:
    monkeypatch.setattr(wandb, "run", Mock())
    log = Mock()
    define_metric = Mock()
    monkeypatch.setattr(wandb, "log", log)
    monkeypatch.setattr(wandb, "define_metric", define_metric)
    profiler = allocator_stats.AllocatorStats(str(tmp_path), rank=rank)
    for iteration in (49, 50, 51, 100):
        profiler.begin_step(iteration)
        profiler.record_timings({"forward": 2.0, "backward": 3.0})
        cuda_stats["num_alloc_retries"] += 1
        profiler.finish_step()
    profiler.close()

    if rank != 0:
        log.assert_not_called()
        define_metric.assert_not_called()
        return
    assert [call.args[0]["allocator_stats/iteration"] for call in log.call_args_list] == [50, 100]
    assert all(call.kwargs == {"commit": False} for call in log.call_args_list)
    assert any(call.kwargs.get("step_metric") == "allocator_stats/iteration" for call in define_metric.call_args_list)
    assert [call.args[0]["allocator_stats/rank0/num_alloc_retries_delta"] for call in log.call_args_list] == [2, 2]
    assert all(not key.endswith(("_mean_s", "_max_s")) for call in log.call_args_list for key in call.args[0])


def test_wandb_failure_preserves_jsonl_and_disables_further_logging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cuda_stats: dict[str, int],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(wandb, "run", Mock())
    monkeypatch.setattr(wandb, "define_metric", Mock())
    log = Mock(side_effect=RuntimeError("logging unavailable"))
    monkeypatch.setattr(wandb, "log", log)
    profiler = allocator_stats.AllocatorStats(str(tmp_path), rank=0)
    for iteration in (50, 100):
        profiler.begin_step(iteration)
        profiler.finish_step()
    profiler.close()

    log.assert_called_once()
    assert "Disabling allocator W&B summaries" in caplog.text
    records = _records(tmp_path / "allocator_stats" / "local" / "rank_00000.jsonl")
    assert [(record["iteration"], record["status"]) for record in records] == [(50, "complete"), (100, "complete")]

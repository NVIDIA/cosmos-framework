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

"""Consumed-batch, CP ownership, logging, and checkpoint accounting contracts."""

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp

from cosmos_framework.callbacks import dataset_exposure as module
from cosmos_framework.datasets.generator.exposure import exposure_record, merge_counts

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def make_callback() -> Any:
    callback = module.DatasetExposure(every_n=1000)
    callback.trainer = SimpleNamespace()
    return callback


def batch() -> dict[str, Any]:
    return {
        "_dataset_exposure": [
            exposure_record({"exposure_source": "leaf", "source_dataset_name": "mixture"}, "video_480", 123),
            exposure_record({"source_dataset_name": "robot"}, "action", 77),
        ],
        "_exposure_categories": ["batch_mix"],
    }


def consume(callback: Any, model: Any) -> None:
    callback.on_training_step_batch_start(model, batch())
    callback.on_training_step_batch_end(model, {}, {}, None)


def test_cp_rotation_and_microbatch_completion() -> None:
    callback = make_callback()
    model = SimpleNamespace(parallel_dims=SimpleNamespace(cp_enabled=True, cp_rank=1), _cp_window_slot=0)
    callback.on_train_start(model, iteration=100)
    consume(callback, model)
    assert not callback.pending
    model._cp_window_slot = 1
    # Framework ownership lives on the executor, while dims belong to the pipeline.
    callback.trainer.executor = model
    callback.on_training_step_batch_start(model, batch())
    assert not callback.pending  # fetched/started is not completed
    callback.on_training_step_batch_end(model, {}, {}, None)
    consume(callback, model)  # another accumulation microbatch
    state: dict[str, Any] = {"trainer": {}}
    callback.on_save_checkpoint(model, state)
    assert json.loads(state["trainer"]["dataset_exposure"])["counts"] == {
        json.dumps([["batch_mix"], "video_480", "leaf", "", []]): [2, 246],
        json.dumps([["batch_mix"], "action", "robot", "", []]): [2, 154],
    }
    callback.on_save_checkpoint(model, state)
    assert callback.counts[json.dumps([["batch_mix"], "video_480", "leaf", "", []])] == [2, 246]


def test_dcp_round_trip_dynamic_registry_and_old_checkpoint(tmp_path: Path) -> None:
    callback = make_callback()
    model = SimpleNamespace()
    callback.on_train_start(model, iteration=344064)
    consume(callback, model)
    state: dict[str, Any] = {"trainer": {"iteration": 344065}}
    callback.on_save_checkpoint(model, state)
    dcp.save(state["trainer"], checkpoint_id=tmp_path / "trainer")
    reader = dcp.FileSystemReader(tmp_path / "trainer")
    assert "dataset_exposure" in reader.read_metadata().state_dict_metadata
    restored: dict[str, Any] = {"iteration": 0, "dataset_exposure": ""}
    dcp.load(restored, storage_reader=reader)
    resumed = make_callback()
    resumed.on_load_checkpoint(model, restored)
    resumed.on_train_start(model, iteration=344065)
    consume(resumed, model)
    resumed.on_save_checkpoint(model, state)
    assert resumed.start_iteration == 344064
    assert resumed.counts[json.dumps([["batch_mix"], "video_480", "leaf", "", []])] == [2, 246]
    # No dataloader state is involved; adding a new dataset grows a single string leaf.
    resumed.pending[json.dumps([["image"], "image_480", "new", "", []])] = [1, 999]
    state["trainer"]["iteration"] += 1
    resumed.on_save_checkpoint(model, state)
    assert json.loads(state["trainer"]["dataset_exposure"])["counts"][
        json.dumps([["image"], "image_480", "new", "", []])
    ] == [1, 999]
    fresh = make_callback()
    fresh.on_load_checkpoint(model, {"iteration": 344065})
    fresh.on_train_start(model, iteration=344065)
    assert fresh.start_iteration == 344065 and fresh.counts == {}


def test_periodic_wandb_and_global_delta_merge(monkeypatch: pytest.MonkeyPatch) -> None:
    callback = make_callback()
    model = SimpleNamespace()
    logs: list[Any] = []
    monkeypatch.setattr(module.wandb, "run", object())
    monkeypatch.setattr(module.wandb, "log", lambda metrics, step: logs.append((metrics, step)))
    callback.on_train_start(model)
    consume(callback, model)
    callback.on_training_step_end(model, {}, {}, None, iteration=999)
    assert not logs
    callback.on_training_step_end(model, {}, {}, None, iteration=1000)
    assert logs[0][0]["dataset_exposure/batch_mix/video_480/leaf/sample_share_pct"] == 100
    assert logs[0][0]["dataset_exposure_pool/batch_mix/token_share_pct"] == 100
    assert logs[0][0]["dataset_exposure_stream/batch_mix/video_480/sample_share_pct"] == 50
    assert logs[0][0]["dataset_exposure_stream/batch_mix/video_480/token_share_pct"] == pytest.approx(61.5)
    assert not any(key.endswith(("/samples", "/packing_tokens")) for key in logs[0][0])
    assert logs[0][1] == 1000


def test_identity_fallback_and_integer_precision() -> None:
    assert json.loads(exposure_record({}, "lidar", 17)) == ["lidar", "stream:lidar", "", 17, []]
    totals = {"large": [1, 2**54]}
    merge_counts(totals, {"large": [1, 1]})
    assert totals == {"large": [2, 2**54 + 1]}


@pytest.mark.parametrize(
    "paths",
    [(["audio", "speech"], ["audio", "nonspeech_vs2vs"]), (["coyo_256"], ["coyo_720"])],
)
def test_selection_shares_preserve_source_totals(
    paths: tuple[list[str], list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    callback = make_callback()
    data = {
        "_exposure_categories": ["batch_mix"],
        "_dataset_exposure": [
            exposure_record({"exposure_source": "shared", "_exposure_selection": path}, "pool", tokens)
            for path, tokens in zip(paths, (10, 30), strict=True)
        ],
    }
    callback.on_training_step_batch_start(None, data)
    callback.on_training_step_batch_end(None, {}, {}, None)
    logged: dict[str, float] = {}
    monkeypatch.setattr(module.wandb, "run", object())
    monkeypatch.setattr(module.wandb, "log", lambda metrics, step: logged.update(metrics))
    callback.on_training_step_end(None, {}, {}, None, iteration=1000)
    assert len(callback.counts) == 2
    assert logged["dataset_exposure/batch_mix/pool/shared/sample_share_pct"] == 100
    assert logged["dataset_exposure/batch_mix/pool/shared/token_share_pct"] == 100
    for path, tokens in zip(paths, (10, 30), strict=True):
        prefix = f"dataset_exposure_selection/batch_mix/pool/selection/{'/'.join(path)}"
        assert logged[f"{prefix}/sample_share_pct"] == 50
        assert logged[f"{prefix}/token_share_pct"] == 100 * tokens / 40
    if len(paths[0]) > 1:
        assert logged["dataset_exposure_selection/batch_mix/pool/selection/audio/token_share_pct"] == 100


def test_version_two_migration_and_packed_replay_preserve_unknown_history(tmp_path: Path) -> None:
    callback = make_callback()
    old_key = json.dumps([["image"], "images", "coyo", ""])
    old_state = {"version": 2, "start_iteration": 10, "counts": {old_key: [9, 90]}}
    callback.on_load_checkpoint(None, {"dataset_exposure": json.dumps(old_state)})
    data = {
        "_exposure_categories": ["image"],
        "_dataset_exposure": [
            json.dumps(["images", "coyo", "", 10]),  # restored packed sample from an old dataloader
            exposure_record({"exposure_source": "coyo", "_exposure_selection": ["coyo/720"]}, "images", 20),
        ],
    }
    callback.on_training_step_batch_start(None, data)
    callback.on_training_step_batch_end(None, {}, {}, None)
    state: dict[str, Any] = {"trainer": {"iteration": 1000}}
    callback.on_save_checkpoint(None, state)
    payload = json.loads(state["trainer"]["dataset_exposure"])
    assert payload["version"] == 3
    assert payload["counts"] == {
        json.dumps([["image"], "images", "coyo", "", []]): [10, 100],
        json.dumps([["image"], "images", "coyo", "", ["coyo/720"]]): [1, 20],
    }
    dcp.save(state["trainer"], checkpoint_id=tmp_path / "trainer")
    restored: dict[str, Any] = {"iteration": 0, "dataset_exposure": ""}
    dcp.load(restored, checkpoint_id=tmp_path / "trainer")
    resumed = make_callback()
    resumed.on_load_checkpoint(None, restored)
    assert resumed.counts == callback.counts and resumed.start_iteration == 10
    with patch.object(module.wandb, "run", object()), patch.object(module.wandb, "log") as log:
        resumed.on_training_step_end(None, {}, {}, None, iteration=1000)
    metrics = log.call_args.args[0]
    assert metrics["dataset_exposure/image/images/coyo/token_share_pct"] == 100
    assert metrics["dataset_exposure_selection/image/images/unknown_selection/sample_share_pct"] == pytest.approx(
        1000 / 11
    )
    assert metrics["dataset_exposure_selection/image/images/selection/coyo%2F720/token_share_pct"] == pytest.approx(
        100 * 20 / 120
    )


def test_draft_identity_schema_is_rejected() -> None:
    with pytest.raises(ValueError, match="lost stream history"):
        make_callback().on_load_checkpoint(None, {"dataset_exposure": json.dumps({"version": 1})})


def _distributed_worker(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        callback = make_callback()
        key = json.dumps([["video"], "pool_480", "shared", "", []])
        other = json.dumps([["video"], "pool_720", "shared", "edit", []])
        callback.counts[key] = [10, 2**54]
        if rank == 0:
            callback.pending[key] = [1, 1]
            callback._pending_unaccounted_batches = 2
        # Stable registry: one tensor all-reduce; forbid Python-object collectives.
        with (
            patch.object(dist, "gather_object", side_effect=AssertionError("object gather")),
            patch.object(dist, "broadcast_object_list", side_effect=AssertionError("object broadcast")),
            patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce,
            patch.object(dist, "all_gather", wraps=dist.all_gather) as gather,
        ):
            callback._synchronize(1)
            assert reduce.call_count == 1 and gather.call_count == 0
            assert callback.counts[key] == [11, 2**54 + 1]
            assert callback.unaccounted_batches == 2
            callback._synchronize(1)  # checkpoint + report reuse
            assert reduce.call_count == 1
            if rank == 1:
                callback.pending[other] = [2, 81]
            callback._synchronize(2)
            assert callback.counts[other] == [2, 81]
            assert callback.counts[key] == [11, 2**54 + 1]
            assert gather.call_count == 2  # UTF-8 lengths and names, only on growth
            before = reduce.call_count
            callback._synchronize(3)  # idle ranks still participate, history is not reduced
            assert reduce.call_count == before + 1 and gather.call_count == 2
            assert callback.counts[key] == [11, 2**54 + 1]
            state = {"trainer": {"iteration": 3}}
            callback.on_save_checkpoint(None, state)
            restored = make_callback()
            restored.on_load_checkpoint(None, state["trainer"])
            restored._synchronize(4)
            assert restored.counts == callback.counts
            assert restored.unaccounted_batches == 2
    finally:
        dist.destroy_process_group()


def test_tensor_collectives_across_ranks(tmp_path: Path) -> None:
    mp.spawn(_distributed_worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2, join=True)


def test_percentage_denominators_and_zero_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    callback = make_callback()
    callback.counts = {
        json.dumps([["video", "high"], "720", "shared", "edit_a", []]): [1, 30],
        json.dumps([["video", "high"], "720", "shared", "edit_b", []]): [3, 10],
        json.dumps([["video", "low"], "256", "shared", "", []]): [4, 60],
        json.dumps([["image"], "480", "other", "", []]): [2, 100],
        json.dumps([["empty"], "empty", "empty", "", []]): [0, 0],
    }
    before = json.dumps(callback.counts, sort_keys=True)
    logged: dict[str, float] = {}
    monkeypatch.setattr(module.wandb, "run", object())
    monkeypatch.setattr(module.wandb, "log", lambda metrics, step: logged.update(metrics))
    callback.on_training_step_end(None, {}, {}, None, iteration=1000)
    assert logged["dataset_exposure_pool/video/sample_share_pct"] == 80
    assert logged["dataset_exposure_pool/video/token_share_pct"] == 50
    assert logged["dataset_exposure_pool/video/high/token_share_pct"] == 40
    assert logged["dataset_exposure_pool/video/low/token_share_pct"] == 60
    assert logged["dataset_exposure_stream/video/high/720/token_share_pct"] == 100
    prefix = "dataset_exposure/video/high/720/shared/task"
    assert logged[f"{prefix}/edit_a/sample_share_pct"] == 25
    assert logged[f"{prefix}/edit_a/token_share_pct"] == 75
    assert logged[f"{prefix}/edit_b/token_share_pct"] == 25
    assert logged["dataset_exposure/empty/empty/empty/token_share_pct"] == 0
    assert before == json.dumps(callback.counts, sort_keys=True)


@pytest.mark.parametrize(
    "labels,stream",
    [("video_720", "video_720"), (["video_720"] * 3, "video_720"), (["video", "audio", "video"], "unknown")],
)
def test_missing_metadata_counts_completed_batch_and_warns_once(labels: Any, stream: str) -> None:
    callback = make_callback()
    model = SimpleNamespace()
    missing = {"_exposure_categories": ["video", "high"], "dataset_name": labels, "_num_samples": 3, "_num_tokens": 90}
    key = json.dumps([["video", "high"], stream, "missing_metadata", "", []])
    with patch.object(module.log, "warning") as warning:
        callback.on_training_step_batch_start(model, missing)
        assert callback.pending == {}
        callback.on_training_step_batch_end(model, {}, {}, None)
        callback.on_training_step_batch_end(model, {}, {}, None)
        assert callback.pending == {key: [3, 90]}
        callback.on_training_step_batch_start(model, missing)
        callback.on_training_step_batch_end(model, {}, {}, None)
        warning.assert_called_once()
    state: dict[str, Any] = {"trainer": {"iteration": 1000}}
    callback.on_save_checkpoint(model, state)
    restored = make_callback()
    restored.on_load_checkpoint(model, state["trainer"])
    assert restored.counts == {key: [6, 180]}
    restored.counts[json.dumps([["video", "high"], stream, "known_source", "", []])] = [2, 60]
    with patch.object(module.wandb, "run", object()), patch.object(module.wandb, "log") as log:
        restored.on_training_step_end(model, {}, {}, None, iteration=1000)
    metrics = log.call_args.args[0]
    assert metrics[f"dataset_exposure/video/high/{stream}/missing_metadata/sample_share_pct"] == 75
    assert metrics[f"dataset_exposure/video/high/{stream}/missing_metadata/token_share_pct"] == 75


def test_missing_metadata_without_totals_is_unaccounted_and_cp_owned() -> None:
    callback = make_callback()
    model = SimpleNamespace(parallel_dims=SimpleNamespace(cp_enabled=True, cp_rank=1), _cp_window_slot=0)
    with patch.object(module.log, "warning") as warning:
        callback.on_training_step_batch_start(model, {})
        callback.on_training_step_batch_end(model, {}, {}, None)
        warning.assert_not_called()
        assert callback._pending_unaccounted_batches == 0
        model._cp_window_slot = 1
        callback.on_training_step_batch_start(model, {"_num_samples": 4})
        assert callback._pending_unaccounted_batches == 0
        callback.on_training_step_batch_end(model, {}, {}, None)
        callback.on_training_step_batch_end(model, {}, {}, None)
        assert callback._pending_unaccounted_batches == 1 and callback.pending == {}
        warning.assert_called_once()
    state: dict[str, Any] = {"trainer": {"iteration": 1000}}
    callback.on_save_checkpoint(model, state)
    restored = make_callback()
    restored.on_load_checkpoint(model, state["trainer"])
    with patch.object(module.wandb, "run", object()), patch.object(module.wandb, "log") as log:
        restored.on_training_step_end(model, {}, {}, None, iteration=1000)
    assert restored.counts == {}
    assert restored.unaccounted_batches == 1
    assert log.call_args.args[0]["dataset_exposure/unaccounted_batches"] == 1
    # A pre-fallback version-2 checkpoint remains loadable.
    restored.on_load_checkpoint(
        model, {"dataset_exposure": json.dumps({"version": 2, "start_iteration": 10, "counts": {}})}
    )
    assert restored.unaccounted_batches == 0

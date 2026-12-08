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

import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from cosmos_framework.callbacks import data_stats_writer
from cosmos_framework.callbacks.data_stats_writer import (
    DATA_STATS_LINEAGE,
    DATA_STATS_SCHEMA,
    MERGED_FILE,
    DataStatsWriterCallback,
    checkpoint_data_stats_complete,
    is_merged,
    list_save_dirs,
    main,
    merge_save_dir,
    rank_file,
    save_dir_name,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


_DATASET_WEIGHTS = [0.0123456789, 0.000987654321]
_RANK_FILE = "rank_00000_of_00001.parquet"


def _metadata(system_prompt: str, dataset_weight: float | None) -> dict[str, object]:
    return {
        "is_thinking_stripped": False,
        "system_prompt": system_prompt,
        "num_images": 1,
        "num_videos": 0,
        "raw_image_tokens": 8,
        "raw_video_tokens": 0,
        "video_native_fps": None,
        "video_native_num_frames": None,
        "video_sampled_num_frames": None,
        "video_pixels_per_frame": None,
        "video_duration_sec": None,
        "max_image_token_length": 2048,
        "max_video_token_length": 8192,
        "effective_max_video_token_length": None,
        "raw_image_pixels": 8192,
        "raw_video_pixels": 0,
        "image_min_pixels": 4096,
        "image_max_pixels": 2_097_152,
        "video_min_pixels": None,
        "video_max_pixels": None,
        "seq_image_tokens": 8,
        "seq_video_tokens": 0,
        "raw_text_tokens": 12,
        "dataset_weight": dataset_weight,
    }


def _callback(
    job: Path, *, merge_in_background: bool = False, skip_model_update: bool = False
) -> DataStatsWriterCallback:
    callback = DataStatsWriterCallback(enabled=True, merge_in_background=merge_in_background)
    callback.config = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(policy=SimpleNamespace(model_max_length=16_000))),
        trainer=SimpleNamespace(max_iter=430_000, skip_model_update=skip_model_update),
    )
    callback.trainer = SimpleNamespace(checkpointer=SimpleNamespace(save_dirname=str(job / "checkpoints")))
    callback.on_train_start(object())
    return callback


def _batch() -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    data_batch = {
        "data_stats": [_metadata("system-a", _DATASET_WEIGHTS[0]), _metadata("system-b", _DATASET_WEIGHTS[1])],
        "dataset_name": ["dataset-a", "dataset-b"],
        "__key__": ["dataset-a__sample-1", "dataset-b__sample-2"],
        "__url__": ["a/00001.tar", "b/00002.tar"],
        "sample_rank": torch.tensor([3, 3]),  # [B]
        "sample_worker_id": torch.tensor([1, 2]),  # [B]
        "sample_epoch": torch.tensor([4, 5]),  # [B]
        "sample_index": torch.tensor([6, 7]),  # [B]
        # LowPrecisionCallback has cast the batch-level float tensor to bf16 by the time callbacks run.
        "dataset_weight": torch.tensor(_DATASET_WEIGHTS, dtype=torch.float64).to(torch.bfloat16),  # [B]
        "dataset_num_urls": torch.tensor([10, 30]),  # [B]
    }
    output_batch = {
        "per_sample_token_ce_sum": torch.tensor([8.0, 6.0]),  # [B]
        "per_sample_valid_token_count": torch.tensor([4.0, 3.0]),  # [B]
        "per_sample_objective_numerator": torch.tensor([4.0, 3.0]),  # [B]
        "per_sample_objective_weight": torch.tensor([2.0, 3.0]),  # [B]
        "global_objective_weight": torch.tensor(5.0),  # []
    }
    return data_batch, output_batch


def test_lance_data_only_flushes_without_checkpoint_or_fake_loss(tmp_path: Path) -> None:
    callback = _callback(tmp_path)
    callback.flush_on_end = True
    batch, _ = _batch()
    batch.pop("dataset_num_urls")
    batch["labels"] = torch.tensor([[-100, 2, 3], [-100, -100, 3]])
    batch["ignore_index"] = torch.tensor([-100, -100])
    for index, metadata in enumerate(batch["data_stats"]):
        metadata.update(
            source_backend="lance",
            dataset_population=10,
            sample_id=f"source:{index}",
            source_occurrence=index + 1,
            group_index=index,
        )
    callback.record_data_batch(batch, 1)
    assert not list(callback.output_dir.iterdir())
    callback.on_app_end()
    rows = pq.read_table(tmp_path / "data_stats/iter_000000001/merged.parquet").to_pylist()
    assert [row["num_trainable_tokens"] for row in rows] == [2, 1]
    assert [row["batch_sample_index"] for row in rows] == [0, 1]
    assert [row["group_index"] for row in rows] == [0, 1]
    assert all(row["phase"] == "data_only" and row["dataset_num_urls"] is None for row in rows)
    assert all(row["dataset_population"] == 10 and row["source_backend"] == "lance" for row in rows)
    assert all(row["token_ce_sum"] is None and row["objective_weight"] is None for row in rows)


def _record(callback: DataStatsWriterCallback, step: int, phase: str = "train") -> None:
    data_batch, output_batch = _batch()
    callback._record(phase, data_batch, output_batch, iteration=step)


def _save(callback: DataStatsWriterCallback, iteration: int) -> None:
    callback.on_save_checkpoint_start(object(), iteration=iteration)


def _load(callback: DataStatsWriterCallback, checkpoint_dir: Path | None, iteration: int) -> None:
    callback.on_load_checkpoint_end(
        object(), iteration=iteration, checkpoint_path=None if checkpoint_dir is None else str(checkpoint_dir)
    )


def test_each_save_writes_its_rows_and_the_next_save_merges_them(tmp_path: Path) -> None:
    callback = _callback(tmp_path)
    saves = tmp_path / "data_stats"

    _record(callback, step=5)
    _save(callback, 5)
    _record(callback, step=7)
    _save(callback, 7)

    rows = pq.read_table(saves / "iter_000000005" / MERGED_FILE).to_pylist()
    assert [row["file_name"] for row in rows] == ["sample-1", "sample-2"]
    assert [row["mean_token_ce"] for row in rows] == pytest.approx([2.0, 2.0])
    assert [row["objective_contribution"] for row in rows] == pytest.approx([0.8, 0.6])
    assert rows[0]["system_prompt"] == "system-a"
    assert rows[0]["video_native_fps"] is None
    assert all(row["group_index"] is None for row in rows)
    assert sorted(path.name for path in (saves / "iter_000000005").iterdir()) == [MERGED_FILE]
    assert pq.read_table(saves / "iter_000000007" / _RANK_FILE).column("step").to_pylist() == [7, 7]
    assert not is_merged(saves / "iter_000000007")


def test_train_microbatch_is_recorded_before_its_completed_step_checkpoint(tmp_path: Path) -> None:
    callback = _callback(tmp_path)
    data_batch, output_batch = _batch()

    callback.on_training_step_batch_end(
        object(),
        data_batch,
        output_batch,
        torch.tensor(0.0),  # []
        iteration=4,
    )
    _save(callback, 5)

    rows = pq.read_table(tmp_path / "data_stats/iter_000000005" / _RANK_FILE).to_pylist()
    assert [row["step"] for row in rows] == [5, 5]


def test_dataloading_only_records_metadata_and_null_losses_across_resume(tmp_path: Path) -> None:
    callback = _callback(tmp_path, skip_model_update=True)
    data_batch, _ = _batch()
    data_batch["labels"] = torch.tensor([[11, 12, -100, 13, -100], [21, -1, -1, -1, -1]])  # [B,T]
    data_batch["ignore_index"] = torch.tensor([-100, -1])  # [B]
    loss = torch.tensor(0.0)  # []
    callback.on_training_step_batch_end(object(), data_batch, {}, loss, iteration=4)
    _save(callback, 5)
    callback.on_training_step_batch_end(object(), data_batch, {}, loss, iteration=6)
    _save(callback, 7)

    resumed = _callback(tmp_path, skip_model_update=True)
    _load(resumed, tmp_path / "checkpoints/iter_000000005", iteration=5)
    assert not (tmp_path / "data_stats/iter_000000007").exists()
    rows = pq.read_table(tmp_path / "data_stats/iter_000000005" / MERGED_FILE).to_pylist()
    assert [row["num_trainable_tokens"] for row in rows] == [2, 0]
    assert [row["step"] for row in rows] == [5, 5]
    assert [row["file_name"] for row in rows] == ["sample-1", "sample-2"]
    assert [row["dataset_weight"] for row in rows] == _DATASET_WEIGHTS
    assert [row["sample_index"] for row in rows] == [6, 7]
    assert [row["worker_id"] for row in rows] == [1, 2]
    assert [row["epoch"] for row in rows] == [4, 5]
    assert [row["system_prompt"] for row in rows] == ["system-a", "system-b"]
    for row in rows:
        for field in (
            "token_ce_sum",
            "mean_token_ce",
            "objective_numerator",
            "objective_weight",
            "objective_contribution",
        ):
            assert row[field] is None

    resumed.on_training_step_batch_end(object(), data_batch, {}, loss, iteration=5)
    _save(resumed, 6)
    resumed.on_app_end()
    assert pq.read_table(tmp_path / "data_stats/iter_000000006" / MERGED_FILE).column("step").to_pylist() == [6, 6]
    assert pq.read_table(tmp_path / "data_stats/iter_000000005" / MERGED_FILE).num_rows == 2


@pytest.mark.parametrize(("phase", "skip_model_update"), [("train", False), ("val", False), ("val", True)])
def test_missing_loss_fields_are_rejected_when_the_model_runs(
    tmp_path: Path, phase: str, skip_model_update: bool
) -> None:
    callback = _callback(tmp_path, skip_model_update=skip_model_update)
    data_batch, _ = _batch()

    with pytest.raises(KeyError, match="Model output is missing data-stats loss fields"):
        callback._record(phase, data_batch, {}, iteration=1)


def test_dataset_weight_is_recorded_from_exact_sample_metadata(tmp_path: Path) -> None:
    callback = _callback(tmp_path)

    _record(callback, step=1)
    _save(callback, 1)

    rows = pq.read_table(tmp_path / "data_stats/iter_000000001" / _RANK_FILE).to_pylist()
    assert [row["dataset_weight"] for row in rows] == _DATASET_WEIGHTS


@pytest.mark.parametrize("has_rows", [False, True])
def test_end_flush_uses_latest_iteration_across_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_rows: bool
) -> None:
    callback = _callback(tmp_path)
    callback.flush_on_end = True
    callback._world_size = 2
    if has_rows:
        _record(callback, step=2)
    flushed = []

    def all_gather(iterations: list[int], local: int) -> None:
        assert local == (2 if has_rows else 0)
        iterations[:] = [local, 5]

    monkeypatch.setattr(data_stats_writer.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(data_stats_writer.dist, "all_gather_object", all_gather)
    monkeypatch.setattr(callback, "_flush", lambda iteration: flushed.append(iteration))
    monkeypatch.setattr(callback, "_complete_last_save", lambda: None)
    callback.on_app_end()
    assert flushed == [5]


def test_missing_dataset_weight_is_rejected(tmp_path: Path) -> None:
    callback = _callback(tmp_path)
    data_batch, output_batch = _batch()
    data_batch["data_stats"] = [_metadata("system-a", None), _metadata("system-b", _DATASET_WEIGHTS[1])]

    with pytest.raises(ValueError, match="dataset_weight"):
        callback._record("train", data_batch, output_batch, iteration=1)


def test_a_batch_without_data_stats_is_rejected(tmp_path: Path) -> None:
    callback = _callback(tmp_path)
    data_batch, output_batch = _batch()
    del data_batch["data_stats"]

    with pytest.raises(TypeError, match="data_stats_writer_enabled"):
        callback._record("train", data_batch, output_batch, iteration=1)


def test_a_missing_batch_field_is_rejected(tmp_path: Path) -> None:
    callback = _callback(tmp_path)
    data_batch, output_batch = _batch()
    del data_batch["__url__"]

    with pytest.raises(KeyError, match="__url__"):
        callback._record("train", data_batch, output_batch, iteration=1)


def test_metadata_keys_must_match_the_schema_exactly(tmp_path: Path) -> None:
    callback = _callback(tmp_path)
    data_batch, output_batch = _batch()
    metadata = _metadata("system-a", _DATASET_WEIGHTS[0])
    metadata["raw_txt_tokens"] = metadata.pop("raw_text_tokens")
    data_batch["data_stats"] = [metadata, _metadata("system-b", _DATASET_WEIGHTS[1])]

    with pytest.raises(KeyError, match=r"dataset-a__sample-1: missing \['raw_text_tokens'\], unexpected \['raw_txt_"):
        callback._record("train", data_batch, output_batch, iteration=1)


def test_an_implausible_dataset_weight_is_rejected(tmp_path: Path) -> None:
    callback = _callback(tmp_path)
    data_batch, output_batch = _batch()
    data_batch["data_stats"] = [_metadata("system-a", 1.5), _metadata("system-b", _DATASET_WEIGHTS[1])]

    with pytest.raises(ValueError, match="dataset-a__sample-1 has dataset_weight=1.5"):
        callback._record("train", data_batch, output_batch, iteration=1)


def test_a_value_of_the_wrong_type_fails_at_the_step_that_recorded_it(tmp_path: Path) -> None:
    callback = _callback(tmp_path)
    data_batch, output_batch = _batch()
    metadata = _metadata("system-a", _DATASET_WEIGHTS[0])
    metadata["raw_text_tokens"] = "many"
    data_batch["data_stats"] = [metadata, _metadata("system-b", _DATASET_WEIGHTS[1])]

    with pytest.raises(ValueError, match="dataset-a__sample-1.*do not match the schema"):
        callback._record("train", data_batch, output_batch, iteration=1)
    assert callback._tables == []


def test_flush_failure_prevents_checkpoint_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    callback = _callback(tmp_path)

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(data_stats_writer.pq, "write_table", fail)
    with pytest.raises(RuntimeError, match="flush failed"):
        _save(callback, 5)


def test_a_save_that_cannot_be_merged_blocks_the_next_save(tmp_path: Path) -> None:
    callback = _callback(tmp_path)
    _save(callback, 5)
    (tmp_path / "data_stats/iter_000000005" / _RANK_FILE).unlink()

    with pytest.raises(RuntimeError, match="complete iter_000000005"):
        _save(callback, 7)


def test_background_merge_completes_the_previous_save(tmp_path: Path) -> None:
    callback = _callback(tmp_path, merge_in_background=True)
    saves = tmp_path / "data_stats"

    _record(callback, step=5)
    _save(callback, 5)
    _record(callback, step=7)
    _save(callback, 7)

    assert is_merged(saves / "iter_000000005")
    assert callback._merge_process is not None
    assert callback._merge_process.wait(timeout=60) == 0
    assert is_merged(saves / "iter_000000007")


def test_app_end_merges_the_final_save_and_drops_rows_recorded_after_it(tmp_path: Path) -> None:
    callback = _callback(tmp_path)
    saves = tmp_path / "data_stats"
    _record(callback, step=5)
    _save(callback, 5)
    _record(callback, step=5, phase="val")

    callback.on_app_end()

    assert [path.name for path in saves.iterdir()] == ["iter_000000005"]
    assert pq.read_table(saves / "iter_000000005" / MERGED_FILE).column("phase").to_pylist() == ["train", "train"]


def test_a_second_save_at_the_same_iteration_keeps_the_existing_folder(tmp_path: Path) -> None:
    callback = _callback(tmp_path)
    saves = tmp_path / "data_stats"
    _record(callback, step=5)
    _save(callback, 5)
    _record(callback, step=5, phase="val")

    _save(callback, 5)

    assert [path.name for path in saves.iterdir()] == ["iter_000000005"]
    assert pq.read_table(saves / "iter_000000005" / MERGED_FILE).num_rows == 2
    assert sum(table.num_rows for table in callback._tables) == 2


def test_resume_drops_saves_newer_than_the_checkpoint(tmp_path: Path) -> None:
    callback = _callback(tmp_path)
    saves = tmp_path / "data_stats"
    for iteration in (5, 7, 9):
        _save(callback, iteration)

    resumed = _callback(tmp_path)
    _load(resumed, tmp_path / "checkpoints/iter_000000007", iteration=7)
    _save(resumed, 8)

    assert sorted(path.name for path in saves.iterdir()) == ["iter_000000005", "iter_000000007", "iter_000000008"]
    assert is_merged(saves / "iter_000000007")


def test_resume_merges_the_checkpoint_save_when_the_job_died_before_merging_it(tmp_path: Path) -> None:
    callback = _callback(tmp_path)
    _record(callback, step=5)
    _save(callback, 5)

    _load(_callback(tmp_path), tmp_path / "checkpoints/iter_000000005", iteration=5)

    assert pq.read_table(tmp_path / "data_stats/iter_000000005" / MERGED_FILE).num_rows == 2


def test_resume_requires_the_checkpoint_save_folder(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="resume data stats"):
        _load(_callback(tmp_path), tmp_path / "checkpoints/iter_000000005", iteration=5)


def test_training_from_scratch_discards_existing_stats(tmp_path: Path) -> None:
    _save(_callback(tmp_path), 5)
    (tmp_path / "data_stats" / DATA_STATS_LINEAGE).write_text("{}")

    _load(_callback(tmp_path), None, iteration=0)

    assert not list((tmp_path / "data_stats").iterdir())


def test_warm_start_writes_lineage_without_copying_parent_rows(tmp_path: Path) -> None:
    parent = _callback(tmp_path / "parent")
    _record(parent, step=10)
    _save(parent, 10)

    child = _callback(tmp_path / "child")
    _load(child, tmp_path / "parent/checkpoints/iter_000000010", iteration=10)

    lineage = json.loads((tmp_path / "child/data_stats" / DATA_STATS_LINEAGE).read_text())
    assert lineage == {"branch_start_step": 10, "parent_data_stats_root": str(tmp_path / "parent/data_stats")}
    assert [path.name for path in (tmp_path / "child/data_stats").iterdir()] == [DATA_STATS_LINEAGE]
    assert child._tables == []


def test_warm_start_from_a_checkpoint_without_data_stats_starts_empty(tmp_path: Path) -> None:
    child = _callback(tmp_path / "child")
    _load(child, tmp_path / "parent/checkpoints/iter_000000010", iteration=10)

    assert not (tmp_path / "child/data_stats" / DATA_STATS_LINEAGE).exists()


def test_object_store_checkpoints_are_rejected() -> None:
    callback = DataStatsWriterCallback(enabled=True)
    callback.trainer = SimpleNamespace(checkpointer=SimpleNamespace(save_dirname="s3://bucket/checkpoints"))

    with pytest.raises(NotImplementedError, match="local checkpoint storage"):
        callback.on_train_start(object())


def _flushed_save(job: Path, iteration: int, rows_per_rank: list[int]) -> Path:
    """Lay down one save folder as the flush leaves it: one rank file per rank."""
    save_dir = job / "data_stats" / save_dir_name(iteration)
    save_dir.mkdir(parents=True)
    for rank, count in enumerate(rows_per_rank):
        rows = [{"phase": "train", "step": iteration, "rank": rank} for _ in range(count)]
        table = pa.Table.from_pylist(rows, schema=DATA_STATS_SCHEMA)
        pq.write_table(table, rank_file(save_dir, rank, len(rows_per_rank)))
    return save_dir


def test_schema_has_a_description_for_every_field() -> None:
    assert DATA_STATS_SCHEMA.metadata == {b"schema_version": b"2"}
    assert all(field.metadata and field.metadata[b"description"] for field in DATA_STATS_SCHEMA)


def test_save_folders_are_listed_oldest_first_and_other_entries_are_ignored(tmp_path: Path) -> None:
    for iteration in (20, 5):
        _flushed_save(tmp_path, iteration, [0])
    (tmp_path / "data_stats/lineage.json").write_text("{}")
    (tmp_path / "data_stats/_analysis").mkdir()

    assert [(iteration, path.name) for iteration, path in list_save_dirs(tmp_path / "data_stats")] == [
        (5, "iter_000000005"),
        (20, "iter_000000020"),
    ]


def test_merge_combines_rank_files_in_rank_order_and_removes_them(tmp_path: Path) -> None:
    save_dir = _flushed_save(tmp_path, 5, [2, 0, 3])

    merge_save_dir(save_dir)

    assert pq.read_table(save_dir / MERGED_FILE).column("rank").to_pylist() == [0, 0, 2, 2, 2]
    assert sorted(path.name for path in save_dir.iterdir()) == [MERGED_FILE]
    merge_save_dir(save_dir)
    assert is_merged(save_dir)


def test_merge_requires_a_file_from_every_rank(tmp_path: Path) -> None:
    save_dir = _flushed_save(tmp_path, 5, [2, 3])
    rank_file(save_dir, 1, 2).unlink()

    with pytest.raises(FileNotFoundError, match="holds 1 rank files"):
        merge_save_dir(save_dir)
    assert not is_merged(save_dir)
    assert rank_file(save_dir, 0, 2).is_file()


def test_a_checkpoint_is_complete_once_its_save_folder_is_merged(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "checkpoints/iter_000000005"
    save_dir = _flushed_save(tmp_path, 5, [1])
    assert not checkpoint_data_stats_complete(checkpoint_dir)

    merge_save_dir(save_dir)
    assert checkpoint_data_stats_complete(checkpoint_dir)
    assert not checkpoint_data_stats_complete(tmp_path / "checkpoints/iter_000000006")


def test_merge_entry_point_reports_failure_through_the_exit_code(tmp_path: Path) -> None:
    assert main([str(_flushed_save(tmp_path, 5, [1]))]) == 0
    assert main([str(tmp_path / "missing")]) == 1
    assert main([]) == 2


def test_a_sample_only_read_neither_writes_nor_discards_the_stats_history(tmp_path: Path) -> None:
    # A training run leaves a save folder behind; a re-sample (``trainer.sample_only``) in the same job directory
    # must write no rows and, on its checkpoint load, must not discard or prune that history.
    trained = _callback(tmp_path, skip_model_update=True)
    data_batch, _ = _batch()
    data_batch["labels"] = torch.tensor([[11, 12, -100, 13, -100], [21, -1, -1, -1, -1]])  # [B,T]
    data_batch["ignore_index"] = torch.tensor([-100, -1])  # [B]
    loss = torch.tensor(0.0)  # []
    trained.on_training_step_batch_end(object(), data_batch, {}, loss, iteration=4)
    _save(trained, 5)
    history = sorted(path.name for path in (tmp_path / "data_stats").iterdir())
    assert history

    read = _callback(tmp_path)
    read.config.trainer.sample_only = True
    assert not read.enabled
    read.on_load_checkpoint_end(object(), iteration=0, checkpoint_path=None)  # a from-scratch load would discard it
    read.on_training_step_batch_end(object(), data_batch, {}, loss, iteration=1)
    read.on_app_end()
    assert sorted(path.name for path in (tmp_path / "data_stats").iterdir()) == history

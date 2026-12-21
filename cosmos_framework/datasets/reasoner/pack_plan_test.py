# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import wandb

from cosmos_framework.callbacks.tokens_per_sec import VLMTokensPerSec
from cosmos_framework.datasets.reasoner import pack_plan_dataloader
from cosmos_framework.datasets.reasoner.pack_plan import PackPlanDataset
from cosmos_framework.trainer.pipelines.reasoner.config import ReasonerPipelineConfig
from cosmos_framework.trainer.pipelines.reasoner.pipeline import ReasonerPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture
def plan(tmp_path: Path) -> PackPlanDataset:
    # Two physical rows share a shard; the third begins the next shard.
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "format": "dpl.pack_plan_32k/1",
                "params": {"W": 6, "n_rows": 3, "rows_per_shard": 2},
                "shards": [{"name": "part0", "row_lo": 0}, {"name": "part1", "row_lo": 2}],
            }
        )
    )
    prefixes = [tmp_path / "left", tmp_path / "right"]
    (tmp_path / "prefixes.json").write_text(json.dumps([{"path": str(p)} for p in prefixes]))
    for prefix, values in zip(prefixes, ([99, 30, 2], [99, 20, 2, 30, 31, 32, 33, 34, 35, 36]), strict=True):
        Path(f"{prefix}.idx").write_bytes(struct.pack("<9sQBQQ", b"MMIDIDX\0\0", 1, 4, 1, 1))
        np.asarray(values, dtype="<i4").tofile(f"{prefix}.bin")

    # This is the on-disk v1 record, including fields unused by CE.
    layout = np.dtype(
        [
            ("doc", "<u4"),
            ("cache_doc", "<u4"),
            ("prefix", "<u2"),
            ("k", "<u2"),
            ("len", "<u2"),
            ("flags", "<u2"),
            ("tok", "<i8"),
            ("tc_unit", "<u4"),
            ("tc_row", "<u4"),
        ]
    )
    last_left = (0, 0, 0, 0, 2, 1, 1, 0, 0)
    last_right = (0, 0, 1, 0, 2, 1, 1, 0, 0)
    continues_right = (1, 1, 1, 0, 6, 0, 3, 0, 0)
    for name, counts, blocks in (
        ("part0", [1, 2], [last_right, last_left, last_right]),
        ("part1", [1], [continues_right]),
    ):
        np.save(tmp_path / f"{name}.nblocks.npy", np.asarray(counts, dtype="<u2"))
        np.save(tmp_path / f"{name}.blocks.npy", np.asarray(blocks, dtype=layout))
    return PackPlanDataset(tmp_path, pad_id=2)


def test_document_target_and_padding_have_different_supervision(plan: PackPlanDataset) -> None:
    sample = plan[1]
    # Two [content, EOD] documents, then padding. Input EOD becomes zero but its target remains EOD.
    assert sample["input_ids"].tolist() == [30, 0, 20, 0, 0, 0]
    assert sample["next_token_labels"].tolist() == [2, 20, 2, 0, 0, 0]
    assert sample["loss_mask"].tolist() == [True, False, True, False, False, False]
    assert sample["cu_seqlens"].tolist() == [0, 2, 6]
    assert sample["position_ids"].tolist() == [0, 1, 0, 1, 2, 3]
    assert sample["max_seqlen"].item() == 4


def test_throughput_counts_pack_content_before_padding(plan: PackPlanDataset, monkeypatch: pytest.MonkeyPatch) -> None:
    metrics: dict[str, float] = {}
    monkeypatch.setenv("COSMOS_VLM_TELEMETRY", "1")
    monkeypatch.setattr(wandb, "run", object())
    monkeypatch.setattr(wandb, "log", lambda payload, step: metrics.update(payload))

    loader = pack_plan_dataloader.build_pack_plan_dataloader(str(plan.plan_dir), pad_id=2, start_row=1)
    batch = next(iter(loader))
    pipeline = ReasonerPipeline.from_model(
        torch.nn.Identity(), config=ReasonerPipelineConfig(), hf_config=SimpleNamespace(model_type="qwen3_vl")
    )
    pipeline._prepare_true_packing(batch)
    callback = VLMTokensPerSec(every_n=1, hit_thres=0, barrier_after_run=False)
    callback.trainer = None
    loss = torch.tensor(0.0)  # []
    callback.on_training_step_batch_start(pipeline, batch, iteration=1)
    callback.on_training_step_batch_end(pipeline, batch, {}, loss, iteration=1)
    callback.on_training_step_end(pipeline, batch, {}, loss, iteration=1)

    # Two documents each contribute a token and EOD. The last two physical positions are padding.
    assert metrics["packing/mean_pack_length"] == 4
    assert metrics["packing/useful_util"] == pytest.approx(4 / 6)
    assert metrics["packing/rho_sup"] == pytest.approx(2 / 4)


def test_split_document_uses_next_corpus_token_at_last_position(plan: PackPlanDataset) -> None:
    sample = plan[2]
    assert sample["pack_row"].item() == 2
    assert sample["input_ids"].tolist() == [30, 31, 32, 33, 34, 35]
    assert sample["next_token_labels"].tolist() == [31, 32, 33, 34, 35, 36]
    assert sample["loss_mask"].all().item()


def test_loader_distributes_rows_without_padding_or_shifting_targets(
    plan: PackPlanDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    for rank, expected_targets in enumerate(([[2, -100, 2, -100, -100, -100]], [[31, 32, 33, 34, 35, 36]])):
        monkeypatch.setenv("RANK", str(rank))
        # With 3 rows, padding to equalize ranks would replay row 0 and train on it twice.
        assert len(pack_plan_dataloader.build_pack_plan_dataloader(str(plan.plan_dir), pad_id=2)) == 1
        (batch,) = pack_plan_dataloader.build_pack_plan_dataloader(str(plan.plan_dir), pad_id=2, start_row=1)
        assert batch["__key__"] == str(1 + rank)
        assert batch["next_token_labels"].tolist() == expected_targets
        # Attention includes all six physical positions, including positions with no CE target.
        assert batch["attention_mask"].all().item()
    # The training loop restarts exhausted loaders. An empty shard would loop forever.
    with pytest.raises(ValueError, match="full data-parallel microbatch"):
        pack_plan_dataloader.build_pack_plan_dataloader(str(plan.plan_dir), pad_id=2, start_row=2)


def test_short_validation_plan_repeats_all_packs_equally_across_ranks(
    plan: PackPlanDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "6")
    for rank in range(6):
        monkeypatch.setenv("RANK", str(rank))
        (batch,) = pack_plan_dataloader.build_pack_plan_dataloader(
            str(plan.plan_dir), pad_id=2, replicate_short_validation_plan=True
        )
        assert batch["__key__"] == str(rank % 3)
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "0")
    with pytest.raises(ValueError, match="must divide"):
        pack_plan_dataloader.build_pack_plan_dataloader(
            str(plan.plan_dir), pad_id=2, replicate_short_validation_plan=True
        )


@pytest.mark.parametrize("cp_size", [2, 4])
def test_cp_peers_read_the_same_ordered_pack_rows(
    plan: PackPlanDataset, cp_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reuse the two-row test shard three times. Starting at row 1 leaves five rows for two logical DP ranks.
    manifest_path = plan.plan_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["params"].update(n_rows=6, W=8)
    manifest["shards"] = [{"name": "part0", "row_lo": row} for row in (0, 2, 4)]
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setenv("WORLD_SIZE", str(2 * cp_size))
    for rank in range(2 * cp_size):
        monkeypatch.setenv("RANK", str(rank))
        loader = pack_plan_dataloader.build_pack_plan_dataloader(
            str(plan.plan_dir), pad_id=2, start_row=1, context_parallel_size=cp_size
        )
        batches = list(loader)
        assert [batch["__key__"] for batch in batches] == (["1", "3"] if rank < cp_size else ["2", "4"])
        assert all(batch["context_parallel_size"] == cp_size for batch in batches)


def test_training_horizon_excludes_incomplete_data_parallel_batches(
    plan: PackPlanDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    loader = pack_plan_dataloader.build_pack_plan_dataloader(str(plan.plan_dir), pad_id=2)

    # Three rows give two ranks one complete microbatch each.
    loader.validate_training_horizon(1)
    with pytest.raises(ValueError, match="pack plan"):
        loader.validate_training_horizon(2)


def test_repartition_with_the_same_global_batch_resumes_at_the_next_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    # Eight global row IDs suffice to check the cursor independently of token decoding.
    monkeypatch.setattr(pack_plan_dataloader, "PackPlanDataset", lambda *args, **kwargs: range(8))
    monkeypatch.setenv("WORLD_SIZE", "2")
    expected_rows = []
    for rank in range(2):
        monkeypatch.setenv("RANK", str(rank))
        loader = pack_plan_dataloader.build_pack_plan_dataloader("plan", pad_id=2)
        rows = iter(loader.sampler)
        next(rows)  # one completed update at DP2, accumulation 1
        expected_rows.append(next(rows))

    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    resumed = pack_plan_dataloader.build_pack_plan_dataloader("plan", pad_id=2)
    resumed.set_start_iteration(2)  # same update at DP1, accumulation 2
    rows = iter(resumed.sampler)
    assert [next(rows), next(rows)] == expected_rows == [2, 3]


def test_resume_reads_the_next_pack_batch(plan: PackPlanDataset) -> None:
    continuous = pack_plan_dataloader.build_pack_plan_dataloader(str(plan.plan_dir), pad_id=2, start_row=1)
    with torch.random.fork_rng(devices=[]):
        stream = iter(continuous)
        assert next(stream)["__key__"] == "1"
        checkpoint_rng = torch.get_rng_state()  # [rng_bytes]
        expected = next(stream)
        continuous_rng = torch.get_rng_state()  # [rng_bytes]

        resumed = pack_plan_dataloader.build_pack_plan_dataloader(str(plan.plan_dir), pad_id=2, start_row=1)
        torch.set_rng_state(checkpoint_rng)
        resumed.set_start_iteration(1)
        (actual,) = resumed
        assert torch.equal(torch.get_rng_state(), continuous_rng)
    assert actual["__key__"] == expected["__key__"] == "2"
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(actual[key], value), key
        else:
            assert actual[key] == value, key

    resumed.set_start_iteration(2)
    assert list(resumed) == []
    with pytest.raises(ValueError, match="pack plan"):
        resumed.set_start_iteration(3)


@pytest.mark.parametrize("cp_size", [2, 4])
def test_resume_seeks_logical_data_rank_rows_under_cp(
    plan: PackPlanDataset, cp_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = plan.plan_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["params"].update(n_rows=6, W=8)
    manifest["shards"] = [{"name": "part0", "row_lo": row} for row in (0, 2, 4)]
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setenv("WORLD_SIZE", str(2 * cp_size))
    for rank in range(2 * cp_size):
        monkeypatch.setenv("RANK", str(rank))
        loader = pack_plan_dataloader.build_pack_plan_dataloader(
            str(plan.plan_dir), pad_id=2, start_row=1, context_parallel_size=cp_size
        )
        # Each logical data rank owns two rows, regardless of the number of CP peers reading them.
        assert len(loader) == 2
        loader.set_start_iteration(1)
        assert [batch["__key__"] for batch in loader] == (["3"] if rank < cp_size else ["4"])
        loader.set_start_iteration(2)
        assert list(loader) == []
        with pytest.raises(ValueError, match="pack plan"):
            loader.set_start_iteration(3)

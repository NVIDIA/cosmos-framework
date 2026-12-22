# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Blender SFT recipe contracts; no dataset/model downloads."""

from __future__ import annotations

from pathlib import Path

import pytest

from cosmos_framework.configs.base.config import load_config
from cosmos_framework.posttrain.control.bind import bind_check
from cosmos_framework.posttrain.control.recipe import sft_manifest
from cosmos_framework.posttrain.entrypoints.sft import role_specs, validate_config
from cosmos_framework.posttrain.utils import object_store

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
_RECIPE = "cosmos_framework/posttrain/configs/sft_qwen3p8_27b_blender.py"
_DATA_ROOT = "s3://example-bucket/blender-whole-episode-qualified/"
_MEDIA_ROOT = ""


@pytest.fixture(autouse=True)
def offline_recipe_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("SFT_MEDIA_ROOT",):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SFT_DATA_ROOT", _DATA_ROOT)
    # A test fixture count, not a claim about an unpublished whole-episode dataset.
    monkeypatch.setenv("SFT_TRAIN_ROWS", "26624")
    monkeypatch.setenv("SFT_S3_CREDENTIALS", str(tmp_path / "gcs.json"))
    monkeypatch.setenv("SFT_MODEL_PATH", str(tmp_path / "official-model"))
    monkeypatch.setattr(object_store, "build_s3_client", lambda *args: pytest.fail("preflight must not access S3"))


def test_blender_preflight_defaults_and_identity(tmp_path: Path) -> None:
    config = load_config(_RECIPE, [])
    rl = validate_config(config)
    assert config.job.project == "cosmos3_reasoner"
    assert config.job.group == "qwen3p8_sft_blender_batch1"
    assert config.job.name == "whole_episode_dp16_seed42_3epoch_64k_constant_v001"
    assert config.job.wandb_mode == "online"
    assert config.model_hf.name_or_path == str(tmp_path / "official-model")
    assert rl.data.path == f"{_DATA_ROOT}train.jsonl"
    assert rl.validation.data.path == f"{_DATA_ROOT}validation.jsonl"
    assert rl.data.media_root == rl.validation.data.media_root == _MEDIA_ROOT
    assert rl.data.credentials == rl.validation.data.credentials == rl.upload.credentials == str(tmp_path / "gcs.json")
    assert rl.data.shuffle and not rl.validation.data.shuffle
    assert not rl.data.factory and not rl.validation.data.factory
    assert rl.resume == "auto" and rl.run_ts == ""  # only this new job's attempt may auto-resume
    bind_check(sft_manifest(role_specs(config))).raise_for_status()


@pytest.mark.parametrize("remote", [False, True], ids=["local", "s3"])
@pytest.mark.parametrize("override_media", [False, True], ids=["original-media", "override-media"])
def test_blender_data_and_media_environment_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remote: bool, override_media: bool
) -> None:
    data_root = "s3://example-bucket/blender-subset" if remote else str(tmp_path)
    media_root = "s3://example-bucket/original-media/" if remote else str(tmp_path / "images")
    monkeypatch.setenv("SFT_DATA_ROOT", data_root)
    if override_media:
        monkeypatch.setenv("SFT_MEDIA_ROOT", media_root)
    for split in ("train", "validation"):
        # Availability only: row semantics and media bytes are checked by source setup, not config preflight.
        (tmp_path / f"{split}.jsonl").write_text("{}\n")
    config = load_config(_RECIPE, [])
    rl = validate_config(config)
    assert rl.data.path == f"{data_root}/train.jsonl"
    assert rl.validation.data.path == f"{data_root}/validation.jsonl"
    assert rl.data.media_root == rl.validation.data.media_root == (media_root if override_media else _MEDIA_ROOT)
    assert config.model_hf.name_or_path == str(tmp_path / "official-model")
    assert rl.data.credentials == rl.validation.data.credentials == rl.upload.credentials == str(tmp_path / "gcs.json")


def test_blender_default_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SFT_S3_CREDENTIALS")
    rl = validate_config(load_config(_RECIPE, []))
    assert (
        rl.data.credentials
        == rl.validation.data.credentials
        == rl.upload.credentials
        == "credentials/<credential>.secret"
    )


def test_blender_three_epoch_sequence_processor_and_precision_contract() -> None:
    config = load_config(_RECIPE, [])
    rl = validate_config(config)
    # The recipe's DP16 topology: four four-GPU nodes.
    dp_world = 16
    assert rl.micro_batch_size == 1 and rl.grad_accum == 4
    updates, remainder = divmod(26624, dp_world * rl.micro_batch_size * rl.grad_accum)
    assert remainder == 0
    assert updates == 416 and rl.max_steps == 3 * updates == 1248
    assert config.model_hf.parallelism.dp_replicate == 1 and config.model_hf.parallelism.dp_shard == -1
    assert rl.seed == rl.validation.seed == 42
    assert rl.max_length == 65536 and rl.processor_kwargs == {}
    assert not rl.mask_think_opener and rl.serve_contract == "tools_no_prefill"
    assert rl.ce_backend == "fused" and rl.fused_ce_chunk_size == 1024
    assert config.model_hf.attn_impl == "sdpa" and config.model_hf.grad_ckpt
    assert rl.master_dtype == rl.reduce_dtype == "float32"
    assert rl.param_dtype == "bfloat16" and rl.mixed_precision_mode == "autocast"
    assert rl.optimizer.name == "adamw" and not rl.optimizer.train_keys
    assert rl.optimizer.lr == 1e-5 and rl.optimizer.weight_decay == 0.01 and rl.optimizer.grad_clip_norm == 1.0


@pytest.mark.parametrize("max_steps", [1248, 2], ids=["production", "short-smoke"])
def test_blender_warmup_then_constant_lr_under_short_smoke_override(max_steps: int) -> None:
    import torch

    from cosmos_framework.posttrain.config.build import build_sft_lr_scheduler

    rl = validate_config(load_config(_RECIPE, ["--", f"rl.max_steps={max_steps}"]))
    assert rl.max_steps == max_steps and rl.optimizer.warmup_steps == 38
    assert rl.lr_schedule.kind == "constant" and rl.lr_schedule.cycle_steps == 0
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=rl.optimizer.lr)
    scheduler = build_sft_lr_scheduler(optimizer, rl.optimizer, rl.lr_schedule, rl.max_steps)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(rl.optimizer.lr / rl.optimizer.warmup_steps)
    for step in range(rl.optimizer.warmup_steps - 1):
        optimizer.step()
        scheduler.step()
        assert optimizer.param_groups[0]["lr"] == pytest.approx(
            rl.optimizer.lr * (step + 2) / rl.optimizer.warmup_steps
        )
    assert optimizer.param_groups[0]["lr"] == pytest.approx(rl.optimizer.lr)
    for _ in range(1248):
        optimizer.step()
        scheduler.step()
        assert optimizer.param_groups[0]["lr"] == pytest.approx(rl.optimizer.lr)


def test_blender_validation_and_local_only_checkpoint_contract() -> None:
    rl = validate_config(load_config(_RECIPE, []))
    assert rl.validation.enabled and rl.validation.before_training
    assert rl.validation.every_steps == 500 and rl.validation.max_samples is None
    assert rl.validation.batch_size == 1
    assert rl.save_every == 500 and rl.checkpoint_format == "consolidated" and rl.save_async
    assert not rl.upload.enabled
    assert rl.checkpoint_store.backend == "local"
    assert rl.upload.bucket == "bucket"  # explicit opt-in keeps the existing destination
    assert rl.keep_model_last == 0 and rl.keep_optim_last == 1


def test_blender_checkpoint_archive_requires_explicit_opt_in() -> None:
    rl = validate_config(load_config(_RECIPE, ["--", "rl.upload.enabled=true"]))
    assert rl.upload.enabled and rl.checkpoint_store.backend == "local"


@pytest.mark.parametrize("rows", ["", "0", "63", "26686", "143882", "invalid"])
def test_blender_requires_verified_whole_episode_row_count(monkeypatch: pytest.MonkeyPatch, rows: str) -> None:
    monkeypatch.setenv("SFT_TRAIN_ROWS", rows)
    with pytest.raises(ValueError, match="newly qualified dataset"):
        load_config(_RECIPE, [])


def test_blender_requires_explicit_new_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SFT_DATA_ROOT")
    with pytest.raises(ValueError, match="newly qualified dataset"):
        load_config(_RECIPE, [])

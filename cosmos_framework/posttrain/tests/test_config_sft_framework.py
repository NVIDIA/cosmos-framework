# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""SFT config/entry loading must not depend on the frozen framework roots."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import attrs
import pytest
import torch

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
_ROOT = Path(__file__).resolve().parents[3]
_PROBE = r"""
import importlib.abc
import json
import sys
from typing import Any

roots = (
    "projects.cosmos3.cosmos3", "projects.cosmos3.vlm", "projects.cosmos3.utils",
    "projects.cosmos3.tokenizer", "cosmos3",
)
attempts: list[str] = []

class RejectLegacy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if any(fullname == root or fullname.startswith(root + ".") for root in roots):
            attempts.append(fullname)
            raise ModuleNotFoundError("Frozen dependency attempted: " + fullname, name=fullname)

sys.meta_path.insert(0, RejectLegacy())
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
rope_initializers = dict(ROPE_INIT_FUNCTIONS)
from cosmos_framework.configs.base.config import load_config
from cosmos_framework.configs.base.config import Config
from cosmos_framework.posttrain.config.config_sft import PosttrainSFTConfig
from cosmos_framework.posttrain.entrypoints import sft_framework

rows: dict[str, dict[str, object]] = {}
for recipe_path in sys.argv[1:]:
    config = load_config(recipe_path, [])
    assert isinstance(config, PosttrainSFTConfig) and isinstance(config, Config)
    assert config.defaults == ["_self_"]
    assert "cosmos_framework.configs.base.defaults.callbacks" not in sys.modules
    assert ROPE_INIT_FUNCTIONS == rope_initializers
    assert not attempts, attempts
    assert not any(name == root or name.startswith(root + ".") for name in sys.modules for root in roots)
    rows[recipe_path] = {"mro": [cls.__module__ for cls in type(config).__mro__], "algorithm": config.algorithm}
print(json.dumps(rows))
"""


def _isolate_attempts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from cosmos_framework.configs.core.config import JobConfig

    monkeypatch.setattr(JobConfig, "path_local", property(lambda job: str(tmp_path / job.path)))


_SFT_RECIPES = (
    "sft_qwen3_vl_framework",
    "sft_qwen3_vl_30b_framework",
    "sft_qwen3_vl_moe_native",
    "sft_qwen3p8_27b_multimodal",
)


@pytest.mark.parametrize("training", [False, True], ids=["config-only", "training"])
def test_sft_config_and_entry_load_without_frozen_imports(training: bool) -> None:
    # Batch all four SFT recipes inside one fresh interpreter per environment mode so each cold
    # import check runs once rather than eight times while keeping identical RejectLegacy isolation.
    env = {**os.environ, "COSMOS_TRAINING": str(int(training)), "COSMOS_INTERNAL": str(int(training))}
    recipe_paths = [f"cosmos_framework/posttrain/configs/{recipe}.py" for recipe in _SFT_RECIPES]
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, *recipe_paths],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    rows = json.loads(result.stdout.splitlines()[-1])
    assert set(rows) == set(recipe_paths)
    for recipe_path, row in rows.items():
        assert row["algorithm"] == "sft", recipe_path
        assert "cosmos_framework.configs.base.config" in row["mro"], recipe_path


def test_sft_root_defaults_are_independent_and_keep_backend_validation() -> None:
    from cosmos_framework.posttrain.config.config_sft import make_config

    first, second = make_config(), make_config()
    first.rl.optimizer.lr = 0.25
    first.model_hf.name_or_path = "first-model"
    assert second.rl.optimizer.lr != first.rl.optimizer.lr
    assert second.model_hf.name_or_path == ""
    with pytest.raises(ValueError, match="unknown model_backend"):
        attrs.evolve(second, model_backend="unknown")


def test_framework_recipe_refuses_checkpointed_master_weights() -> None:
    from cosmos_framework.posttrain.configs.sft_qwen3_vl_30b_framework import make_config
    from cosmos_framework.posttrain.integrations.framework_sft.assembly import validate_framework_recipe

    config = make_config()
    config.rl.optimizer.name = "fusedadam"
    config.rl.optimizer.checkpoint_master_weights = True
    with pytest.raises(ValueError, match="Framework SFT does not support optimizer.checkpoint_master_weights"):
        validate_framework_recipe(config)


@pytest.mark.parametrize("deterministic,benchmark", [(False, False), (False, True), (True, False)])
def test_framework_assembly_preserves_existing_sft_cudnn_backend(
    deterministic: bool, benchmark: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.posttrain.configs.sft_qwen3_vl_30b_framework import make_config
    from cosmos_framework.posttrain.integrations.framework_sft.assembly import make_trainer_config

    _isolate_attempts(monkeypatch, tmp_path)
    config = make_config()
    with torch.backends.cudnn.flags(deterministic=deterministic, benchmark=benchmark):
        execution = make_trainer_config(config, instantiate(config.rl))
    assert execution.trainer.cudnn.deterministic is deterministic
    assert execution.trainer.cudnn.benchmark is benchmark
    assert execution.trainer.cudnn is not config.trainer.cudnn


@pytest.mark.parametrize("accumulation", [1, 2, 4])
def test_framework_assembly_normalizes_only_accumulated_windows(
    accumulation: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.posttrain.configs.sft_qwen3_vl_30b_framework import make_config
    from cosmos_framework.posttrain.integrations.framework_sft.assembly import make_trainer_config

    _isolate_attempts(monkeypatch, tmp_path)
    config = make_config()
    config.rl.grad_accum = accumulation
    execution = make_trainer_config(config, instantiate(config.rl))
    assert execution.executor is not None
    assert execution.executor.config.policy.normalize_weighted_ce_over_accumulation_window is (accumulation > 1)


def test_framework_recipe_maps_save_async_onto_the_framework_async_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``rl.save_async`` selects the framework's asynchronous DCP mode, so the recipe default means background saves."""
    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.posttrain.configs.sft_qwen3p8_27b_multimodal import make_config
    from cosmos_framework.posttrain.integrations.framework_sft import assembly

    _isolate_attempts(monkeypatch, tmp_path)
    config = make_config()
    # Structural validation only: the recipe's data files are not needed to decide the checkpoint contract.
    monkeypatch.setattr(assembly, "validate_config", lambda cfg: instantiate(cfg.rl))
    for enabled in (True, False):
        config.rl.save_async = enabled
        rl = assembly.validate_framework_recipe(config)
        assert rl.save_async is enabled
        execution = assembly.make_trainer_config(config, rl)
        assert execution.checkpoint.dcp_async_mode_enabled is enabled
        assert execution.checkpoint.save_to_object_store.enabled is False


def test_framework_recipe_accepts_fused_ce_only_on_the_hf_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fused backend is the HF dense Qwen3.5 root binding; the native builders return logits only."""
    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.posttrain.configs.sft_qwen3_vl_30b_framework import make_config as make_native_config
    from cosmos_framework.posttrain.configs.sft_qwen3p8_27b_multimodal import make_config as make_hf_config
    from cosmos_framework.posttrain.integrations.framework_sft import assembly

    _isolate_attempts(monkeypatch, tmp_path)
    monkeypatch.setattr(assembly, "validate_config", lambda cfg: instantiate(cfg.rl))
    hf = make_hf_config()
    hf.rl.ce_backend = "fused"
    assert assembly.validate_framework_recipe(hf).ce_backend == "fused"
    native = make_native_config()
    native.rl.ce_backend = "fused"
    native.rl.moe_lbl_coeff = 0.0
    with pytest.raises(ValueError, match="requires model_backend='hf'"):
        assembly.validate_framework_recipe(native)


def test_framework_recipe_maps_object_store_primary_with_direct_mode_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``checkpoint_store.backend=object_store`` becomes framework direct DCP writes under the existing manager's rules."""
    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.posttrain.configs.sft_qwen3p8_27b_multimodal import make_config
    from cosmos_framework.posttrain.integrations.framework_sft import assembly

    _isolate_attempts(monkeypatch, tmp_path)
    config = make_config()
    config.rl.checkpoint_store.backend = "object_store"
    config.rl.checkpoint_store.bucket = "checkpoint-bucket"
    config.rl.checkpoint_store.credentials = "credentials/example.secret"
    config.rl.run_ts = "20260101000000"
    monkeypatch.setattr(assembly, "validate_config", lambda cfg: instantiate(cfg.rl))
    rl = assembly.validate_framework_recipe(config)
    assert assembly.uses_object_store(rl) and rl.keep_optim_last is None
    assert assembly.retention_counts(rl) == (0, 0)
    execution = assembly.make_trainer_config(config, rl, rl.run_ts)
    store = execution.checkpoint.save_to_object_store
    assert (store.enabled, store.bucket, store.credentials) == (True, "checkpoint-bucket", "credentials/example.secret")
    assert execution.checkpoint.load_from_object_store.enabled is False
    assert execution.checkpoint.save_on_train_end is True
    # The framework derives the key from the job path: the existing entry's empty-prefix layout.
    assert execution.job.path == f"{config.job.project}/{config.job.group}/{config.job.name}/20260101000000"

    config.rl.checkpoint_store.prefix = "custom/prefix"
    with pytest.raises(ValueError, match="leave rl.checkpoint_store.prefix empty"):
        assembly.validate_framework_recipe(config)
    config.rl.checkpoint_store.prefix = ""
    config.rl.upload.enabled = True
    with pytest.raises(ValueError, match="mutually exclusive with upload.enabled"):
        assembly.validate_framework_recipe(config)
    config.rl.upload.enabled = False
    config.rl.keep_model_last = 1
    with pytest.raises(ValueError, match="remote retention is unsupported"):
        assembly.validate_framework_recipe(config)
    config.rl.keep_model_last = 0
    config.rl.keep_optim_last = 2
    with pytest.raises(ValueError, match="remote retention is unsupported"):
        assembly.validate_framework_recipe(config)
    config.rl.keep_optim_last = 0
    assembly.validate_framework_recipe(config)


class _ListingClient:
    """boto3-shaped ``list_objects_v2`` over fixed common prefixes, paged to exercise continuation."""

    def __init__(self, prefixes: list[str]) -> None:
        self.prefixes = prefixes
        self.calls: list[dict[str, object]] = []

    def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
        self.calls.append(kwargs)
        page = 1 if kwargs.get("ContinuationToken") else 0
        items = self.prefixes[page::2]
        return {
            "CommonPrefixes": [{"Prefix": f"{kwargs['Prefix']}{name}/"} for name in items],
            "IsTruncated": page == 0 and len(self.prefixes) > 1,
            "NextContinuationToken": "next",
        }


def test_object_store_auto_resume_adopts_the_newest_remote_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A requeue without local attempt directories must continue the bucket's newest attempt, not mint a new one."""
    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.posttrain.configs.sft_qwen3p8_27b_multimodal import make_config
    from cosmos_framework.posttrain.integrations.framework_sft import assembly

    _isolate_attempts(monkeypatch, tmp_path)
    config = make_config()
    config.rl.checkpoint_store.backend = "object_store"
    config.rl.checkpoint_store.bucket = "checkpoint-bucket"
    config.rl.checkpoint_store.credentials = "credentials/example.secret"
    config.rl.resume = "auto"
    rl = instantiate(config.rl)
    client = _ListingClient(["20260101000000", "notes", "20260103000000", "20260102000000"])
    monkeypatch.setattr(assembly, "build_s3_client", lambda credentials: client)
    assert assembly.resolve_framework_run_ts(config, rl) == "20260103000000"
    assert client.calls[0]["Bucket"] == "checkpoint-bucket"
    assert client.calls[0]["Prefix"] == f"{config.job.project}/{config.job.group}/{config.job.name}/"
    assert client.calls[0]["Delimiter"] == "/" and len(client.calls) == 2
    # No remote attempt: the local rule applies (a fresh timestamp here, since nothing exists locally either).
    monkeypatch.setattr(assembly, "build_s3_client", lambda credentials: _ListingClient([]))
    assert re.fullmatch(r"\d{14}", assembly.resolve_framework_run_ts(config, rl))
    # resume=off never consults the bucket; an explicit run_ts wins over both.
    rl.resume = "off"
    monkeypatch.setattr(assembly, "build_s3_client", lambda credentials: pytest.fail("off must not list the bucket"))
    assert re.fullmatch(r"\d{14}", assembly.resolve_framework_run_ts(config, rl))
    rl.run_ts = "20260105000000"
    rl.resume = "auto"
    assert assembly.resolve_framework_run_ts(config, rl) == "20260105000000"


def test_remote_prefix_occupied_reads_one_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The attempt check that refuses to train from scratch over an archive needs a single listed key, no more."""
    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.posttrain.configs.sft_qwen3p8_27b_multimodal import make_config
    from cosmos_framework.posttrain.integrations.framework_sft import assembly

    config = make_config()
    config.rl.checkpoint_store.backend = "object_store"
    config.rl.checkpoint_store.bucket = "checkpoint-bucket"
    rl = instantiate(config.rl)
    calls: list[dict[str, object]] = []

    class Client:
        def __init__(self, count: int) -> None:
            self.count = count

        def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
            calls.append(kwargs)
            return {"KeyCount": self.count, "Contents": [{"Key": "x"}] * self.count}

    monkeypatch.setattr(assembly, "build_s3_client", lambda credentials: Client(1))
    assert assembly.remote_prefix_occupied(rl, "p/g/n/20260101000000/checkpoints/") is True
    assert calls[-1] == {"Bucket": "checkpoint-bucket", "Prefix": "p/g/n/20260101000000/checkpoints/", "MaxKeys": 1}
    monkeypatch.setattr(assembly, "build_s3_client", lambda credentials: Client(0))
    assert assembly.remote_prefix_occupied(rl, "p/g/n/20260101000000/checkpoints/") is False


def test_framework_recipe_refuses_the_run_emergency_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The termination save is the trainer's full end-of-training save, so ``run`` is refused like the PPO loops do."""
    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.posttrain.configs.sft_qwen3p8_27b_multimodal import make_config
    from cosmos_framework.posttrain.integrations.framework_sft import assembly

    _isolate_attempts(monkeypatch, tmp_path)
    config = make_config()
    monkeypatch.setattr(assembly, "validate_config", lambda cfg: instantiate(cfg.rl))
    assert assembly.validate_framework_recipe(config).emergency_checkpoint_components == "full"
    config.rl.emergency_checkpoint_components = "run"
    with pytest.raises(ValueError, match="emergency_checkpoint_components"):
        assembly.validate_framework_recipe(config)


def test_framework_recipe_refuses_an_explicit_trainer_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The standalone entry never reads ``rl.trainer_backend``; an explicit value is refused and points at the
    embedded ``entrypoints.sft`` route instead of being silently ignored."""
    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.posttrain.configs.sft_qwen3p8_27b_multimodal import make_config
    from cosmos_framework.posttrain.integrations.framework_sft import assembly

    _isolate_attempts(monkeypatch, tmp_path)
    config = make_config()
    monkeypatch.setattr(assembly, "validate_config", lambda cfg: instantiate(cfg.rl))
    assert assembly.validate_framework_recipe(config).trainer_backend == "posttrain"
    config.rl.trainer_backend = "framework"
    with pytest.raises(ValueError, match=r"entrypoints\.sft .*rl\.trainer_backend=framework"):
        assembly.validate_framework_recipe(config)


def test_framework_recipe_accepts_archive_and_retention_knobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Upload, keep_* and run_ts are lifecycle settings the framework entry now honors, not rejects."""
    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.posttrain.configs.sft_qwen3p8_27b_multimodal import make_config
    from cosmos_framework.posttrain.integrations.framework_sft import assembly

    _isolate_attempts(monkeypatch, tmp_path)
    config = make_config()
    config.rl.upload.enabled = True
    config.rl.upload.bucket = "checkpoint-bucket"
    config.rl.keep_model_last = 2
    config.rl.keep_optim_last = 1
    config.rl.run_ts = "20260101000000"
    monkeypatch.setattr(assembly, "validate_config", lambda cfg: instantiate(cfg.rl))
    rl = assembly.validate_framework_recipe(config)
    assert (rl.upload.enabled, rl.keep_model_last, rl.keep_optim_last, rl.run_ts) == (True, 2, 1, "20260101000000")


def test_retention_counts_follow_the_existing_local_store_default() -> None:
    """Unset keep_optim_last resolves to 1 as in the existing local checkpoint manager; explicit 0 keeps all."""
    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.posttrain.configs.sft_qwen3p8_27b_multimodal import make_config
    from cosmos_framework.posttrain.integrations.framework_sft.assembly import retention_counts

    rl = instantiate(make_config().rl)
    assert rl.keep_optim_last is None
    assert retention_counts(rl) == (0, 1)
    rl.keep_optim_last = 0
    assert retention_counts(rl) == (0, 0)
    rl.keep_optim_last = 3
    rl.keep_model_last = 2
    assert retention_counts(rl) == (2, 3)


def test_framework_run_ts_mirrors_the_existing_attempt_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fresh attempts mint a timestamp, auto resumes the newest attempt, explicit paths warm-load into a new one."""
    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.posttrain.configs.sft_qwen3p8_27b_multimodal import make_config
    from cosmos_framework.posttrain.integrations.framework_sft import assembly

    config = make_config()
    rl = instantiate(config.rl)
    assert assembly.name_dir(config) == assembly.make_trainer_config(config, rl).job.path_local
    _isolate_attempts(monkeypatch, tmp_path)
    name = Path(assembly.name_dir(config))
    assert name == tmp_path / config.job.project / config.job.group / config.job.name

    rl.resume = "off"
    fresh = assembly.resolve_framework_run_ts(config, rl)
    assert re.fullmatch(r"\d{14}", fresh)

    (name / "20260101000000" / "checkpoints").mkdir(parents=True)
    (name / "20260102000000" / "checkpoints").mkdir(parents=True)
    rl.resume = "auto"
    assert assembly.resolve_framework_run_ts(config, rl) == "20260102000000"

    rl.resume = str(name / "20260101000000" / "checkpoints" / "iter_000000001")
    explicit = assembly.resolve_framework_run_ts(config, rl)
    assert re.fullmatch(r"\d{14}", explicit) and explicit not in {"20260101000000", "20260102000000"}
    execution = assembly.make_trainer_config(config, rl, explicit)
    assert execution.checkpoint.load_path == rl.resume and execution.checkpoint.load_training_state is True
    assert execution.job.path_local == str(name / explicit)
    assert execution.job.path == f"{config.job.project}/{config.job.group}/{config.job.name}/{explicit}"

    rl.run_ts = "20260103000000"
    assert assembly.resolve_framework_run_ts(config, rl) == "20260103000000"
    assert assembly.upload_spec(execution.job, rl) is None
    rl.upload.enabled = True
    rl.upload.bucket = "checkpoint-bucket"
    rl.upload.prefix = ""
    rl.upload.credentials = "credentials/example.secret"
    spec = assembly.upload_spec(execution.job, rl)
    assert spec == {
        "bucket": "checkpoint-bucket",
        "prefix": f"{execution.job.path}/checkpoints",
        "credentials": "credentials/example.secret",
    }

    # A name directory that already holds the flat framework layout keeps it.
    rl.run_ts = ""
    rl.resume = "off"
    (name / "checkpoints").mkdir()
    assert assembly.resolve_framework_run_ts(config, rl) == ""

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

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from cosmos_framework.callbacks.tokenizer.uniae import wandb_util
from cosmos_framework.configs.core.config import JobConfig, ObjectStoreConfig
from cosmos_framework.runtime.launch.tokenizer_defaults import DEFAULT_TOKENIZER_WANDB_ENTITY

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def _make_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    project: str = "proj",
) -> JobConfig:
    monkeypatch.setenv("IMAGINAIRE_OUTPUT_ROOT", str(tmp_path))
    return JobConfig(project=project, group="grp", name="run")


def _make_checkpoint(
    *,
    load_path: str = "",
    load_training_state: bool = False,
    load_path_overrides_resume: bool = False,
    save_to_object_store: ObjectStoreConfig | None = None,
    load_from_object_store: ObjectStoreConfig | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        load_path=load_path,
        load_training_state=load_training_state,
        load_path_overrides_resume=load_path_overrides_resume,
        save_to_object_store=save_to_object_store or ObjectStoreConfig(),
        load_from_object_store=load_from_object_store or ObjectStoreConfig(),
    )


class _FakeObjectStore:
    def __init__(self) -> None:
        self.objects: dict[str, str] = {}

    def object_exists(self, key: str) -> bool:
        return key in self.objects

    def load_object(self, key: str, type: str) -> str:  # noqa: A002
        return self.objects[key]

    def save_object(self, content: str, key: str, type: str) -> None:  # noqa: A002
        self.objects[key] = content


class TestTokenizerWandbResume:
    def test_stale_wandb_id_without_checkpoint_does_not_resume(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        job = _make_job(tmp_path, monkeypatch)
        checkpoint = _make_checkpoint()
        path_local = Path(job.path_local)
        path_local.mkdir(parents=True, exist_ok=True)
        (path_local / "wandb_id.txt").write_text("stale-id\n")

        assert wandb_util._should_resume_wandb(job, checkpoint) is False

    def test_explicit_pre_checkpoint_retry_reuses_wandb_id(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        job = _make_job(tmp_path, monkeypatch)
        checkpoint = _make_checkpoint()
        monkeypatch.setenv(wandb_util.TOKENIZER_RESUME_WANDB_WITHOUT_CHECKPOINT_ENV, "1")

        assert wandb_util._should_resume_wandb(job, checkpoint) is True

    def test_local_latest_checkpoint_marker_enables_resume(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        job = _make_job(tmp_path, monkeypatch)
        checkpoint = _make_checkpoint()
        checkpoint_dir = Path(job.path_local) / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (checkpoint_dir / "latest_checkpoint.txt").write_text("iter_000000200.pt\n")

        checkpoint_file, backend = wandb_util._read_latest_checkpoint_reference(job, checkpoint)

        assert checkpoint_file == "iter_000000200.pt"
        assert backend == "local"
        assert wandb_util._should_resume_wandb(job, checkpoint) is True

    def test_explicit_training_state_resume_enables_wandb_resume_without_marker(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        job = _make_job(tmp_path, monkeypatch)
        checkpoint = _make_checkpoint(
            load_path="/tmp/iter_000000200.pt",
            load_training_state=True,
            load_path_overrides_resume=True,
        )

        assert wandb_util._should_resume_wandb(job, checkpoint) is True

    def test_explicit_weight_only_load_does_not_resume_wandb(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        job = _make_job(tmp_path, monkeypatch)
        checkpoint = _make_checkpoint(
            load_path="/tmp/pretrained.pt",
            load_training_state=False,
            load_path_overrides_resume=True,
        )

        assert wandb_util._should_resume_wandb(job, checkpoint) is False

    def test_missing_optional_resume_key_in_dictconfig_defaults_to_fresh_run(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        job = _make_job(tmp_path, monkeypatch)
        checkpoint = OmegaConf.create(
            {
                "load_path": "/tmp/pretrained.pt",
                "load_training_state": False,
                "load_from_object_store": {"enabled": False},
                "save_to_object_store": {"enabled": False},
            }
        )

        assert wandb_util._should_resume_wandb(job, checkpoint) is False

    def test_save_side_object_store_resume_reuses_existing_wandb_id(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        job = _make_job(tmp_path, monkeypatch)
        fake_object_store = _FakeObjectStore()

        def _build_object_store(_config: ObjectStoreConfig) -> _FakeObjectStore:
            return fake_object_store

        monkeypatch.setattr(wandb_util.object_store, "ObjectStore", _build_object_store)

        checkpoint = _make_checkpoint(
            save_to_object_store=ObjectStoreConfig(enabled=True, bucket="bucket", credentials="cred"),
            load_from_object_store=ObjectStoreConfig(enabled=False, bucket="bucket", credentials="cred"),
        )
        fake_object_store.save_object(
            "iter_000000200.pt\n",
            key=f"{job.path}/checkpoints/latest_checkpoint.txt",
            type="text",
        )
        fake_object_store.save_object("existing-id\n", key=f"{job.path}/wandb_id.txt", type="text")

        assert wandb_util._should_resume_wandb(job, checkpoint) is True
        assert wandb_util._read_wandb_id(job, checkpoint) == "existing-id"


class TestTokenizerWandbHealth:
    @pytest.mark.parametrize(
        ("entity_env", "expected_entity"),
        [(None, DEFAULT_TOKENIZER_WANDB_ENTITY), ("nvidia-dir", "nvidia-dir")],
    )
    @pytest.mark.parametrize(
        ("config_project", "expected_project"),
        [
            ("cosmos3_vfm", "cosmos3_generator"),
            ("cosmos3_tokenizer", "cosmos3_tokenizer"),
            ("uniae", "cosmos3_tokenizer"),
        ],
    )
    def test_init_wandb_writes_local_health_snapshot(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        entity_env: str | None,
        expected_entity: str,
        config_project: str,
        expected_project: str,
    ) -> None:
        job = _make_job(tmp_path, monkeypatch, project=config_project)
        checkpoint = _make_checkpoint()
        config = SimpleNamespace(job=job, checkpoint=checkpoint)
        config_yaml = Path(job.path_local) / "config.yaml"
        config_yaml.parent.mkdir(parents=True, exist_ok=True)
        config_yaml.write_text("{}\n", encoding="utf-8")

        class _FakeRun:
            url = f"https://wandb.ai/{expected_entity}/{expected_project}/runs/abc123"

        monkeypatch.setattr(wandb_util.distributed, "is_rank0", lambda: True)
        monkeypatch.setenv("TOKENIZER_WANDB_SYNC_INTERVAL_SECONDS", "120")
        monkeypatch.setenv("TOKENIZER_WANDB_SYNC_LOG", "/tmp/wandb_repeat_sync.log")
        monkeypatch.delenv("TOKENIZER_WANDB_ENTITY", raising=False)
        monkeypatch.delenv("TOKENIZER_WANDB_PROJECT", raising=False)
        if entity_env is None:
            monkeypatch.delenv("WANDB_ENTITY", raising=False)
        else:
            monkeypatch.setenv("WANDB_ENTITY", entity_env)
        monkeypatch.delenv("WANDB_PROJECT", raising=False)
        monkeypatch.setattr(wandb_util, "generate_id", lambda: "abc123")
        monkeypatch.setattr(wandb_util.LazyConfig, "save_yaml", lambda _config, _path: str(config_yaml))
        monkeypatch.setattr(wandb_util.easy_io, "load", lambda _path: {"hello": "world"})
        init_kwargs: dict[str, object] = {}

        def _fake_wandb_init(**kwargs: object) -> _FakeRun:
            init_kwargs.update(kwargs)
            return _FakeRun()

        monkeypatch.setattr(wandb_util.wandb, "init", _fake_wandb_init)

        wandb_util.init_wandb(config, model=object())

        assert init_kwargs["entity"] == expected_entity
        assert init_kwargs["project"] == expected_project
        assert job.project == config_project
        health_path = Path(job.path_local) / wandb_util.WANDB_HEALTH_FILENAME
        payload = json.loads(health_path.read_text(encoding="utf-8"))
        assert payload["run_id"] == "abc123"
        assert payload["run_url"] == f"https://wandb.ai/{expected_entity}/{expected_project}/runs/abc123"
        assert payload["native_status"] == "initialized"
        assert payload["fallback_sync_interval_seconds"] == 120
        assert payload["fallback_sync_log"] == "/tmp/wandb_repeat_sync.log"

    def test_init_wandb_tokenizer_routing_survives_generic_environment_rewrite(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        job = _make_job(tmp_path, monkeypatch, project="uniae")
        config = SimpleNamespace(job=job, checkpoint=_make_checkpoint())
        config_yaml = Path(job.path_local) / "config.yaml"
        config_yaml.parent.mkdir(parents=True, exist_ok=True)
        config_yaml.write_text("{}\n", encoding="utf-8")

        monkeypatch.setenv("TOKENIZER_WANDB_ENTITY", "cosmos-lab")
        monkeypatch.setenv("TOKENIZER_WANDB_PROJECT", "cosmos3_tokenizer")
        monkeypatch.setenv("WANDB_ENTITY", "hwinf_dcm")
        monkeypatch.setenv("WANDB_PROJECT", "cosmos-framework")
        monkeypatch.setattr(wandb_util.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(wandb_util, "generate_id", lambda: "abc123")
        monkeypatch.setattr(wandb_util.LazyConfig, "save_yaml", lambda _config, _path: str(config_yaml))
        monkeypatch.setattr(wandb_util.easy_io, "load", lambda _path: {})
        init_kwargs: dict[str, object] = {}

        class _FakeRun:
            entity = "cosmos-lab"
            url = "https://wandb.ai/cosmos-lab/cosmos3_tokenizer/runs/abc123"

        def _fake_wandb_init(**kwargs: object) -> _FakeRun:
            init_kwargs.update(kwargs)
            return _FakeRun()

        monkeypatch.setattr(wandb_util.wandb, "init", _fake_wandb_init)

        wandb_util.init_wandb(config, model=object())

        assert init_kwargs["entity"] == "cosmos-lab"
        assert init_kwargs["project"] == "cosmos3_tokenizer"

    def test_record_wandb_log_heartbeat_updates_step(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        job = _make_job(tmp_path, monkeypatch)
        checkpoint = _make_checkpoint()
        config = SimpleNamespace(job=job, checkpoint=checkpoint)

        monkeypatch.setattr(wandb_util.distributed, "is_rank0", lambda: True)
        wandb_util._write_wandb_health(job, native_status="initialized", run_id="abc123")

        wandb_util.record_wandb_log_heartbeat(config, iteration=42)

        health_path = Path(job.path_local) / wandb_util.WANDB_HEALTH_FILENAME
        payload = json.loads(health_path.read_text(encoding="utf-8"))
        assert payload["native_status"] == "logging"
        assert payload["last_native_log_step"] == 42
        assert payload["run_id"] == "abc123"

    def test_read_sync_interval_seconds_ignores_invalid_values(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("TOKENIZER_WANDB_SYNC_INTERVAL_SECONDS", "not-an-int")

        assert wandb_util._read_sync_interval_seconds() is None

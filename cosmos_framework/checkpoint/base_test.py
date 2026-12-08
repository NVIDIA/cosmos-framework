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

"""L0 tests for ``AbstractCheckpointer.has_resumable_checkpoint`` and ``poll_async_save``.

Run with::

    PYTHONPATH=. pytest cosmos_framework/checkpoint/base_test.py -v
"""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import cosmos_framework.checkpoint.dcp as base_module
from cosmos_framework.checkpoint.dcp import AbstractCheckpointer
from cosmos_framework.checkpoint.serialization import Checkpointer as LegacyCheckpointer
from cosmos_framework.configs.core.config import CheckpointConfig, JobConfig, ObjectStoreConfig
from cosmos_framework.contracts.state import ModelStatePort

_CHECKPOINT_KEYS = ["model", "optim", "scheduler", "trainer", "dataloader"]
_CHECKPOINT_KEY_SET = set(_CHECKPOINT_KEYS)


class _StubCheckpointer(AbstractCheckpointer):
    """Concrete stub: satisfies the abstract API without doing I/O on save/load."""

    def save(
        self,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int,
    ) -> None:
        return

    def load(
        self,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        grad_scaler: torch.amp.GradScaler | None = None,
    ) -> int:
        return 0


@pytest.fixture
def local_checkpointer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _StubCheckpointer:
    """Local-fs checkpointer with both object stores disabled, output rooted at ``tmp_path``."""
    monkeypatch.setenv("IMAGINAIRE_OUTPUT_ROOT", str(tmp_path))
    object_store = ObjectStoreConfig(enabled=False)
    return _StubCheckpointer(
        config_checkpoint=CheckpointConfig(
            save_to_object_store=object_store,
            load_from_object_store=object_store,
        ),
        config_job=JobConfig(project="p", group="g", name="n"),
    )


@pytest.mark.L0
def test_filter_resume_keys_applies_exclusions_only_to_warm_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMAGINAIRE_OUTPUT_ROOT", str(tmp_path))
    checkpointer = _StubCheckpointer(
        config_checkpoint=CheckpointConfig(
            keys_not_to_resume=["dataloader"],
        ),
        config_job=JobConfig(project="p", group="g", name="n"),
    )

    warm_start = checkpointer._warm_start_load_source("warm-start")
    same_job = checkpointer._same_job_load_source("same-job")
    assert checkpointer._filter_resume_keys(_CHECKPOINT_KEY_SET, _CHECKPOINT_KEYS, warm_start) == {
        "model",
        "optim",
        "scheduler",
        "trainer",
    }
    assert checkpointer._filter_resume_keys(_CHECKPOINT_KEY_SET, _CHECKPOINT_KEYS, same_job) == _CHECKPOINT_KEY_SET


@pytest.mark.L0
def test_has_resumable_checkpoint_false_when_no_latest_file(local_checkpointer: _StubCheckpointer) -> None:
    assert local_checkpointer.has_resumable_checkpoint() is False


@pytest.mark.L0
def test_has_resumable_checkpoint_true_when_latest_file_present(local_checkpointer: _StubCheckpointer) -> None:
    save_dir = Path(local_checkpointer.save_dirname)
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "latest_checkpoint.txt").write_text("iter_000010000\n")
    assert local_checkpointer.has_resumable_checkpoint() is True


@pytest.mark.L0
def test_has_resumable_checkpoint_true_for_iter_zero_marker(local_checkpointer: _StubCheckpointer) -> None:
    """``save_zero_checkpoint`` writes ``iter_000000000``; the predicate must treat it as resumable."""
    save_dir = Path(local_checkpointer.save_dirname)
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "latest_checkpoint.txt").write_text("iter_000000000\n")
    assert local_checkpointer.has_resumable_checkpoint() is True


@pytest.mark.L0
def test_has_resumable_checkpoint_reads_save_bucket_when_load_bucket_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Warm-start load bucket != save bucket must still find same-job latest_checkpoint.txt."""
    monkeypatch.setenv("IMAGINAIRE_OUTPUT_ROOT", str(tmp_path))
    save_store = ObjectStoreConfig(enabled=True, credentials="credentials/save.secret", bucket="save-bucket")
    load_store = ObjectStoreConfig(enabled=True, credentials="credentials/load.secret", bucket="load-bucket")

    with patch.object(base_module.easy_io, "set_s3_backend"):
        checkpointer = _StubCheckpointer(
            config_checkpoint=CheckpointConfig(
                save_to_object_store=save_store,
                load_from_object_store=load_store,
            ),
            config_job=JobConfig(project="p", group="g", name="n"),
        )

    assert checkpointer.save_dirname != checkpointer.load_dirname
    assert checkpointer.save_dirname.endswith("p/g/n/checkpoints")
    assert "save-bucket" in checkpointer.save_dirname
    assert "load-bucket" in checkpointer.load_dirname

    latest_path = f"{checkpointer.save_dirname}/latest_checkpoint.txt"

    def _exists(path: str, backend_key: str | None = None) -> bool:
        assert backend_key == checkpointer.save_s3_backend_key
        return path == latest_path

    def _load(path: str, backend_key: str | None = None) -> str:
        assert backend_key == checkpointer.save_s3_backend_key
        assert path == latest_path
        return "iter_000000500\n"

    with (
        patch.object(base_module.easy_io, "exists", side_effect=_exists),
        patch.object(base_module.easy_io, "load", side_effect=_load),
    ):
        assert checkpointer.has_resumable_checkpoint() is True
        assert checkpointer._read_latest_checkpoint_file() == "iter_000000500"

    same_job = checkpointer._same_job_load_source(checkpointer.save_dirname)
    warm_start = checkpointer._warm_start_load_source(checkpointer.load_dirname)
    assert same_job.backend_key == checkpointer.save_s3_backend_key
    assert warm_start.backend_key == checkpointer.load_s3_backend_key
    assert same_job.object_store.credentials == "credentials/save.secret"
    assert warm_start.object_store.credentials == "credentials/load.secret"
    assert same_job.same_job_resume is True
    assert same_job.uses_object_store is True
    assert warm_start.warm_start is True
    assert warm_start.uses_object_store is True

    with patch.object(base_module.easy_io, "exists", return_value=True) as exists:
        checkpointer._check_checkpoint_exists(same_job)
        exists.assert_called_once_with(same_job.path, backend_key=checkpointer.save_s3_backend_key)


@pytest.mark.L0
def test_object_store_load_path_bypasses_public_checkpoint_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured object-store backend resolves relative DCP paths itself."""
    monkeypatch.setattr(base_module, "INTERNAL", False)
    object_store = ObjectStoreConfig(
        enabled=True,
        credentials="credentials/object_store.secret",
        bucket="checkpoint-bucket",
    )
    load_path = "project/group/run/checkpoints/iter_000000005"

    with (
        patch("cosmos_framework.checkpoint.loading.download_checkpoint_v2") as download_checkpoint,
        patch.object(base_module.easy_io, "set_s3_backend"),
    ):
        checkpointer = _StubCheckpointer(
            config_checkpoint=CheckpointConfig(
                load_path=load_path,
                load_from_object_store=object_store,
            ),
            config_job=JobConfig(project="p", group="g", name="n"),
        )

    assert checkpointer.load_path == load_path
    download_checkpoint.assert_not_called()


@pytest.mark.L0
def test_poll_async_save_defaults_to_a_noop(local_checkpointer: _StubCheckpointer) -> None:
    """A checkpointer with nothing in flight must still tolerate the per-step call."""
    assert local_checkpointer.poll_async_save() is None


@pytest.mark.L0
def test_legacy_checkpointer_also_exposes_the_poll_hook() -> None:
    """``cosmos_framework.checkpoint.serialization.Checkpointer`` predates ``AbstractCheckpointer`` and does
    not inherit from it, yet it is what the trainer builds when ``checkpoint.type`` is unset --
    so the per-step call would fail on the default configuration without its own no-op.
    """
    # Built without __init__, which would open object-store backends this assertion does not need.
    assert object.__new__(LegacyCheckpointer).poll_async_save() is None

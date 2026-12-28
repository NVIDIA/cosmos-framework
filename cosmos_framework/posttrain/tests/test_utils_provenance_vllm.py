# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""L0 CPU tests for the vLLM config record in `utils/provenance.py`.

The record lands in ``vllm_config.<role>.<attempt>.json`` beside ``provenance.<attempt>.json`` (in-process stamp, or
the `attempt_env` hand-off in a worker process), is logged once at INFO when no attempt is known, and never raises.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.posttrain.utils import provenance
from cosmos_framework.posttrain.utils.provenance import (
    PROVENANCE_ATTEMPT_ENV,
    PROVENANCE_DIR_ENV,
    attempt_env,
    stamp_provenance,
    stamp_vllm_config,
    vllm_config_target,
)


@dataclasses.dataclass
class _ModelConfig:
    model: str = "Qwen/Qwen3-0.6B"
    max_model_len: int = 4096


@dataclasses.dataclass
class _VllmConfig:
    model_config: _ModelConfig = dataclasses.field(default_factory=_ModelConfig)


def _engine() -> Any:
    """The `vllm.LLM` surface the record reads: ``llm_engine.vllm_config``."""
    return SimpleNamespace(llm_engine=SimpleNamespace(vllm_config=_VllmConfig()))


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def messages(self, level: int) -> list[str]:
        return [record.getMessage() for record in self.records if record.levelno == level]


@pytest.fixture
def lead_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh lead process: no stamped attempt, no hand-off env, rank 0 of replica 0."""
    monkeypatch.setattr(provenance._StampedAttempt, "out_dir", None)
    monkeypatch.setattr(provenance._StampedAttempt, "attempt", None)
    for key in (PROVENANCE_DIR_ENV, PROVENANCE_ATTEMPT_ENV, "POSTTRAIN_REPLICA_INDEX"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RANK", "0")


@pytest.mark.L0
@pytest.mark.CPU
def test_stamp_vllm_config_files_the_record_beside_the_stamped_attempt(tmp_path: Path, lead_process: None) -> None:
    out = tmp_path / "run"
    assert vllm_config_target() is None and attempt_env() == {}
    stamp_provenance(str(out), record={"attempt_ts": "20261026120000", "tree_hash": None})
    assert attempt_env() == {PROVENANCE_DIR_ENV: str(out), PROVENANCE_ATTEMPT_ENV: "20261026120000"}

    record = stamp_vllm_config("rollout", _engine(), sampling={"temperature": 1.0, "max_tokens": 4})
    assert record is not None and record["attempt"] == "20261026120000"
    assert json.loads((out / "vllm_config.rollout.20261026120000.json").read_text()) == record

    # A worker process holds no stamp of its own; the `attempt_env` hand-off names the attempt there.
    worker_out = tmp_path / "worker-run"
    provenance._StampedAttempt.out_dir = None
    provenance._StampedAttempt.attempt = None
    with pytest.MonkeyPatch.context() as env:
        env.setenv(PROVENANCE_DIR_ENV, str(worker_out))
        env.setenv(PROVENANCE_ATTEMPT_ENV, "20261026130000")
        stamp_vllm_config("teacher", _engine())
    assert [child.name for child in worker_out.iterdir()] == ["vllm_config.teacher.20261026130000.json"]


@pytest.mark.L0
@pytest.mark.CPU
def test_stamp_vllm_config_never_raises_and_falls_back_to_one_info_line(
    tmp_path: Path, lead_process: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_records = _Records()
    provenance.logger.addHandler(log_records)
    try:
        # No known attempt (a Ray actor the entry handed nothing): the JSON goes to the log once, at INFO.
        prefix = "vllm_config[rollout] "
        record = stamp_vllm_config("rollout", _engine())
        infos = log_records.messages(logging.INFO)
        assert record is not None and "attempt" not in record
        assert len(infos) == 1 and json.loads(infos[0][len(prefix) :]) == record

        # An unwritable run directory degrades to a warning plus the same INFO line.
        blocker = tmp_path / "file"
        blocker.write_text("")
        monkeypatch.setenv(PROVENANCE_DIR_ENV, str(blocker / "run"))
        monkeypatch.setenv(PROVENANCE_ATTEMPT_ENV, "20261026120000")
        log_records.records.clear()
        assert stamp_vllm_config("rollout", _engine()) is not None
        assert any("not written under" in message for message in log_records.messages(logging.WARNING))

        # An engine whose accessor raises is a warning and None.
        class _BrokenEngine:
            @property
            def vllm_config(self) -> Any:
                raise RuntimeError("engine is shutting down")

        log_records.records.clear()
        assert stamp_vllm_config("rollout", _BrokenEngine()) is None
        assert log_records.messages(logging.WARNING) == [
            "vllm_config[rollout]: not recorded (RuntimeError: engine is shutting down); continuing"
        ]
    finally:
        provenance.logger.removeHandler(log_records)

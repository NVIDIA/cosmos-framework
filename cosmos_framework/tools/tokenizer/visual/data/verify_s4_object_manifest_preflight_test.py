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

"""Tests for the S4 fixed-prefix object-manifest preflight."""

from __future__ import annotations  # noqa: I001

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.data.tokenizer.visual.object_identity import PinnedObjectIdentityManifest
from cosmos_framework.tools.tokenizer.visual.data import finalize_s4_object_manifest as finalizer
from cosmos_framework.tools.tokenizer.visual.data import (
    verify_s4_object_manifest_preflight as verifier,
)
from cosmos_framework.tools.tokenizer.visual.data.finalize_s4_object_manifest import (
    _consume_microsteps,
    _shutdown_dataloader_tree,
)

pytestmark = [pytest.mark.L1]

_TEST_CONFIG_PATH = "projects/cosmos3/tokenizer/uniae/configs/experiment/debug/control.py"
_TEST_TASK_PATTERN = (
    "image_vqa_p16",
    "video_rec_p16",
    "image_vqa_p16",
    "image_rec_p16",
    "image_vqa_p16",
    "video_rec_p16",
    "image_vqa_p16",
    "image_rec_p16",
    "image_vqa_p16",
    "image_vqa_p16",
    "image_vqa_p16",
    "video_rec_p16",
    "image_vqa_p16",
    "image_rec_p16",
    "image_vqa_p16",
    "video_rec_p16",
    "image_vqa_p16",
    "image_rec_p16",
    "image_vqa_p16",
    "image_vqa_p16",
)
_TEST_TASK_COUNTS = {"image_rec_p16": 160, "image_vqa_p16": 480, "video_rec_p16": 160}


def _test_config() -> SimpleNamespace:
    """Return one minimal staged config carrying the production task cycle."""
    return SimpleNamespace(
        dataloader_train={"pattern": list(_TEST_TASK_PATTERN)},
        trainer=SimpleNamespace(seed=42),
    )


def _test_config_sha256() -> str:
    """Return the digest expected from the minimal staged config."""
    config = _test_config()
    return finalizer.s4_manifest_config_sha256(
        config_path=_TEST_CONFIG_PATH,
        dataloader_train=config.dataloader_train,
        seed=config.trainer.seed,
    )


class _FakeLeaf:
    """Minimal reset-aware leaf loader used by nested shutdown tests."""

    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        """Record one synchronous shutdown."""
        self.reset_calls += 1


class _FakeLoader:
    """Deterministic nested loader with privacy-safe task labels."""

    def __init__(self, batches: list[dict[str, Any]], children: dict[str, Any] | None = None) -> None:
        self.batches = iter(batches)
        self.dataloaders = {} if children is None else children
        self.reset_calls = 0

    def __iter__(self) -> _FakeLoader:
        """Return this finite test iterator."""
        return self

    def __next__(self) -> dict[str, Any]:
        """Return the next synthetic task batch."""
        return next(self.batches)

    def reset(self) -> None:
        """Record one synchronous shutdown."""
        self.reset_calls += 1


def test_consume_microsteps_counts_tasks_and_shuts_nested_loaders() -> None:
    """Preflight must consume exact work and synchronously stop nested workers."""
    leaf = _FakeLeaf()
    child = _FakeLoader([], children={"leaf": leaf})
    loader = _FakeLoader(
        [
            {"task_type": "vqa"},
            {"task_type": "reconstruction"},
            {"task_type": "vqa"},
        ],
        children={"child": child},
    )

    counts = _consume_microsteps(loader, 3)

    assert counts == {"reconstruction": 1, "vqa": 2}
    assert loader.reset_calls == 1
    assert child.reset_calls == 1
    assert leaf.reset_calls == 1


def test_consume_microsteps_enforces_exact_production_cycle() -> None:
    """Equal aggregate counts must not conceal a reordered task schedule."""
    loader = _FakeLoader([{"task_type": "image"}, {"task_type": "vqa"}])
    with pytest.raises(RuntimeError, match="task cycle mismatch at microstep 0"):
        _consume_microsteps(loader, 2, expected_task_pattern=("vqa", "image"))


def test_expected_schedule_derives_complete_800_step_mix_from_config() -> None:
    """The fixed prefix must cover forty exact production cycles."""
    task_pattern, task_counts = finalizer.expected_s4_task_schedule(
        _test_config().dataloader_train,
        total_microsteps=800,
    )
    assert task_pattern == _TEST_TASK_PATTERN
    assert task_counts == _TEST_TASK_COUNTS


def test_expected_schedule_uses_bounded_prefix_of_full_run_curriculum() -> None:
    """Manifest preflight should support a materialized curriculum longer than its probe."""
    curriculum = ["vqa", "image", "caption", "video"] * 250
    config = SimpleNamespace(
        dataloader_train={"pattern": curriculum},
        trainer=SimpleNamespace(seed=42),
    )

    task_pattern, task_counts = finalizer.expected_s4_task_schedule(
        config.dataloader_train,
        total_microsteps=80,
    )

    assert task_pattern == tuple(curriculum[:80])
    assert task_counts == {"caption": 20, "image": 20, "video": 20, "vqa": 20}


def test_consume_microsteps_shuts_down_after_loader_failure() -> None:
    """A failed preflight must stop workers without publishing a finalized manifest."""
    loader = _FakeLoader([{"task_type": "vqa"}])

    with pytest.raises(StopIteration):
        _consume_microsteps(loader, 2)

    assert loader.reset_calls == 1


@pytest.mark.parametrize("microsteps", [True, 0, -1, 1.5, "1"])
def test_consume_microsteps_rejects_invalid_counts(microsteps: object) -> None:
    """Preflight work counts must use strict positive integer semantics."""
    with pytest.raises(ValueError, match="positive integer"):
        _consume_microsteps(_FakeLoader([]), microsteps)  # type: ignore[arg-type]


def test_shutdown_dataloader_tree_ignores_nonloader_objects() -> None:
    """Recursive cleanup should be safe for inert wrapper leaves."""
    _shutdown_dataloader_tree(object())


def test_cpu_process_group_uses_gloo_without_cuda_initialization(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU manifest population must never initialize NCCL or a CUDA context."""
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(finalizer.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(finalizer.dist, "init_process_group", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setenv("TOKENIZER_S4_PREFLIGHT_GLOO_TIMEOUT_SECONDS", "321")

    finalizer._initialize_cpu_process_group()

    assert calls == [{"backend": "gloo", "init_method": "env://", "timeout": timedelta(seconds=321)}]


def test_staged_source_provenance_checks_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workers must verify the launcher's staged commit metadata themselves."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "git_commit.txt").write_text(f"{'a' * 40}\n", encoding="utf-8")
    finalizer.verify_staged_source_provenance(expected_commit="a" * 40)

    (tmp_path / "git_commit.txt").write_text(f"{'b' * 40}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="staged source commit mismatch"):
        finalizer.verify_staged_source_provenance(expected_commit="a" * 40)


def _write_test_receipt(
    root: Path,
    *,
    source_commit: str = "a" * 40,
    config_sha256: str | None = None,
    cpu_job_id: str = "122",
) -> tuple[PinnedObjectIdentityManifest, dict[str, object]]:
    """Finalize an empty manifest and publish one valid world-16 receipt."""
    config_sha256 = _test_config_sha256() if config_sha256 is None else config_sha256
    manifest = PinnedObjectIdentityManifest(root)
    snapshot = manifest.finalize()
    payload: dict[str, object] = {
        "config": _TEST_CONFIG_PATH,
        "config_sha256": config_sha256,
        "expected_nodes": 4,
        "expected_task_counts": _TEST_TASK_COUNTS,
        "expected_tasks_per_node": 4,
        "format": finalizer.S4_MANIFEST_PREFLIGHT_RECEIPT_FORMAT,
        "lookahead_microsteps": 100,
        "manifest_id": manifest.manifest_id,
        "microsteps": 700,
        "rank_task_counts": [_TEST_TASK_COUNTS for _ in range(16)],
        "slurm_job_id": cpu_job_id,
        "snapshot": snapshot.to_dict(),
        "source_git_commit": source_commit,
        "task_pattern": list(_TEST_TASK_PATTERN),
        "total_microsteps": 800,
        "world_size": 16,
    }
    finalizer._publish_preflight_receipt(manifest, payload)
    return manifest, payload


def test_receipt_publication_is_atomic_private_and_single_writer(tmp_path: Path) -> None:
    """Receipt readers must never observe a partial or overwritten payload."""
    manifest, payload = _write_test_receipt(tmp_path / "manifest")
    receipt_path = manifest.root / finalizer.S4_MANIFEST_PREFLIGHT_RECEIPT_FILENAME
    assert receipt_path.stat().st_mode & 0o777 == 0o600
    assert not tuple(manifest.root.glob(".pending-s4-preflight-*"))
    with pytest.raises(RuntimeError, match="already exists"):
        finalizer._publish_preflight_receipt(manifest, payload)


def _configure_gpu_verifier_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configure exact source, dependency, and world-16 GPU topology evidence."""
    monkeypatch.setenv(finalizer.S4_MANIFEST_PREFLIGHT_SOURCE_COMMIT_ENV, "a" * 40)
    monkeypatch.setenv(finalizer.S4_MANIFEST_PREFLIGHT_CONFIG_SHA256_ENV, _test_config_sha256())
    monkeypatch.setenv(verifier.S4_MANIFEST_PREFLIGHT_JOB_ID_ENV, "122")
    monkeypatch.setenv("SLURM_NNODES", "4")
    monkeypatch.setenv("SLURM_NTASKS_PER_NODE", "4")
    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setattr(verifier, "load_config", lambda *_args, **_kwargs: _test_config())
    monkeypatch.setattr(verifier, "verify_staged_source_provenance", lambda **_kwargs: None)


def _verify_test_receipt(root: Path) -> object:
    """Run the exact GPU receipt-validation contract used by the launcher."""
    return verifier.verify_preflight_receipt(
        manifest_root=str(root),
        config=_TEST_CONFIG_PATH,
        microsteps=700,
        lookahead_microsteps=100,
        expected_world_size=16,
        expected_nodes=4,
        expected_tasks_per_node=4,
    )


def test_gpu_verifier_accepts_exact_cpu_receipt_and_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A matching source/config/root/dependency/snapshot contract must pass."""
    manifest, _payload = _write_test_receipt(tmp_path / "manifest")
    _configure_gpu_verifier_environment(monkeypatch)

    assert _verify_test_receipt(manifest.root) == manifest.validate_finalized()


def test_gpu_verifier_recomputes_staged_config_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A changed staged config must not inherit the submitter's expected digest."""
    manifest, _payload = _write_test_receipt(tmp_path / "manifest")
    _configure_gpu_verifier_environment(monkeypatch)
    changed_config = _test_config()
    changed_config.trainer.seed = 43
    monkeypatch.setattr(verifier, "load_config", lambda *_args, **_kwargs: changed_config)

    with pytest.raises(RuntimeError, match="staged manifest configuration digest mismatch"):
        _verify_test_receipt(manifest.root)


@pytest.mark.parametrize(
    ("environment_name", "value", "match"),
    [
        (finalizer.S4_MANIFEST_PREFLIGHT_SOURCE_COMMIT_ENV, "c" * 40, "source_git_commit mismatch"),
        (finalizer.S4_MANIFEST_PREFLIGHT_CONFIG_SHA256_ENV, "c" * 64, "config_sha256 mismatch"),
        (verifier.S4_MANIFEST_PREFLIGHT_JOB_ID_ENV, "999", "slurm_job_id mismatch"),
        ("WORLD_SIZE", "8", "topology"),
    ],
)
def test_gpu_verifier_rejects_provenance_dependency_and_topology_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    environment_name: str,
    value: str,
    match: str,
) -> None:
    """Any cross-job identity or topology mismatch must fail closed."""
    manifest, _payload = _write_test_receipt(tmp_path / "manifest")
    _configure_gpu_verifier_environment(monkeypatch)
    monkeypatch.setenv(environment_name, value)

    with pytest.raises(RuntimeError, match=match):
        _verify_test_receipt(manifest.root)


def test_gpu_verifier_rejects_missing_or_mismatched_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The GPU job must not run without the immutable CPU receipt and snapshot."""
    manifest = PinnedObjectIdentityManifest(tmp_path / "missing")
    manifest.finalize()
    _configure_gpu_verifier_environment(monkeypatch)
    with pytest.raises(RuntimeError, match="receipt is missing"):
        _verify_test_receipt(manifest.root)

    manifest, payload = _write_test_receipt(tmp_path / "mismatch")
    payload["snapshot"] = {"content_sha256": "c" * 64, "entry_count": 0}
    receipt_path = manifest.root / finalizer.S4_MANIFEST_PREFLIGHT_RECEIPT_FILENAME
    receipt_path.write_text(json.dumps(payload), encoding="utf-8")
    receipt_path.chmod(0o600)
    with pytest.raises(RuntimeError, match="snapshot does not match"):
        _verify_test_receipt(manifest.root)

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

"""Tests for the privacy-safe S4 training-resume verifier."""

from __future__ import annotations  # noqa: I001

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from cosmos_framework.callbacks.tokenizer.uniae.dataloader_state import SAMPLE_KEY_TRACE_LOG_PREFIX
from cosmos_framework.tools.tokenizer.visual import verify_s4_training_resume as verifier

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


@pytest.fixture(autouse=True)
def _strict_resume_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide the explicit committed source and finalized manifest required by the verifier."""
    manifest_root = tmp_path / "object_identity_manifest"
    manifest_root.mkdir()
    finalized_path = manifest_root / "finalized.json"
    finalized_path.write_text('{"snapshot_sha256":"' + "c" * 64 + '"}\n', encoding="utf-8")
    monkeypatch.setenv("TOKENIZER_SOURCE_GIT_COMMIT", "a" * 40)
    monkeypatch.setenv("TOKENIZER_VERIFIER_GIT_COMMIT", "b" * 40)
    monkeypatch.setenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT", str(manifest_root))


def _record(*, rank: int, iteration: int, microbatch_index: int, loss: float = 0.5) -> dict[str, Any]:
    """Return one minimal exact training-continuation trace record."""
    return {
        "collate_counts": {"dropped": 0, "raw": 1, "used": 1},
        "consumed_sample_cursors": [
            {
                "anchor_epoch": 0,
                "anchor_index": 0,
                "anchor_sample_offset": 0,
                "epoch": 0,
                "rank": rank,
                "sample_index": iteration * 2 + microbatch_index,
                "stream_name": "vqa",
                "topology_fingerprint": "d" * 64,
                "worker_id": 0,
            }
        ],
        "iteration": iteration,
        "loss": loss,
        "microbatch_index": microbatch_index,
        "packed_sample_keys": [],
        "packed_source_urls": [],
        "post_collate_content_sha256": hashlib.sha256(
            f"content-{rank}-{iteration}-{microbatch_index}".encode()
        ).hexdigest(),
        "post_collate_present_keys": ["coords", "feats"],
        "post_collate_work": {
            "coord_rows": 1,
            "coords_shape": [1, 4],
            "feats_shape": [1, 1],
            "vision_patch_rows": 1,
        },
        "rank": rank,
        "task_type": "image_vqa_p16",
    }


def _records(*, rank: int) -> list[dict[str, Any]]:
    """Return two compared steps plus one sentinel at accumulation two."""
    return [
        _record(rank=rank, iteration=iteration, microbatch_index=microbatch_index)
        for iteration in range(20, 22)
        for microbatch_index in range(2)
    ]


def _write_log(path: Path, records: list[dict[str, Any]], *, loaded_iteration: int | None = None) -> None:
    """Write one private synthetic rank log."""
    lines = [f"INFO {SAMPLE_KEY_TRACE_LOG_PREFIX} {json.dumps(record, sort_keys=True)}" for record in records]
    if loaded_iteration is not None:
        lines.insert(
            0,
            "Loaded checkpoint from "
            f"s3://private/run/checkpoints/iter_{loaded_iteration:09} in iteration {loaded_iteration}",
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o600)


def test_verify_training_resume_accepts_exact_all_rank_continuation(tmp_path: Path) -> None:
    """The verifier should retain only digests after exact reference/resume comparison."""
    for rank in range(2):
        records = _records(rank=rank)
        _write_log(tmp_path / f"reference_rank_{rank}.log", records)
        _write_log(
            tmp_path / f"resumed_rank_{rank}.log",
            records,
            loaded_iteration=20 if rank == 0 else None,
        )

    output_path = tmp_path / "result.json"
    payload = verifier.verify_training_resume(
        artifact_root=tmp_path,
        world_size=2,
        boundary_iteration=20,
        compare_steps=1,
        sentinel_steps=1,
        grad_accum_iter=2,
        output_path=output_path,
    )

    assert payload["status"] == "passed"
    assert payload["schema_version"] == 2
    assert [result["records"] for result in payload["rank_results"]] == [4, 4]
    assert payload["loss_comparison"]["mode"] == "exact_trace_replay"
    assert payload["loss_comparison"]["exact_records"] == 8
    assert payload["source_git_commit"] == "a" * 40
    assert payload["verifier_git_commit"] == "b" * 40
    assert (
        payload["manifest_finalized_sha256"]
        == hashlib.sha256(('{"snapshot_sha256":"' + "c" * 64 + '"}\n').encode()).hexdigest()
    )
    assert output_path.stat().st_mode & 0o777 == 0o600
    serialized = output_path.read_text(encoding="utf-8")
    assert "private/run" not in serialized
    assert "content-0" not in serialized


def test_verify_training_resume_rejects_one_loss_mismatch(tmp_path: Path) -> None:
    """An otherwise identical continuation must fail when one scalar loss changes."""
    reference_records = _records(rank=0)
    resumed_records = _records(rank=0)
    resumed_records[2] = {**resumed_records[2], "loss": 0.75}
    _write_log(tmp_path / "reference_rank_0.log", reference_records)
    _write_log(tmp_path / "resumed_rank_0.log", resumed_records, loaded_iteration=20)

    with pytest.raises(RuntimeError, match=r"fields=\['loss'\]"):
        verifier.verify_training_resume(
            artifact_root=tmp_path,
            world_size=1,
            boundary_iteration=20,
            compare_steps=1,
            sentinel_steps=1,
            grad_accum_iter=2,
            output_path=tmp_path / "result.json",
        )


def test_verify_training_resume_exact_mode_rejects_python_numeric_equality_alias(tmp_path: Path) -> None:
    """Exact trace replay must distinguish equal Python values with different JSON representations."""
    reference_records = _records(rank=0)
    resumed_records = _records(rank=0)
    reference_records[2] = {**reference_records[2], "optional_numeric_metadata": 1}
    resumed_records[2] = {**resumed_records[2], "optional_numeric_metadata": 1.0}
    _write_log(tmp_path / "reference_rank_0.log", reference_records)
    _write_log(tmp_path / "resumed_rank_0.log", resumed_records, loaded_iteration=20)

    with pytest.raises(RuntimeError, match=r"fields=\['optional_numeric_metadata'\]"):
        verifier.verify_training_resume(
            artifact_root=tmp_path,
            world_size=1,
            boundary_iteration=20,
            compare_steps=1,
            sentinel_steps=1,
            grad_accum_iter=2,
            output_path=tmp_path / "result.json",
        )


def test_verify_training_resume_accepts_bounded_empirical_loss_replay(tmp_path: Path) -> None:
    """Declared empirical mode must keep metadata exact and bound scalar-loss drift."""
    reference_records = _records(rank=0)
    resumed_records = _records(rank=0)
    resumed_records[2] = {**resumed_records[2], "loss": 0.75}
    _write_log(tmp_path / "reference_rank_0.log", reference_records)
    _write_log(tmp_path / "resumed_rank_0.log", resumed_records, loaded_iteration=20)

    payload = verifier.verify_training_resume(
        artifact_root=tmp_path,
        world_size=1,
        boundary_iteration=20,
        compare_steps=1,
        sentinel_steps=1,
        grad_accum_iter=2,
        output_path=tmp_path / "result.json",
        empirical_loss_max_abs=0.3,
        empirical_loss_median_abs=0.1,
        boundary_anchor_task_type="image_vqa_p16",
    )

    assert payload["status"] == "passed"
    assert payload["loss_comparison"] == {
        "mode": "bounded_empirical_loss_replay",
        "boundary_anchor_task_type": "image_vqa_p16",
        "exact_records": 3,
        "mismatched_records": 1,
        "maximum_absolute_delta": 0.25,
        "maximum_absolute_delta_limit": 0.3,
        "median_absolute_delta": 0.0,
        "median_absolute_delta_limit": 0.1,
    }


def test_verify_training_resume_empirical_mode_rejects_boundary_loss_mismatch(tmp_path: Path) -> None:
    """Empirical replay still requires an exact scalar loss on its deterministic boundary input."""
    reference_records = _records(rank=0)
    resumed_records = _records(rank=0)
    resumed_records[0] = {**resumed_records[0], "loss": 0.75}
    _write_log(tmp_path / "reference_rank_0.log", reference_records)
    _write_log(tmp_path / "resumed_rank_0.log", resumed_records, loaded_iteration=20)

    with pytest.raises(RuntimeError, match="exact boundary loss"):
        verifier.verify_training_resume(
            artifact_root=tmp_path,
            world_size=1,
            boundary_iteration=20,
            compare_steps=1,
            sentinel_steps=1,
            grad_accum_iter=2,
            output_path=tmp_path / "result.json",
            empirical_loss_max_abs=1.0,
            empirical_loss_median_abs=1.0,
            boundary_anchor_task_type="image_vqa_p16",
        )


def test_verify_training_resume_empirical_mode_rejects_non_loss_mismatch(tmp_path: Path) -> None:
    """Numerical tolerance must never weaken exact data or task identity."""
    reference_records = _records(rank=0)
    resumed_records = _records(rank=0)
    resumed_records[2] = {**resumed_records[2], "task_type": "video_rec_p16"}
    _write_log(tmp_path / "reference_rank_0.log", reference_records)
    _write_log(tmp_path / "resumed_rank_0.log", resumed_records, loaded_iteration=20)

    with pytest.raises(RuntimeError, match=r"fields=\['task_type'\]"):
        verifier.verify_training_resume(
            artifact_root=tmp_path,
            world_size=1,
            boundary_iteration=20,
            compare_steps=1,
            sentinel_steps=1,
            grad_accum_iter=2,
            output_path=tmp_path / "result.json",
            empirical_loss_max_abs=1.0,
            empirical_loss_median_abs=1.0,
            boundary_anchor_task_type="image_vqa_p16",
        )


def test_verify_training_resume_empirical_mode_rejects_missing_none_field(tmp_path: Path) -> None:
    """Missing keys must not compare equal to explicit JSON null values."""
    reference_records = _records(rank=0)
    resumed_records = _records(rank=0)
    reference_records[2] = {**reference_records[2], "optional_metadata": None}
    _write_log(tmp_path / "reference_rank_0.log", reference_records)
    _write_log(tmp_path / "resumed_rank_0.log", resumed_records, loaded_iteration=20)

    with pytest.raises(RuntimeError, match=r"fields=\['optional_metadata'\]"):
        verifier.verify_training_resume(
            artifact_root=tmp_path,
            world_size=1,
            boundary_iteration=20,
            compare_steps=1,
            sentinel_steps=1,
            grad_accum_iter=2,
            output_path=tmp_path / "result.json",
            empirical_loss_max_abs=1.0,
            empirical_loss_median_abs=1.0,
            boundary_anchor_task_type="image_vqa_p16",
        )


def test_verify_training_resume_rejects_required_field_missing_from_both_arms(tmp_path: Path) -> None:
    """Identical malformed logs must not satisfy exact cursor and work claims."""
    reference_records = _records(rank=0)
    resumed_records = _records(rank=0)
    for records in (reference_records, resumed_records):
        for record in records:
            del record["consumed_sample_cursors"]
    _write_log(tmp_path / "reference_rank_0.log", reference_records)
    _write_log(tmp_path / "resumed_rank_0.log", resumed_records, loaded_iteration=20)

    with pytest.raises(RuntimeError, match="missing required fields"):
        verifier.verify_training_resume(
            artifact_root=tmp_path,
            world_size=1,
            boundary_iteration=20,
            compare_steps=1,
            sentinel_steps=1,
            grad_accum_iter=2,
            output_path=tmp_path / "result.json",
        )


@pytest.mark.parametrize(
    ("environment_name", "value"),
    [
        ("TOKENIZER_SOURCE_GIT_COMMIT", None),
        ("TOKENIZER_SOURCE_GIT_COMMIT", "a" * 39),
        ("TOKENIZER_SOURCE_GIT_COMMIT", "A" * 40),
        ("TOKENIZER_VERIFIER_GIT_COMMIT", None),
        ("TOKENIZER_VERIFIER_GIT_COMMIT", "not-a-commit"),
    ],
)
def test_verify_training_resume_rejects_missing_or_invalid_commit_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    environment_name: str,
    value: str | None,
) -> None:
    """Training and verifier commits must both be explicit canonical full hashes."""
    if value is None:
        monkeypatch.delenv(environment_name)
    else:
        monkeypatch.setenv(environment_name, value)

    with pytest.raises(RuntimeError, match=environment_name):
        verifier.verify_training_resume(
            artifact_root=tmp_path,
            world_size=1,
            boundary_iteration=20,
            compare_steps=1,
            sentinel_steps=1,
            grad_accum_iter=2,
            output_path=tmp_path / "result.json",
        )


@pytest.mark.parametrize("manifest_case", ["unset", "empty", "relative", "missing", "unfinalized", "symlink"])
def test_verify_training_resume_rejects_invalid_manifest_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manifest_case: str,
) -> None:
    """Evidence must bind an existing absolute manifest with a regular finalization marker."""
    if manifest_case == "unset":
        monkeypatch.delenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT")
    elif manifest_case == "empty":
        monkeypatch.setenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT", "")
    elif manifest_case == "relative":
        monkeypatch.setenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT", "relative/manifest")
    elif manifest_case == "missing":
        monkeypatch.setenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT", str(tmp_path / "missing"))
    elif manifest_case == "unfinalized":
        root = tmp_path / "unfinalized"
        root.mkdir()
        monkeypatch.setenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT", str(root))
    else:
        root = tmp_path / "symlinked"
        root.mkdir()
        target = tmp_path / "finalized-target.json"
        target.write_text("{}\n", encoding="utf-8")
        (root / "finalized.json").symlink_to(target)
        monkeypatch.setenv("TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT", str(root))

    with pytest.raises(RuntimeError, match="TOKENIZER_OBJECT_IDENTITY_MANIFEST_ROOT"):
        verifier.verify_training_resume(
            artifact_root=tmp_path,
            world_size=1,
            boundary_iteration=20,
            compare_steps=1,
            sentinel_steps=1,
            grad_accum_iter=2,
            output_path=tmp_path / "result.json",
        )


@pytest.mark.parametrize(
    ("malformed_case", "message"),
    [
        ("boolean_microbatch", "iteration metadata"),
        ("content_digest", "content digest"),
        ("collate_keys", "collate counts"),
        ("collate_boolean", "collate counts"),
        ("collate_incoherent", "incoherent collate counts"),
        ("empty_cursors", "incomplete consumed-sample cursors"),
        ("cursor_missing_field", "missing fields"),
        ("cursor_unexpected_field", "unexpected fields"),
        ("cursor_boolean", "invalid integer fields"),
        ("cursor_rank", "different rank identity"),
        ("cursor_stream", "invalid stream name"),
        ("cursor_topology", "topology fingerprint"),
        ("present_keys", "present keys"),
        ("work_missing", "work is missing fields"),
        ("work_count", "work field 'coord_rows'"),
        ("work_shape", "work field 'coords_shape'"),
        ("work_shape_count", "work shapes are incoherent"),
        ("work_row_count", "row counts differ"),
    ],
)
def test_verify_training_resume_rejects_identically_malformed_semantic_records(
    tmp_path: Path,
    malformed_case: str,
    message: str,
) -> None:
    """Exact comparison must not accept two identically malformed trace schemas."""
    reference_records = _records(rank=0)
    resumed_records = _records(rank=0)
    for records in (reference_records, resumed_records):
        record = records[1]
        cursor = record["consumed_sample_cursors"][0]
        work = record["post_collate_work"]
        if malformed_case == "boolean_microbatch":
            record["microbatch_index"] = True
        elif malformed_case == "content_digest":
            record["post_collate_content_sha256"] = "not-a-digest"
        elif malformed_case == "collate_keys":
            del record["collate_counts"]["dropped"]
        elif malformed_case == "collate_boolean":
            record["collate_counts"]["raw"] = True
        elif malformed_case == "collate_incoherent":
            record["collate_counts"]["raw"] = 2
        elif malformed_case == "empty_cursors":
            record["collate_counts"] = {"dropped": 0, "raw": 0, "used": 0}
            record["consumed_sample_cursors"] = []
        elif malformed_case == "cursor_missing_field":
            del cursor["sample_index"]
        elif malformed_case == "cursor_unexpected_field":
            cursor["unexpected"] = 1
        elif malformed_case == "cursor_boolean":
            cursor["sample_index"] = True
        elif malformed_case == "cursor_rank":
            cursor["rank"] = 1
        elif malformed_case == "cursor_stream":
            cursor["stream_name"] = ""
        elif malformed_case == "cursor_topology":
            cursor["topology_fingerprint"] = "not-a-digest"
        elif malformed_case == "present_keys":
            record["post_collate_present_keys"] = ["feats"]
        elif malformed_case == "work_missing":
            del work["coord_rows"]
        elif malformed_case == "work_count":
            work["coord_rows"] = True
        elif malformed_case == "work_shape":
            work["coords_shape"] = []
        elif malformed_case == "work_shape_count":
            work["coords_shape"] = [2, 4]
        elif malformed_case == "work_row_count":
            work["vision_patch_rows"] = 2
            work["feats_shape"] = [2, 1]
        else:
            raise AssertionError(f"Unhandled malformed case: {malformed_case}.")
    _write_log(tmp_path / "reference_rank_0.log", reference_records)
    _write_log(tmp_path / "resumed_rank_0.log", resumed_records, loaded_iteration=20)

    with pytest.raises(RuntimeError, match=message):
        verifier.verify_training_resume(
            artifact_root=tmp_path,
            world_size=1,
            boundary_iteration=20,
            compare_steps=1,
            sentinel_steps=1,
            grad_accum_iter=2,
            output_path=tmp_path / "result.json",
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("world_size", 0),
        ("world_size", True),
        ("boundary_iteration", 0),
        ("compare_steps", 0),
        ("sentinel_steps", 0),
        ("grad_accum_iter", 0),
    ],
)
def test_verify_training_resume_rejects_empty_comparison_dimensions(
    tmp_path: Path,
    field: str,
    value: int | bool,
) -> None:
    """A zero-record or boolean-shaped comparison must fail before reading logs."""
    arguments: dict[str, Any] = {
        "artifact_root": tmp_path,
        "world_size": 1,
        "boundary_iteration": 20,
        "compare_steps": 1,
        "sentinel_steps": 1,
        "grad_accum_iter": 2,
        "output_path": tmp_path / "result.json",
    }
    arguments[field] = value

    with pytest.raises(ValueError, match="positive non-boolean integer"):
        verifier.verify_training_resume(**arguments)


def test_verify_training_resume_empirical_mode_requires_declared_boundary_task(tmp_path: Path) -> None:
    """The empirical envelope must bind the deterministic boundary anchor."""
    with pytest.raises(ValueError, match="boundary anchor task type"):
        verifier.verify_training_resume(
            artifact_root=tmp_path,
            world_size=1,
            boundary_iteration=20,
            compare_steps=1,
            sentinel_steps=1,
            grad_accum_iter=2,
            output_path=tmp_path / "result.json",
            empirical_loss_max_abs=1.0,
            empirical_loss_median_abs=1.0,
        )


def test_verify_training_resume_rejects_boundary_anchor_without_empirical_bounds(tmp_path: Path) -> None:
    """The boundary anchor must not silently alter otherwise exact-trace mode."""
    with pytest.raises(ValueError, match="valid only for empirical loss replay"):
        verifier.verify_training_resume(
            artifact_root=tmp_path,
            world_size=1,
            boundary_iteration=20,
            compare_steps=1,
            sentinel_steps=1,
            grad_accum_iter=2,
            output_path=tmp_path / "result.json",
            boundary_anchor_task_type="image_vqa_p16",
        )


@pytest.mark.parametrize("arm", ["reference", "resumed"])
def test_verify_training_resume_rejects_wrong_empirical_boundary_task(tmp_path: Path, arm: str) -> None:
    """Both arms must start from the declared deterministic task boundary."""
    reference_records = _records(rank=0)
    resumed_records = _records(rank=0)
    records = reference_records if arm == "reference" else resumed_records
    records[0] = {**records[0], "task_type": "video_rec_p16"}
    _write_log(tmp_path / "reference_rank_0.log", reference_records)
    _write_log(tmp_path / "resumed_rank_0.log", resumed_records, loaded_iteration=20)

    with pytest.raises(RuntimeError, match=f"arm={arm}"):
        verifier.verify_training_resume(
            artifact_root=tmp_path,
            world_size=1,
            boundary_iteration=20,
            compare_steps=1,
            sentinel_steps=1,
            grad_accum_iter=2,
            output_path=tmp_path / "result.json",
            empirical_loss_max_abs=1.0,
            empirical_loss_median_abs=1.0,
            boundary_anchor_task_type="image_vqa_p16",
        )


@pytest.mark.parametrize(
    ("maximum_limit", "median_limit", "message"),
    [(0.2, 1.0, "maximum absolute"), (1.0, -0.1, "finite nonnegative")],
)
def test_verify_training_resume_rejects_invalid_or_exceeded_empirical_bounds(
    tmp_path: Path,
    maximum_limit: float,
    median_limit: float,
    message: str,
) -> None:
    """Empirical bounds must be valid and enforced without implicit widening."""
    reference_records = _records(rank=0)
    resumed_records = _records(rank=0)
    resumed_records[2] = {**resumed_records[2], "loss": 0.75}
    _write_log(tmp_path / "reference_rank_0.log", reference_records)
    _write_log(tmp_path / "resumed_rank_0.log", resumed_records, loaded_iteration=20)

    with pytest.raises(ValueError if median_limit < 0 else RuntimeError, match=message):
        verifier.verify_training_resume(
            artifact_root=tmp_path,
            world_size=1,
            boundary_iteration=20,
            compare_steps=1,
            sentinel_steps=1,
            grad_accum_iter=2,
            output_path=tmp_path / "result.json",
            empirical_loss_max_abs=maximum_limit,
            empirical_loss_median_abs=median_limit,
            boundary_anchor_task_type="image_vqa_p16",
        )


def test_verify_training_resume_rejects_exceeded_median_empirical_bound(tmp_path: Path) -> None:
    """A broad loss shift must fail even when no individual delta exceeds the maximum."""
    reference_records = _records(rank=0)
    resumed_records = _records(rank=0)
    resumed_records[1] = {**resumed_records[1], "loss": 0.75}
    resumed_records[2] = {**resumed_records[2], "loss": 0.75}
    _write_log(tmp_path / "reference_rank_0.log", reference_records)
    _write_log(tmp_path / "resumed_rank_0.log", resumed_records, loaded_iteration=20)

    with pytest.raises(RuntimeError, match="median absolute"):
        verifier.verify_training_resume(
            artifact_root=tmp_path,
            world_size=1,
            boundary_iteration=20,
            compare_steps=1,
            sentinel_steps=1,
            grad_accum_iter=2,
            output_path=tmp_path / "result.json",
            empirical_loss_max_abs=1.0,
            empirical_loss_median_abs=0.1,
            boundary_anchor_task_type="image_vqa_p16",
        )

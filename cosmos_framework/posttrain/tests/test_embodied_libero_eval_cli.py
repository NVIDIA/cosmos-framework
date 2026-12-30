# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The LIBERO evaluation launcher reports a checkpoint revision or None, and never raises doing so."""

from pathlib import Path

import pytest

from cosmos_framework.posttrain.embodied.sims.libero.protocol import LEGACY_EVAL_PROFILE, fixed_manifest
from cosmos_framework.posttrain.tests import embodied_libero_eval_cli
from cosmos_framework.posttrain.tests.embodied_libero_eval_cli import _checkpoint_revision, _select_cases

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

REVISION = "2ea293aa20ba7cf5bbf3ba17a5fbcb1a01cbfe21"
MANIFEST = fixed_manifest("eval", "libero_spatial", LEGACY_EVAL_PROFILE)
TASK_IDS = sorted({case.task_id for case in MANIFEST.cases})


def test_task_and_initial_state_filters_select_the_exact_cartesian_inventory() -> None:
    tasks = TASK_IDS[1:3]
    states = sorted({case.init_state_id for case in MANIFEST.cases})[2:4]
    cases = _select_cases(MANIFEST, task_ids=tasks, init_state_ids=states, limit=0)
    assert {(case.task_id, case.init_state_id) for case in cases} == {(t, s) for t in tasks for s in states}
    assert len(cases) == len(tasks) * len(states)
    absent = max(case.init_state_id for case in MANIFEST.cases) + 1
    with pytest.raises(ValueError, match="init-state-ids"):
        _select_cases(MANIFEST, task_ids=tasks, init_state_ids=[absent], limit=0)


def test_task_ids_select_their_cases_before_the_limit_applies() -> None:
    chosen = TASK_IDS[1:3]
    cases = _select_cases(MANIFEST, task_ids=chosen, limit=3)
    assert len(cases) == 3
    assert {case.task_id for case in cases} == set(chosen)
    assert [(case.init_state_id, case.task_id) for case in cases] == sorted(
        (case.init_state_id, case.task_id) for case in cases
    )


@pytest.mark.parametrize("extra", [[], TASK_IDS[:1]], ids=["only-absent", "absent-among-present"])
def test_a_task_id_absent_from_the_manifest_is_refused(extra: list[int]) -> None:
    absent = max(TASK_IDS) + 1
    with pytest.raises(ValueError, match=rf"--task-ids \[{absent}\] are not in"):
        _select_cases(MANIFEST, task_ids=[*extra, absent], limit=0)


def test_a_negative_case_limit_is_refused() -> None:
    with pytest.raises(ValueError, match="--cases must be nonnegative"):
        _select_cases(MANIFEST, task_ids=None, limit=-1)


def test_an_absent_task_selection_exits_before_any_model_is_built(monkeypatch: pytest.MonkeyPatch) -> None:
    def build(_args: object) -> None:
        raise AssertionError("the model was built for an invalid task selection")

    monkeypatch.setattr(embodied_libero_eval_cli, "_gr00t", build)
    monkeypatch.setattr(embodied_libero_eval_cli, "_pi05", build)
    with pytest.raises(SystemExit) as exited:
        embodied_libero_eval_cli.main(
            ["--model", "gr00t", "--checkpoint", "/unused", "--sim-python", "/unused", "--output", "/unused"]
            + ["--task-ids", str(max(TASK_IDS) + 1)]
        )
    assert exited.value.code == 2


def _snapshot(root: Path, metadata: dict[str, bytes]) -> Path:
    """A ``hf download --local-dir`` layout with a ``libero_spatial`` subfolder checkpoint."""
    checkpoint = root / "libero_spatial"
    checkpoint.mkdir(parents=True)
    download = root / ".cache" / "huggingface" / "download"
    for relative, content in metadata.items():
        path = download / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return checkpoint


def _entry(revision: str) -> bytes:
    return f"{revision}\n4616e4c1966a5fb063b442ea5d69857f45e873222d839b794634d87d252ab9e7\n1791388551.0\n".encode()


def test_a_subfolder_checkpoint_reports_its_download_revision(tmp_path: Path) -> None:
    checkpoint = _snapshot(
        tmp_path,
        {
            "libero_spatial/config.json.metadata": _entry(REVISION),
            "libero_spatial/model.safetensors.metadata": _entry(REVISION),
        },
    )
    assert _checkpoint_revision(str(checkpoint)) == REVISION


def test_a_sibling_checkpoint_neither_lends_nor_masks_a_revision(tmp_path: Path) -> None:
    other = "45ccfcc4e28634f1576ebf78cab0fbe2fd82432d"
    checkpoint = _snapshot(
        tmp_path,
        {
            "libero_spatial/model.safetensors.metadata": _entry(REVISION),
            "libero_10/model.safetensors.metadata": _entry(other),
        },
    )
    (tmp_path / "libero_10").mkdir()
    (tmp_path / "libero_goal").mkdir()
    assert _checkpoint_revision(str(checkpoint)) == REVISION
    assert _checkpoint_revision(str(tmp_path / "libero_10")) == other
    assert _checkpoint_revision(str(tmp_path / "libero_goal")) is None


@pytest.mark.parametrize(
    "metadata",
    [
        {"a.metadata": _entry(REVISION), "b.metadata": _entry("45ccfcc4e28634f1576ebf78cab0fbe2fd82432d")},
        {"a.metadata": _entry(REVISION), "b.metadata": b""},
        {"a.metadata": b"\n"},
        {"a.metadata": b"\xff\xfe not utf-8"},
    ],
    ids=["mixed", "one-empty", "blank-revision", "undecodable"],
)
def test_metadata_without_one_revision_is_unknown(tmp_path: Path, metadata: dict[str, bytes]) -> None:
    assert _checkpoint_revision(str(_snapshot(tmp_path, metadata))) is None


def test_an_unreadable_metadata_entry_is_unknown_rather_than_raising(tmp_path: Path) -> None:
    checkpoint = _snapshot(tmp_path, {"a.metadata": _entry(REVISION)})
    (tmp_path / ".cache" / "huggingface" / "download" / "b.metadata").mkdir()
    assert _checkpoint_revision(str(checkpoint)) is None


def test_a_directory_without_download_metadata_is_unknown(tmp_path: Path) -> None:
    assert _checkpoint_revision(str(tmp_path)) is None

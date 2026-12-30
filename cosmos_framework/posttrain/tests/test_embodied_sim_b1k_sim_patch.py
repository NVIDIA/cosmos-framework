# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""``sims/b1k/sim_patch.py`` over a synthetic patch table and temp sim trees (``<root>/SIM_COMMIT`` + a package)."""

from __future__ import annotations

import dataclasses
import hashlib
import os
import re
import sys
import types
from pathlib import Path

import pytest

from cosmos_framework.posttrain.embodied.sims.b1k import sim_patch as sp

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

BASE = {"__init__.py": "a = 1\na = 1\n", "app.kit": '"supportui" = {}\n', "sensors/vision.py": "detach()\n"}
EDITS = {
    "__init__.py": (("a = 1\n", "a = 2\n", 2),),
    "app.kit": (('"supportui"', '#"supportui"', 1),),
    "sensors/vision.py": (("detach()\n", "try:\n    detach()\nexcept TypeError:\n    pass\n", 1),),
}
PATCHED = {rel: text.replace(old, new) for rel, text in BASE.items() for old, new, _ in EDITS[rel]}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


TABLE = tuple(sp.FilePatch(rel, _sha(BASE[rel]), _sha(PATCHED[rel]), EDITS[rel]) for rel in BASE)


def _tree(tmp_path: Path) -> tuple[Path, Path]:
    root, pkg = tmp_path / "sim", tmp_path / "sim" / "omnigibson"
    for rel, text in BASE.items():
        (pkg / rel).parent.mkdir(parents=True, exist_ok=True)
        (pkg / rel).write_text(text)
    (root / "SIM_COMMIT").write_text(sp.BASE_COMMIT + "\n")
    return root, pkg


def _stats(pkg: Path) -> dict[str, tuple]:
    files = [pkg / rel for rel in BASE if (pkg / rel).exists()]
    return {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_text()) for p in files}


@pytest.fixture(autouse=True)
def _no_engine(monkeypatch):
    monkeypatch.delitem(sys.modules, "omnigibson", raising=False)


def test_a_base_tree_is_patched_in_place_and_then_only_verified(tmp_path):
    root, pkg = _tree(tmp_path)
    cache = pkg / "sensors/__pycache__"
    stale, other = cache / "vision.cpython-311.pyc", cache / "camera.cpython-311.pyc"
    cache.mkdir()
    for pyc in (stale, other):
        pyc.write_bytes(b"upstream bytecode")
    os.chmod(pkg / "app.kit", 0o640)
    stamp = sp.ensure_patched(root, pkg=pkg, patches=TABLE)
    assert {rel: (pkg / rel).read_text() for rel in BASE} == PATCHED
    assert stamp["sim_commit_image"] == sp.BASE_COMMIT and re.fullmatch(r"[0-9a-f]{64}", stamp["sim_patch_sha256"])
    assert stamp["sim_patch_files"] == {f"OmniGibson/omnigibson/{rel}": _sha(PATCHED[rel]) for rel in BASE}
    assert not stale.exists() and other.exists() and (pkg / "app.kit").stat().st_mode & 0o7777 == 0o640
    assert not [p for p in pkg.rglob("*") if ".i4patch." in p.name]

    lock = pkg / ".i4-sim-patch.lock"
    lock.unlink()
    before = _stats(pkg)
    assert sp.ensure_patched(root, pkg=pkg, patches=TABLE) == stamp
    assert _stats(pkg) == before and not lock.exists()


@pytest.mark.parametrize(
    "case,match",
    [
        ("wrong_commit", re.escape(sp.IMAGE)),
        ("no_commit", re.escape(sp.IMAGE)),
        ("hand_edited", "neither the upstream nor the patched"),
        ("missing_target", "cannot read"),
        ("bad_last_entry", "does not hash to"),
        ("omnigibson_imported", "imported before the sim patch"),
    ],
    ids=["wrong_commit", "no_commit", "hand_edited", "missing_target", "bad_last_entry", "omnigibson_imported"],
)
def test_a_refusal_writes_nothing(tmp_path, monkeypatch, case, match):
    root, pkg = _tree(tmp_path)
    table = TABLE
    if case == "wrong_commit":
        (root / "SIM_COMMIT").write_text("d" * 40)
    elif case == "no_commit":
        (root / "SIM_COMMIT").unlink()
    elif case == "hand_edited":
        (pkg / "sensors/vision.py").write_text("hand edited\n")
    elif case == "missing_target":
        (pkg / "app.kit").unlink()
    elif case == "bad_last_entry":
        table = (*TABLE[:-1], dataclasses.replace(TABLE[-1], sha256="0" * 64))
    else:
        monkeypatch.setitem(sys.modules, "omnigibson", types.ModuleType("omnigibson"))
    before = _stats(pkg)
    with pytest.raises(sp.SimPatchError, match=match):
        sp.ensure_patched(root, pkg=pkg, patches=table)
    assert _stats(pkg) == before


def test_the_shipped_patch_table_is_sane():
    assert len({p.path for p in sp.PATCHES}) == len(sp.PATCHES) >= 1
    for p in sp.PATCHES:
        assert p.base_sha256 != p.sha256 and p.replacements
        assert all(old != new and count >= 1 for old, new, count in p.replacements)

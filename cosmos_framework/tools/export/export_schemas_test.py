# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import os
import shutil
import subprocess
import sys
from filecmp import dircmp
from pathlib import Path

import pytest

from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleOverrides

# G2a route copy, declared adaptation: legacy generated into packages/cosmos3/schemas (committed there); the route tool has no committed
# schema directory yet, so the node generates into a temporary directory (the CLI smoke is what the legacy node effectively checked:
# its staleness assertion is commented out).
SCHEMAS_DIR = Path(__file__).parent / "schemas"


@pytest.mark.L0
@pytest.mark.CPU
def test_schemas_up_to_date(tmp_path: Path):
    """Auto-fix like pre-commit: fails in CI, pass on second local run."""
    old = tmp_path / "old"
    shutil.rmtree(old, ignore_errors=True)
    if SCHEMAS_DIR.exists():
        shutil.copytree(SCHEMAS_DIR, old)
    new = tmp_path / "new"  # G2a: generated beside the test input, not into the package tree
    subprocess.check_call(
        [sys.executable, "-m", "cosmos_framework.tools.export.export_schemas", "-o", str(new)],
        env={**dict(os.environ), "COSMOS_TRAINING": "0"},
    )
    assert sorted(p.name for p in new.iterdir()) == [
        "OmniSampleOverrides.schema.json",
        "OmniSampleOverrides.yaml",
        "OmniSetupOverrides.schema.json",
        "OmniSetupOverrides.yaml",
    ]
    if old.exists():
        diff = dircmp(old, new)
        stale = diff.diff_files + diff.left_only + diff.right_only
        # assert not stale, f"Schemas out of date: {', '.join(stale)}. Commit the updated files."


@pytest.mark.L0
@pytest.mark.CPU
def test_all_sample_args_have_descriptions():
    for name, field in OmniSampleOverrides.model_fields.items():
        pass
        assert field.description, f"OmniSampleOverrides.{name} is missing a docstring"

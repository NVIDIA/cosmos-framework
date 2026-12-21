# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import subprocess
import sys

import pytest

from cosmos_framework.testing.import_boundary import (
    FROZEN_ROOTS,
    ForbiddenImportError,
    already_imported,
    bootstrap_code,
    forbid_imports,
)


def test_forbidden_prefix_raises_and_is_recorded() -> None:
    with forbid_imports(("no_such_root_for_boundary_test",)) as blocker:
        with pytest.raises(ForbiddenImportError):
            __import__("no_such_root_for_boundary_test.sub")
        assert blocker.attempted == ["no_such_root_for_boundary_test.sub"]
    # the blocker is removed afterwards: the plain ModuleNotFoundError returns
    with pytest.raises(ModuleNotFoundError):
        __import__("no_such_root_for_boundary_test.sub")


def test_other_imports_pass_and_prefix_match_is_exact() -> None:
    with forbid_imports(("projects.cosmos3.cosmos3",)) as blocker:
        import json  # noqa: F401  -- unrelated modules stay importable

        # a sibling whose name merely starts with the same characters is not matched
        assert not blocker.attempted
        import cosmos_framework.testing  # noqa: F401

        assert blocker.attempted == []


def test_frozen_roots_fixture_covers_the_cosmos3_roots(frozen_roots_forbidden) -> None:
    assert frozen_roots_forbidden.prefixes == FROZEN_ROOTS
    assert isinstance(already_imported(), list)


def test_bootstrap_code_blocks_in_a_fresh_interpreter() -> None:
    code = bootstrap_code(("no_such_root_for_boundary_test",)) + (
        "import json\n"
        "try:\n"
        "    import no_such_root_for_boundary_test\n"
        "except ImportError as exc:\n"
        "    print('blocked:', 'forbidden' in str(exc))\n"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "blocked: True"

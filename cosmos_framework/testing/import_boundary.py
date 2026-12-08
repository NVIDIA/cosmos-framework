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

"""Import-boundary helpers: refuse imports from frozen roots while a test exercises a framework path.

The framework must run on its own distribution and declared dependencies; the frozen Cosmos3 roots
(``projects.cosmos3.cosmos3`` and the sibling trees) are not providers behind a migrated entry. Tests install
:func:`forbid_imports` around the path under test so an accidental import of a frozen module fails loudly
instead of resolving. In-process use covers paths whose imports happen inside the ``with`` block; composing a
MODULE config imports torch/megatron and must run in a fresh interpreter -- :func:`bootstrap_code` returns the
``python -c`` preamble that installs the same blocker before anything else is imported.
"""

from __future__ import annotations

import contextlib
import importlib.abc
import sys
from collections.abc import Iterator, Sequence

import pytest

FROZEN_ROOTS: tuple[str, ...] = (
    "projects.cosmos3.cosmos3",
    "projects.cosmos3.interactive",
    "projects.cosmos3.tokenizer",
    "projects.cosmos3.vlm",
    "projects.cosmos3.utils",
)


class ForbiddenImportError(ImportError):
    """A module under a forbidden prefix was imported while the boundary was active."""


def _matches(name: str, prefixes: Sequence[str]) -> bool:
    return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)


class _Blocker(importlib.abc.MetaPathFinder):
    def __init__(self, prefixes: Sequence[str]) -> None:
        self.prefixes = tuple(prefixes)
        self.attempted: list[str] = []

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
        if _matches(fullname, self.prefixes):
            self.attempted.append(fullname)
            raise ForbiddenImportError(
                f"import of {fullname!r} is forbidden inside this boundary (prefixes {list(self.prefixes)})"
            )
        return None


@contextlib.contextmanager
def forbid_imports(prefixes: Sequence[str] = FROZEN_ROOTS) -> Iterator[_Blocker]:
    """Refuse new imports under *prefixes* inside the block; modules imported earlier stay importable.

    The finder sits first on ``sys.meta_path``; it records every refused name in ``attempted`` so a test can
    report which frozen module a path reached for. Modules already present in ``sys.modules`` are not evicted:
    a test that needs a cold process uses :func:`bootstrap_code`.
    """
    blocker = _Blocker(prefixes)
    sys.meta_path.insert(0, blocker)
    try:
        yield blocker
    finally:
        with contextlib.suppress(ValueError):
            sys.meta_path.remove(blocker)


def already_imported(prefixes: Sequence[str] = FROZEN_ROOTS) -> list[str]:
    """Modules under *prefixes* that are already in ``sys.modules`` (the in-process blocker cannot undo them)."""
    return sorted(name for name in sys.modules if _matches(name, prefixes))


def bootstrap_code(prefixes: Sequence[str] = FROZEN_ROOTS) -> str:
    """Python source to run first in a fresh interpreter (``python -c``): installs the blocker and stops at the first hit."""
    return (
        "import importlib.abc, sys\n"
        f"_FORBIDDEN = {tuple(prefixes)!r}\n"
        "class _Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if any(fullname == p or fullname.startswith(p + '.') for p in _FORBIDDEN):\n"
        "            raise ImportError('import of %r is forbidden inside this boundary' % (fullname,))\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
    )


@pytest.fixture
def frozen_roots_forbidden() -> Iterator[_Blocker]:
    """Refuse imports from the frozen Cosmos3 roots for the duration of the test (in-process)."""
    with forbid_imports(FROZEN_ROOTS) as blocker:
        yield blocker

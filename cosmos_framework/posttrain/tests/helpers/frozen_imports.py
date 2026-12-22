# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Run a real module while refusing frozen Cosmos implementations, including caught imports."""

from __future__ import annotations

import importlib.abc
import json
import os
import runpy
import sys
import traceback as traceback_module
from pathlib import Path
from types import TracebackType
from typing import Any

FROZEN_ROOTS = (
    "projects.cosmos3.cosmos3",
    "projects.cosmos3.tokenizer",
    "projects.cosmos3.vlm",
    "projects.cosmos3.utils",
    "cosmos3",
)


class FrozenImportGuard(importlib.abc.MetaPathFinder):
    """An attempted import fails the check even when application code catches ImportError."""

    attempts: list[str]
    attempt_traces: list[str]

    def __init__(self) -> None:
        self.attempts = []
        self.attempt_traces = []

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if any(fullname == root or fullname.startswith(root + ".") for root in FROZEN_ROOTS):
            self.attempts.append(fullname)
            self.attempt_traces.append("".join(traceback_module.format_stack(limit=12)))
            raise ModuleNotFoundError("Frozen Cosmos import: " + fullname, name=fullname)
        return None

    def loaded_frozen_modules(self) -> list[str]:
        repo = Path(__file__).resolve().parents[4]
        repo_real = os.path.realpath(repo)
        frozen_prefixes = tuple(
            os.path.join(repo_real, root.replace(".", os.sep)) + os.sep for root in FROZEN_ROOTS[:-1]
        ) + (os.path.join(repo_real, "packages", "cosmos3") + os.sep,)
        frozen_exact = tuple(prefix.rstrip(os.sep) for prefix in frozen_prefixes)
        resolved_cache: dict[str, str] = {}
        found = []
        for name, module in list(sys.modules.items()):
            if any(name == root or name.startswith(root + ".") for root in FROZEN_ROOTS):
                found.append(name)
                continue
            origin = getattr(module, "__file__", None)
            if not origin:
                continue
            resolved = resolved_cache.get(origin)
            if resolved is None:
                # Resolve every module origin (including external symlinks) once per scan.
                resolved = os.path.realpath(origin)
                resolved_cache[origin] = resolved
            if resolved in frozen_exact or resolved.startswith(frozen_prefixes):
                found.append(name)
        return sorted(found)

    def __enter__(self) -> FrozenImportGuard:
        loaded = self.loaded_frozen_modules()
        if loaded:
            raise AssertionError(f"Frozen modules were already loaded: {loaded}")
        sys.meta_path.insert(0, self)
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        sys.meta_path.remove(self)
        loaded = self.loaded_frozen_modules()
        report = {
            "rank": os.environ.get("RANK", "0"),
            "attempts": self.attempts,
            "attempt_traces": self.attempt_traces,
            "loaded_frozen_modules": loaded,
            "providers": sorted(
                name
                for name in sys.modules
                if name.startswith(("cosmos_framework.", "cosmos_framework.posttrain."))
            ),
        }
        report_dir = os.environ.get("SFT_IMPORT_AUDIT_DIR")
        if report_dir:
            target = Path(report_dir)
            target.mkdir(parents=True, exist_ok=True)
            (target / f"rank_{report['rank']}_pid_{os.getpid()}.json").write_text(json.dumps(report, indent=2) + "\n")
        if self.attempts or loaded:
            raise AssertionError(f"Frozen Cosmos dependencies: attempted={self.attempts}, loaded={loaded}")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m ...tests.helpers.frozen_imports MODULE [ARGS...]")
    module = sys.argv[1]
    sys.argv = sys.argv[1:]
    with FrozenImportGuard():
        runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
